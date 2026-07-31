# -*- coding: utf-8 -*-
"""
pipeline.py
===========
Faz A gave every frame a full OCREngine.run() + classify_frame() pass. Faz B
adds the screen-tracking state machine on top (see core/screen_tracker.py):

    COLD     -> full detect+recognize+classify every frame, until the same
                vital set has been read confidently for
                SETTINGS.reference_lock_frames frames in a row, then lock a
                reference and switch to TRACKING.
    TRACKING -> re-crop+recognize ONLY the reference's known boxes every
                frame (screen_tracker.read_tracking_frame) - no detector
                call at all, which is where the actual speedup comes from.
    VERIFY   -> once every SETTINGS.verify_interval_sec, spend one frame on
                a full re-classify (screen_tracker.extend_or_verify_reference),
                which both confirms the existing reference and extends it
                with any labels that have newly appeared; falls back to
                COLD if too few of the already-tracked labels still read
                back correctly.

`VitalsPipeline.process_frame()` is the single synchronous entry point that
runs this whole state machine for the caller - used directly by
benchmark/ocr_runner.py (with screen_tracking_enabled=False, to keep Faz A's
already-reported accuracy numbers measuring the same always-full-detect
baseline) and by main.py's real-time loop (tracking on by default).

`detect()`/`recognize_and_classify()` are exposed separately for main.py's
threaded producer/consumer loop, which overlaps one frame's detect (producer
thread) with the PREVIOUS frame's recognize+classify (consumer thread) - see
main.py's own docstring for why this only matters for "full"/"verify" kind
frames (a "tracking" kind frame has no detect step to overlap with anything).
"""
import time
from typing import Optional

import numpy as np

from bootstrap_vlm import VlmBootstrapHint
from config.settings import load_expected_vitals, load_vocabulary
from ocr_engine import OCREngine
from role_classifier import FrameResult, classify_frame
from screen_tracker import (
    ScreenTrackerState, extend_or_verify_reference, on_reference_lost,
    read_tracking_frame, try_build_reference,
)


def decide_frame_kind(tracker_state: Optional[ScreenTrackerState]) -> str:
    """"full" | "tracking" | "verify" - what this frame should do, given
    the tracker's current mode and time since the last verify check. No
    tracker (screen_tracking_enabled=False) always means "full" - today's
    Faz A always-full-detect behavior, preserved as a safety
    kill-switch/baseline. A "verify" frame needs a real detect step too
    (see extend_or_verify_reference's docstring for why it's a full
    classify, not a cheap label-only recognize) - callers that split
    detect/recognize across threads (main.py) treat "full" and "verify"
    identically on the producer side."""
    if tracker_state is None:
        return "full"
    mode, reference, seconds_since_check = tracker_state.snapshot()
    if mode == "tracking" and reference is not None:
        if seconds_since_check >= tracker_state.verify_interval_sec:
            return "verify"
        return "tracking"
    return "full"


class VitalsPipeline:
    def __init__(
        self,
        engine: Optional[OCREngine] = None,
        screen_tracking_enabled: bool = True,
        vlm_bootstrap_enabled: bool = False,
        vocabulary: dict = None,
        expected_vitals: dict = None,
    ):
        self._engine = engine or OCREngine()
        # Loaded ONCE here, not per-frame (classify_frame's own defaults
        # re-parse both YAMLs on every call if not given explicitly - fine
        # for the occasional unit-test call, wasteful for a real-time loop).
        self._vocabulary = vocabulary if vocabulary is not None else load_vocabulary()
        self._expected_vitals = expected_vitals if expected_vitals is not None else load_expected_vitals()
        self._tracker_state = ScreenTrackerState() if screen_tracking_enabled else None
        self._vlm_hint = VlmBootstrapHint() if vlm_bootstrap_enabled else None
        self._last_result: FrameResult = FrameResult()

    @property
    def tracker_state(self) -> Optional[ScreenTrackerState]:
        return self._tracker_state

    def detect(self, frame: np.ndarray):
        """Producer-thread half of a "full"/"verify" frame - see module
        docstring. Returns whatever OCREngine.detect() returns (raw
        dt_boxes); meaningless to call for a "tracking" kind frame (there's
        nothing to detect - use read_tracking_frame directly)."""
        return self._engine.detect(frame)

    def recognize_and_classify(self, frame: np.ndarray, dt_boxes) -> FrameResult:
        """Consumer-thread half of a "full" frame: recognize the boxes
        `detect()` already found, then classify. Also where a reference
        gets built/the VLM hint gets (re)started, exactly like the
        single-threaded `process_frame()`'s "full" branch."""
        boxes = self._engine.recognize(frame, dt_boxes)
        height, width = frame.shape[:2]
        result = classify_frame(
            boxes, frame_width=width, frame_height=height,
            vocabulary=self._vocabulary, expected_vitals=self._expected_vitals,
        )
        self._last_result = result
        self._maybe_start_vlm_hint(frame)
        self._maybe_lock_reference(result)
        return result

    def handle_tracking_frame(self, frame: np.ndarray) -> FrameResult:
        _mode, reference, _elapsed = self._tracker_state.snapshot()
        vitals = read_tracking_frame(self._engine, frame, reference)
        result = FrameResult(vitals=vitals)
        self._last_result = result
        return result

    def handle_verify_frame(self, frame: np.ndarray, dt_boxes=None) -> FrameResult:
        """A full classify_frame() - see extend_or_verify_reference's
        docstring for why this isn't a cheap label-only re-check: it both
        confirms the existing reference AND discovers labels that have
        appeared since it locked, extending the reference to cover them.
        Unlike a "tracking" frame, this DOES return a fresh, fully current
        FrameResult (we just did the full work anyway)."""
        _mode, reference, _elapsed = self._tracker_state.snapshot()
        if dt_boxes is None:
            dt_boxes = self._engine.detect(frame)
        boxes = self._engine.recognize(frame, dt_boxes)
        height, width = frame.shape[:2]
        result = classify_frame(
            boxes, frame_width=width, frame_height=height,
            vocabulary=self._vocabulary, expected_vitals=self._expected_vitals,
        )
        self._last_result = result

        new_reference, unchanged = extend_or_verify_reference(reference, result, self._tracker_state.quorum_ratio)
        if unchanged:
            self._tracker_state.set_tracking(new_reference)  # also resets the check timer
        else:
            on_reference_lost("verify quorum not met", None, time.time())
            self._tracker_state.set_cold()
        return result

    def process_frame(self, frame: np.ndarray) -> FrameResult:
        """Single synchronous call: runs the whole state machine for one
        frame (decide kind -> do it) and returns the resulting FrameResult.
        This is what benchmark/ocr_runner.py and a non-threaded main.py use;
        main.py's threaded loop instead calls detect()/recognize_and_classify()/
        handle_tracking_frame()/handle_verify_frame() directly, split across
        two threads."""
        kind = decide_frame_kind(self._tracker_state)
        if kind == "tracking":
            return self.handle_tracking_frame(frame)
        if kind == "verify":
            return self.handle_verify_frame(frame)
        dt_boxes = self.detect(frame)
        return self.recognize_and_classify(frame, dt_boxes)

    def _maybe_start_vlm_hint(self, frame: np.ndarray) -> None:
        if self._vlm_hint is None:
            return
        mode, _reference, _elapsed = (
            self._tracker_state.snapshot() if self._tracker_state is not None else ("cold", None, 0.0)
        )
        if mode == "cold":
            self._vlm_hint.start(frame)

    def _maybe_lock_reference(self, result: FrameResult) -> None:
        if self._tracker_state is None:
            return
        mode, _reference, _elapsed = self._tracker_state.snapshot()
        if mode != "cold":
            return
        reference = try_build_reference(result, self._tracker_state)
        if reference is not None:
            self._tracker_state.set_tracking(reference)

    def close(self) -> None:
        self._engine.close()
