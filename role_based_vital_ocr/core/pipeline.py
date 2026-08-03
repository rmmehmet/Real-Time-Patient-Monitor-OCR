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
import threading
import time
from typing import Callable, Dict, Optional

import numpy as np

from config.settings import load_expected_vitals, load_vocabulary
from ocr_engine import OCREngine
from role_classifier import FrameResult, classify_frame
from roles import ScreenLayout
from screen_events import detect_alarm_banner, detect_screen_change, is_paused
from screen_state_classifier import classify_screen_state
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
        vocabulary: dict = None,
        expected_vitals: dict = None,
        llm_call: Optional[Callable[[str, str], str]] = None,
        persistent_loss_cycles: int = None,
    ):
        self._engine = engine or OCREngine()
        # Loaded ONCE here, not per-frame (classify_frame's own defaults
        # re-parse both YAMLs on every call if not given explicitly - fine
        # for the occasional unit-test call, wasteful for a real-time loop).
        self._vocabulary = vocabulary if vocabulary is not None else load_vocabulary()
        self._expected_vitals = expected_vitals if expected_vitals is not None else load_expected_vitals()
        self._tracker_state = (
            ScreenTrackerState(persistent_loss_cycles=persistent_loss_cycles) if screen_tracking_enabled else None
        )
        self._last_result: FrameResult = FrameResult()
        # Faz C (screen_state_classifier.py) - real RKLLM inference only
        # runs board-side (see that module's docstring), so this is None
        # (feature off) unless a caller injects a real implementation.
        self._llm_call = llm_call
        self._screen_mode_hint: Optional[str] = None
        self._screen_state_thread: Optional[threading.Thread] = None
        # Faz C (deterministic alarm severity) - detect_alarm_severity only
        # runs inside classify_frame, i.e. only on "full"/"verify" frames;
        # TRACKING frames (read_tracking_frame) never re-run role
        # classification and hardcode status=OK. This cache lets an alarm
        # confirmed at the last full/verify frame survive across the
        # TRACKING frames in between, instead of vanishing the instant
        # read_tracking_frame's own OK stomps it - see
        # docs/superpowers/specs/2026-08-01-tracking-mode-alarm-persistence-design.md.
        self._last_alarm_severities: Dict[str, str] = {}
        # See handle_verify_frame's own comment: guarantees one
        # screen_state_classifier call on the first VERIFY cycle of a run,
        # independent of whether a real persistent reference loss ever
        # happens.
        self._screen_state_primed = False

    @property
    def tracker_state(self) -> Optional[ScreenTrackerState]:
        return self._tracker_state

    @property
    def screen_mode_hint(self) -> Optional[str]:
        """Most recent screen_state_classifier verdict, or None if the
        feature is off (no llm_call injected) or hasn't triggered yet.
        Informational only - never drives any automatic action (see the
        design doc's constraints)."""
        return self._screen_mode_hint

    @property
    def screen_state_thread(self) -> Optional[threading.Thread]:
        """The background thread from the most recent trigger, or None if
        it has never triggered. Exposed so callers/tests can `.join()` it -
        production code never needs to (fire-and-forget by design)."""
        return self._screen_state_thread

    def detect(self, frame: np.ndarray):
        """Producer-thread half of a "full"/"verify" frame - see module
        docstring. Returns whatever OCREngine.detect() returns (raw
        dt_boxes); meaningless to call for a "tracking" kind frame (there's
        nothing to detect - use read_tracking_frame directly)."""
        return self._engine.detect(frame)

    def recognize_and_classify(self, frame: np.ndarray, dt_boxes) -> FrameResult:
        """Consumer-thread half of a "full" frame: recognize the boxes
        `detect()` already found, then classify. Also where a reference
        gets (re)built, exactly like the single-threaded `process_frame()`'s
        "full" branch."""
        boxes = self._engine.recognize(frame, dt_boxes)
        height, width = frame.shape[:2]
        result = classify_frame(
            boxes, frame_width=width, frame_height=height,
            vocabulary=self._vocabulary, expected_vitals=self._expected_vitals,
        )
        result.alarm_banners = detect_alarm_banner(result, self._expected_vitals)
        self._update_alarm_cache(result)
        self._last_result = result
        self._maybe_lock_reference(result, frame)
        return result

    def handle_tracking_frame(self, frame: np.ndarray) -> FrameResult:
        _mode, reference, _elapsed = self._tracker_state.snapshot()
        vitals = read_tracking_frame(self._engine, frame, reference)
        for label, info in vitals.items():
            cached_status = self._last_alarm_severities.get(label)
            if cached_status is not None:
                info["status"] = cached_status
        result = FrameResult(vitals=vitals)
        self._last_result = result
        return result

    def _update_alarm_cache(self, result: FrameResult) -> None:
        """Refreshed every full/verify classify_frame call (the only place
        detect_alarm_severity runs) - a vital keeps its cached ALARM_HIGH/LOW
        only until a fresh full/verify frame either confirms or clears it."""
        for label, info in result.vitals.items():
            status = info.get("status")
            if status in ("ALARM_HIGH", "ALARM_LOW"):
                self._last_alarm_severities[label] = status
            else:
                self._last_alarm_severities.pop(label, None)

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
        result.alarm_banners = detect_alarm_banner(result, self._expected_vitals)
        self._update_alarm_cache(result)
        self._last_result = result

        if not self._screen_state_primed:
            # Guaranteed one-shot trigger, independent of the persistent-
            # loss mechanism below: on a stable video the reference never
            # gets lost for 3 consecutive VERIFY cycles, so
            # _maybe_trigger_screen_state_classification could otherwise
            # go the entire run without ever firing - leaving no evidence
            # Faz C's LLM wiring (thread, console print, GUI panel) is
            # actually working. Firing it once on the very first VERIFY
            # cycle of a run (~verify_interval_sec after start) gives an
            # early, real screen_mode_hint for every run while leaving the
            # loss-triggered mechanism below untouched for its own job
            # (detecting genuine, ongoing screen-state changes).
            self._screen_state_primed = True
            self._maybe_trigger_screen_state_classification(result, frame)

        if reference is None:
            # Race between main.py's producer (decides frame kind ONE
            # frame ahead) and consumer (does the actual work): the
            # producer committed to "verify" while a reference still
            # existed, but a PRIOR verify frame's own failure already
            # dropped it (set_cold()) by the time this frame reaches the
            # consumer - reference is stale, not really available anymore.
            # Treat this frame like a cold one instead of crashing on
            # extend_or_verify_reference's own None dereference.
            self._maybe_lock_reference(result, frame)
            return result

        new_reference, unchanged = extend_or_verify_reference(reference, result, self._tracker_state.quorum_ratio)
        if unchanged:
            new_layout = ScreenLayout(frozenset(new_reference.value_quads_by_label.keys()), is_paused(result))
            result.screen_change = detect_screen_change(self._tracker_state.last_known_layout, new_layout)
            self._tracker_state.last_known_layout = new_layout
            self._tracker_state.set_tracking(new_reference)  # also resets the check timer
        else:
            on_reference_lost("verify quorum not met", None, time.time())
            if self._tracker_state.reference_loss_tracker.on_verify_failed():
                self._maybe_trigger_screen_state_classification(result, frame)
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

    def _maybe_lock_reference(self, result: FrameResult, frame: Optional[np.ndarray] = None) -> None:
        if self._tracker_state is None:
            return
        mode, _reference, elapsed = self._tracker_state.snapshot()
        if mode != "cold":
            return
        reference = try_build_reference(result, self._tracker_state)
        if reference is not None:
            new_layout = ScreenLayout(frozenset(reference.value_quads_by_label.keys()), is_paused(result))
            result.screen_change = detect_screen_change(self._tracker_state.last_known_layout, new_layout)
            self._tracker_state.last_known_layout = new_layout
            self._tracker_state.set_tracking(reference)
        elif elapsed >= self._tracker_state.verify_interval_sec:
            # Faz C: still COLD after another full verify_interval_sec with
            # no successful (re)lock - e.g. a genuine menu/settings screen
            # with no readable vitals never reaches handle_verify_frame's
            # own failure branch at all (that requires TRACKING mode first)
            # - so persistent loss also has to be checked from here, on the
            # same cadence, or it could get stuck at 1 forever.
            if self._tracker_state.reference_loss_tracker.on_verify_failed():
                self._maybe_trigger_screen_state_classification(result, frame)
            self._tracker_state.reset_check_timer()

    def _maybe_trigger_screen_state_classification(self, result: FrameResult, frame: Optional[np.ndarray] = None) -> None:
        """Fire-and-forget: runs classify_screen_state() in a background
        thread so the producer/consumer video loop is never blocked (see
        the design doc's "Mimari - Asenkron" section). A no-op if no
        llm_call was injected (feature off by default - PC-side has no real
        RKLLM Runtime to call, see screen_state_classifier's docstring).

        `frame` is only meaningful for an image-based backend
        (core/vlm_engine.py's FlorenceVlmEngine) - the text-only
        TransformersLlmEngine never looks at it. Rather than changing
        classify_screen_state's own `llm_call: Callable[[str, str], str]`
        contract (which both backends must still satisfy identically - see
        main.py's "pick exactly one" flag), an image-based backend instead
        exposes an optional `set_frame(frame)` method that primes its NEXT
        call with the current frame; detected here via a plain `hasattr`
        check so TransformersLlmEngine (which has no such method) is
        completely unaffected. Copied (not the caller's own array) since
        classify_screen_state runs in a background thread after this
        returns, while the video loop's own frame buffer may already be
        reused for the next frame by then."""
        if self._llm_call is None:
            return
        if frame is not None and hasattr(self._llm_call, "set_frame"):
            self._llm_call.set_frame(frame.copy())
        persistent_loss_cycles = self._tracker_state.reference_loss_tracker.persistent_loss_cycles

        def _run() -> None:
            hint = classify_screen_state(result, persistent_loss_cycles, self._llm_call)
            self._screen_mode_hint = hint
            print(f"[screen_state_classifier] screen_mode_hint={hint}")

        thread = threading.Thread(target=_run, daemon=True)
        self._screen_state_thread = thread
        thread.start()

    def close(self) -> None:
        self._engine.close()
