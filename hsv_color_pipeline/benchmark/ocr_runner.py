# -*- coding: utf-8 -*-
"""
ocr_runner.py
=============
Runs the project's own pipeline against a video and exposes the recognized
vitals once per second, in two shapes:

    run_ocr_per_second()        - {time_s: {field: value_or_""}}, used by
                                   the VALUE benchmark (value_benchmark.py).
                                   Looks values up by canonical field name,
                                   so it silently returns "" whenever the
                                   pipeline's raw label key for that vital
                                   doesn't exactly equal the field name.
    run_ocr_labels_per_second()  - {time_s: {raw_label: value}}, the RAW
                                   backend.last_vitals dict as the pipeline
                                   produced it, keys untouched. Used by the
                                   LABEL benchmark (label_benchmark.py),
                                   which needs to see exactly what label
                                   text OCR recognized - "HR" vs "IR" vs
                                   "-HR" - not just whether it happened to
                                   equal the canonical name already.

Both share the same underlying per-second frame loop (_iter_raw_vitals) so
the sampling logic (which frame represents second t) never drifts between
the two benchmarks.

2026-07-27: screen-tracking-aware rewrite. Screen tracking (screen_tracker.py)
is STATEFUL - whether a given frame is read via full detection, the fast
value-only path, or a label-only verification depends entirely on what
happened on every earlier frame (has a reference locked in yet? how long
since the last check?). The previous version of this loop jumped straight to
each second's nearest frame via cap.set(POS_FRAMES, ...), processing each
sampled second in isolation - fine when every frame ran the same full-detect
path regardless of history, but with screen tracking enabled that isolation
means the system never accumulates the history needed to ever leave "cold"
mode, so a benchmark run would silently measure only the pre-tracking
behavior no matter what config.screen_tracking_enabled says. This version
decodes every frame of the video IN ORDER, running the exact same per-frame
dispatch app.py's producer/consumer loop runs (via app.py's own
_decide_frame_kind/_maybe_build_reference/_recognize_tracking/
_recognize_verify - reused directly, not reimplemented), and only samples
backend.last_vitals when a frame's position crosses each new integer-second
boundary. The per-second comparison-to-ground-truth methodology itself is
unchanged; only how each second's frame is reached changed (sequential
decode instead of seeking), which is what makes the historical mode/
reference state real.
"""
import warnings

warnings.filterwarnings("ignore")

import os
import sys
from typing import Dict, Iterator, Optional, Sequence, Tuple

_PIPELINE_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _PIPELINE_ROOT)  # app.py/cli.py live here
sys.path.insert(0, os.path.join(_PIPELINE_ROOT, "core"))  # config.py/pipeline.py/etc. live here

import cv2

import screen_tracker
from app import _decide_frame_kind, _maybe_build_reference, _recognize_tracking, _recognize_verify
from config import OCRConfig
from ocr_backend import get_backend
from pipeline import OCRPipeline
from profiler import FrameProfiler

DEFAULT_ACTIVE_CHANNELS = {"green": True, "yellow": True, "white": True, "red": True}


def _iter_raw_vitals(
    video_path: str,
    active_channels: Optional[Dict[str, bool]] = None,
    screen_tracking_enabled: bool = True,
) -> Iterator[Tuple[int, Dict[str, str]]]:
    """Yields (time_s, raw_last_vitals_dict) for one sample per second of
    `video_path`, in order, decoding every frame sequentially (see module
    docstring for why - screen tracking's mode/reference state is
    cumulative across all prior frames, so this can't jump-seek to isolated
    seconds the way the pre-tracking version did). `raw_last_vitals_dict` is
    exactly `backend.last_vitals` at the moment second `t` is crossed -
    untouched, whatever keys the pipeline actually produced (a "verify"-kind
    frame never updates last_vitals at all, exactly like app.py's real
    loop - that second's sample is simply whatever the last tracking/full
    frame left there).
    """
    active_channels = active_channels or DEFAULT_ACTIVE_CHANNELS

    config = OCRConfig()
    config.video_path = video_path
    config.screen_tracking_enabled = screen_tracking_enabled
    backend = get_backend(config)
    backend.warmup()
    pipeline = OCRPipeline(backend)
    tracker_state = screen_tracker.ScreenTrackerState() if config.screen_tracking_enabled else None
    # Single reusable no-op-printing profiler - _recognize_tracking()/
    # _recognize_verify() call profiler.measure(...) unconditionally (unlike
    # pipeline.detect()/recognize(), which accept profiler=None), and this
    # loop is single-threaded so sharing one instance across both roles is
    # safe (FrameProfiler's thread-safety caveat is about cross-thread use).
    profiler = FrameProfiler(print_every_n_frames=10**9)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Video acilamadi: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration_s = int(total_frames / fps) if fps else 0

    next_t = 0
    frame_index = -1  # becomes 0-based index of the frame just read
    try:
        while next_t <= duration_s:
            ok, frame = cap.read()
            if not ok:
                break
            frame_index += 1

            kind, tracking_reference = _decide_frame_kind(
                tracker_state, config.screen_change_check_interval_sec
            )
            if kind == "tracking":
                _recognize_tracking(backend, frame, tracking_reference, profiler)
            else:
                pending = pipeline.detect(frame, active_channels, profiler=None)
                if kind == "full":
                    pipeline.recognize(frame, pending, profiler=None)
                    if tracker_state is not None:
                        _maybe_build_reference(backend, tracker_state, config)
                else:  # "verify"
                    _recognize_verify(backend, frame, pending, tracker_state, config, profiler)

            target_frame_idx = int(round(next_t * fps)) if fps else 0
            while next_t <= duration_s and frame_index >= target_frame_idx:
                vitals = getattr(backend, "last_vitals", {})
                yield next_t, dict(vitals)
                next_t += 1
                target_frame_idx = int(round(next_t * fps)) if fps else 0
    finally:
        cap.release()
        backend.close()


def run_ocr_per_second(
    video_path: str,
    fields: Sequence[str],
    active_channels: Optional[Dict[str, bool]] = None,
    screen_tracking_enabled: bool = True,
) -> Dict[int, Dict[str, str]]:
    """Returns {time_s: {field: recognized_value_or_""}} for exactly the
    requested `fields` - any other key in a frame's last_vitals (a vital not
    in `fields`) is silently dropped, keeping the caller's comparison scope
    limited to what it asked for.

    A second with no matching video frame (past the end of the file) is
    simply absent from the returned dict; a second where the field wasn't
    in last_vitals at all maps to "" (not missing), so callers can treat
    "" uniformly as "OCR produced no reading" without a KeyError.
    """
    return {
        t: {field: vitals.get(field, "") for field in fields}
        for t, vitals in _iter_raw_vitals(video_path, active_channels, screen_tracking_enabled)
    }


def run_ocr_labels_per_second(
    video_path: str,
    active_channels: Optional[Dict[str, bool]] = None,
    screen_tracking_enabled: bool = True,
) -> Dict[int, Dict[str, str]]:
    """Returns {time_s: {raw_label: value}} - the untouched last_vitals dict
    per second, for the label benchmark to inspect what label text the
    pipeline actually produced (not just whether it happened to match a
    canonical name)."""
    return dict(_iter_raw_vitals(video_path, active_channels, screen_tracking_enabled))
