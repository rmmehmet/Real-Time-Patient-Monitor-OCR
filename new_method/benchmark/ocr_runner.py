# -*- coding: utf-8 -*-
"""
ocr_runner.py
=============
Always constructs VitalsPipeline with screen_tracking_enabled=False -
deliberately, even though Faz B added real screen tracking to
VitalsPipeline's default. This function SEEKS to each second's nearest
frame directly (cap.set(CAP_PROP_POS_FRAMES, ...)) rather than decoding
sequentially, which only gives correct, independent-per-second readings
when every frame is processed independently (Faz A's always-full-detect
behavior). With tracking ON, two things would break under seek-based
sampling: (1) the tracker's cross-frame state (which vitals are "stable")
would see a discontinuous, non-representative sequence of frames instead
of real consecutive video, and (2) verify_interval_sec is measured in WALL
CLOCK seconds, not video seconds - jumping through 660 video-seconds in a
fraction of a real second would essentially never trigger a verify check.
value_benchmark.py/label_benchmark.py's reported numbers are meant to keep
measuring the same always-full-detect baseline Faz A originally reported,
not Faz B's tracking fast path - see benchmark/perf_benchmark.py for the
script that measures tracking's actual speed/accuracy tradeoff instead,
via real sequential decoding.
"""
import os
import sys
import warnings

warnings.filterwarnings("ignore")

from typing import Dict, Sequence

import cv2

# benchmark/ scripts run with cwd=new_method/benchmark (see value_benchmark.py/
# label_benchmark.py's own invocation in Task 13) - so unlike main.py (which
# gets "." for free from its own cwd), this file must ALSO add new_method's
# root itself, not just core/ and core/role_classifier/, or the dotted
# `from config.settings import SETTINGS` imports inside pipeline.py's
# dependency chain won't resolve.
_NEW_METHOD_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _NEW_METHOD_ROOT)
sys.path.insert(0, os.path.join(_NEW_METHOD_ROOT, "core"))
sys.path.insert(0, os.path.join(_NEW_METHOD_ROOT, "core", "role_classifier"))

from pipeline import VitalsPipeline


def _iter_raw_vitals(video_path: str):
    pipeline = VitalsPipeline(screen_tracking_enabled=False)
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Video acilamadi: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration_s = int(total_frames / fps) if fps else 0

    try:
        for t in range(duration_s + 1):
            frame_idx = int(round(t * fps)) if fps else 0
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ok, frame = cap.read()
            if not ok:
                break
            result = pipeline.process_frame(frame)
            yield t, {label: v["value"] or "" for label, v in result.vitals.items()}, \
                {v["raw_label"]: (v["value"] or "") for v in result.vitals.values()}
    finally:
        cap.release()
        pipeline.close()


def run_ocr_per_second(video_path: str, fields: Sequence[str]) -> Dict[int, Dict[str, str]]:
    return {t: {field: vitals.get(field, "") for field in fields} for t, vitals, _raw in _iter_raw_vitals(video_path)}


def run_ocr_labels_per_second(video_path: str) -> Dict[int, Dict[str, str]]:
    return {t: raw for t, _vitals, raw in _iter_raw_vitals(video_path)}


def _iter_raw_vitals_tracking(video_path: str):
    """Faz B counterpart of `_iter_raw_vitals` - screen_tracking_enabled=True,
    and DECODES EVERY FRAME SEQUENTIALLY instead of seeking, for exactly the
    two reasons `_iter_raw_vitals`'s own docstring gives for staying
    seek-based itself: the tracker's cross-frame state needs real
    consecutive frames to mean anything, and verify_interval_sec is
    wall-clock-based so seeking would never let it fire. Samples
    `pipeline.process_frame(frame)`'s result each time playback crosses a
    new integer second boundary - same technique (and reasoning) as
    pc_pipeline/benchmark/ocr_runner.py's own screen-tracking-aware
    rewrite. A "tracking"-kind frame's FrameResult only contains whichever
    labels are currently in the locked reference (see
    core/screen_tracker.py) - a label not yet tracked simply doesn't
    appear in `vitals` that second, which run_ocr_per_second_tracking's
    `vitals.get(field, "")` already treats as "no reading", so no special
    carry-over handling is needed here.
    """
    pipeline = VitalsPipeline(screen_tracking_enabled=True)
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Video acilamadi: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration_s = int(total_frames / fps) if fps else 0

    next_t = 0
    frame_index = -1
    try:
        while next_t <= duration_s:
            ok, frame = cap.read()
            if not ok:
                break
            frame_index += 1
            result = pipeline.process_frame(frame)

            target_frame_idx = int(round(next_t * fps)) if fps else 0
            while next_t <= duration_s and frame_index >= target_frame_idx:
                yield next_t, {label: (v["value"] or "") for label, v in result.vitals.items()}, \
                    {v["raw_label"]: (v["value"] or "") for v in result.vitals.values()}
                next_t += 1
                target_frame_idx = int(round(next_t * fps)) if fps else 0
    finally:
        cap.release()
        pipeline.close()


def run_ocr_per_second_tracking(video_path: str, fields: Sequence[str]) -> Dict[int, Dict[str, str]]:
    return {
        t: {field: vitals.get(field, "") for field in fields}
        for t, vitals, _raw in _iter_raw_vitals_tracking(video_path)
    }


def run_ocr_labels_per_second_tracking(video_path: str) -> Dict[int, Dict[str, str]]:
    return {t: raw for t, _vitals, raw in _iter_raw_vitals_tracking(video_path)}
