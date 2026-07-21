# -*- coding: utf-8 -*-
"""
ocr_runner.py
=============
Runs the project's own pipeline (pipeline.py + ocr_backend/paddle_backend.py)
against a video, one frame per second, and exposes the recognized vitals
per second in two shapes:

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
"""
import warnings

warnings.filterwarnings("ignore")

import os
import sys
from typing import Dict, Iterator, Optional, Sequence, Tuple

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2

from config import OCRConfig
from ocr_backend import get_backend
from pipeline import OCRPipeline

DEFAULT_ACTIVE_CHANNELS = {"green": True, "yellow": True, "white": True, "red": True}


def _iter_raw_vitals(
    video_path: str,
    active_channels: Optional[Dict[str, bool]] = None,
) -> Iterator[Tuple[int, Dict[str, str]]]:
    """Yields (time_s, raw_last_vitals_dict) for one frame per second of
    `video_path`, in order. `raw_last_vitals_dict` is exactly
    `backend.last_vitals` for that frame - untouched, whatever keys the
    pipeline actually produced.
    """
    active_channels = active_channels or DEFAULT_ACTIVE_CHANNELS

    config = OCRConfig()
    config.video_path = video_path
    backend = get_backend(config)
    backend.warmup()
    pipeline = OCRPipeline(backend)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Video acilamadi: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration_s = int(total_frames / fps) if fps else 0

    try:
        for t in range(duration_s + 1):
            frame_idx = int(round(t * fps))
            if frame_idx >= total_frames:
                break
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ok, frame = cap.read()
            if not ok:
                continue

            pipeline.process_frame(frame, active_channels, profiler=None)
            vitals = getattr(backend, "last_vitals", {})
            yield t, dict(vitals)
    finally:
        cap.release()
        backend.close()


def run_ocr_per_second(
    video_path: str,
    fields: Sequence[str],
    active_channels: Optional[Dict[str, bool]] = None,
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
        for t, vitals in _iter_raw_vitals(video_path, active_channels)
    }


def run_ocr_labels_per_second(
    video_path: str,
    active_channels: Optional[Dict[str, bool]] = None,
) -> Dict[int, Dict[str, str]]:
    """Returns {time_s: {raw_label: value}} - the untouched last_vitals dict
    per second, for the label benchmark to inspect what label text the
    pipeline actually produced (not just whether it happened to match a
    canonical name)."""
    return dict(_iter_raw_vitals(video_path, active_channels))
