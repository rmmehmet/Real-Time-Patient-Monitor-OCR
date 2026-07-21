# -*- coding: utf-8 -*-
"""
ocr_runner.py
=============
Runs the project's own pipeline (pipeline.py + ocr_backend/paddle_backend.py)
against a video, one frame per second, and returns the recognized vitals
dict (backend.last_vitals) for each second - the same {label: value} shape
build_label_value_output() produces, just resampled to one entry per second
of video instead of one per frame.

This is the single place that knows how to turn "a video" into "a per-second
prediction dict" - benchmark scripts should call run_ocr_per_second() rather
than re-deriving this loop, so the sampling logic (which frame represents
second t, what counts as "no reading") stays consistent across benchmarks.
"""
import warnings

warnings.filterwarnings("ignore")

import os
import sys
from typing import Dict, Optional, Sequence

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2

from config import OCRConfig
from ocr_backend import get_backend
from pipeline import OCRPipeline

DEFAULT_ACTIVE_CHANNELS = {"green": True, "yellow": True, "white": True, "red": True}


def run_ocr_per_second(
    video_path: str,
    fields: Sequence[str],
    active_channels: Optional[Dict[str, bool]] = None,
) -> Dict[int, Dict[str, str]]:
    """Processes `video_path` one frame per second and returns
    {time_s: {field: recognized_value_or_""}} for exactly the requested
    `fields` - any other key in a frame's last_vitals (a vital not in
    `fields`) is silently dropped, keeping the caller's comparison scope
    limited to what it asked for.

    A second with no matching video frame (past the end of the file) is
    simply absent from the returned dict; a second where the field wasn't
    in last_vitals at all maps to "" (not missing), so callers can treat
    "" uniformly as "OCR produced no reading" without a KeyError.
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

    predictions: Dict[int, Dict[str, str]] = {}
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
            predictions[t] = {field: vitals.get(field, "") for field in fields}
    finally:
        cap.release()
        backend.close()

    return predictions
