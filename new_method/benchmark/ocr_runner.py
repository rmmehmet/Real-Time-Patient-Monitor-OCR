# -*- coding: utf-8 -*-
"""
ocr_runner.py
=============
Faz A version: no screen-tracking state machine to carry across frames
(unlike pc_pipeline/benchmark/ocr_runner.py, which has to decode
sequentially for exactly that reason) - every frame is independent, so
this can safely seek to each second's nearest frame directly.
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
    pipeline = VitalsPipeline()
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
