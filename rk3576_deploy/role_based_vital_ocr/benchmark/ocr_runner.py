# -*- coding: utf-8 -*-
"""
ocr_runner.py
=============
RK3576/NPU port of ../../new_method/benchmark/ocr_runner.py - same
seek-based (Faz A, screen_tracking_enabled=False) and sequential-decode
(Faz B, --tracking) sampling strategy and reasoning (see the PC version's
own docstring for why seek-based sampling is deliberately wrong for
tracking mode). Only difference: `_build_engine()` constructs the
RKNN-backed `OCREngine` (../core/ocr_engine.py) instead of PaddleOCR's,
parameterized by `--engine`/`--det-model`/`--rec-model`/`--char-dict`/`--core`
(see value_benchmark.py/label_benchmark.py's own CLI flags) rather than
PaddleOCR's zero-argument default constructor.

Cannot be run on THIS machine (dev/PC) - needs either `--engine rknn-sim`
(WSL + rknn-toolkit2) or `--engine board` on the actual RK3576 device.
"""
import os
import sys
import warnings

warnings.filterwarnings("ignore")

from typing import Dict, Sequence

import cv2

_HERE = os.path.dirname(os.path.abspath(__file__))
_NEW_METHOD_ROOT = os.path.dirname(_HERE)
sys.path.insert(0, _NEW_METHOD_ROOT)
sys.path.insert(0, os.path.join(_NEW_METHOD_ROOT, "core"))
sys.path.insert(0, os.path.join(_NEW_METHOD_ROOT, "core", "role_classifier"))

from ocr_engine import OCREngine
from pipeline import VitalsPipeline

_MODELS_DIR = os.path.join(_NEW_METHOD_ROOT, "models")


def _build_engine(engine_name: str, det_model: str, rec_model: str, char_dict: str, core: str) -> OCREngine:
    return OCREngine(
        engine_name=engine_name,
        det_model=det_model or os.path.join(_MODELS_DIR, "det_pp_en.rknn"),
        rec_model=rec_model or os.path.join(_MODELS_DIR, "rec_pp_en.rknn"),
        char_dict_path=char_dict or os.path.join(_MODELS_DIR, "en_dict.txt"),
        core=core,
    )


def _iter_raw_vitals(video_path: str, engine_name: str, det_model: str, rec_model: str, char_dict: str, core: str):
    pipeline = VitalsPipeline(engine=_build_engine(engine_name, det_model, rec_model, char_dict, core), screen_tracking_enabled=False)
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


def run_ocr_per_second(
    video_path: str, fields: Sequence[str],
    engine_name: str = "board", det_model: str = None, rec_model: str = None, char_dict: str = None, core: str = "auto",
) -> Dict[int, Dict[str, str]]:
    return {
        t: {field: vitals.get(field, "") for field in fields}
        for t, vitals, _raw in _iter_raw_vitals(video_path, engine_name, det_model, rec_model, char_dict, core)
    }


def run_ocr_labels_per_second(
    video_path: str,
    engine_name: str = "board", det_model: str = None, rec_model: str = None, char_dict: str = None, core: str = "auto",
) -> Dict[int, Dict[str, str]]:
    return {t: raw for t, _vitals, raw in _iter_raw_vitals(video_path, engine_name, det_model, rec_model, char_dict, core)}


def _iter_raw_vitals_tracking(video_path: str, engine_name: str, det_model: str, rec_model: str, char_dict: str, core: str):
    """Faz B counterpart of `_iter_raw_vitals` - screen_tracking_enabled=True,
    and DECODES EVERY FRAME SEQUENTIALLY instead of seeking - see the PC
    version's own docstring for the full reasoning (tracker cross-frame
    state + wall-clock verify_interval_sec both need real consecutive
    frames, not a seek-based jump)."""
    pipeline = VitalsPipeline(engine=_build_engine(engine_name, det_model, rec_model, char_dict, core), screen_tracking_enabled=True)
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


def run_ocr_per_second_tracking(
    video_path: str, fields: Sequence[str],
    engine_name: str = "board", det_model: str = None, rec_model: str = None, char_dict: str = None, core: str = "auto",
) -> Dict[int, Dict[str, str]]:
    return {
        t: {field: vitals.get(field, "") for field in fields}
        for t, vitals, _raw in _iter_raw_vitals_tracking(video_path, engine_name, det_model, rec_model, char_dict, core)
    }


def run_ocr_labels_per_second_tracking(
    video_path: str,
    engine_name: str = "board", det_model: str = None, rec_model: str = None, char_dict: str = None, core: str = "auto",
) -> Dict[int, Dict[str, str]]:
    return {
        t: raw
        for t, _vitals, raw in _iter_raw_vitals_tracking(video_path, engine_name, det_model, rec_model, char_dict, core)
    }
