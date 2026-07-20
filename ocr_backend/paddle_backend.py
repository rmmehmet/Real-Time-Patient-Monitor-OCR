# -*- coding: utf-8 -*-
"""
ocr_backend/paddle_backend.py
==============================
PaddleOCR backend implementation. This backend uses the PaddleOCR library to 
perform text detection and recognition.(PC / for development environment).

FPS optimizations (originally written for RK3576) are applied here as well:
    - use_angle_cls=False  -> angle classification disabled (STEP 1)
    - rec_batch_num        -> bbox recognition batch size (STEP 3)
    - Single ocr() call    -> color channels combined into a single det+rec
                              call (STEP 2, this is now done in pipeline.py)

PaddleOCR versions may have different initialization parameters (use_angle_cls vs
use_textline_orientation) and ocr() output formats; therefore, the constructor is tested with multiple parameter sets.
"""

from contextlib import nullcontext
from typing import List
import numpy as np
from .base import OCRBackend, OCRResult

class PaddleOCRBackend(OCRBackend):
    def __init__(self, lang: str = "en", use_angle_cls: bool = False, rec_batch_num: int = 16):
        from paddleocr import PaddleOCR  # lazy import: RK3576 board does not have PaddleOCR installed, only PC/development environment does

        self._engine = self._create_engine(PaddleOCR, lang, use_angle_cls, rec_batch_num)
        self._profiler = None

    @staticmethod
    def _create_engine(PaddleOCR, lang: str, use_angle_cls: bool, rec_batch_num: int):
        try:
            return PaddleOCR(
                use_angle_cls=use_angle_cls, lang=lang, show_log=False,
                rec_batch_num=rec_batch_num,
            )
        except TypeError:
            pass
        try:
            return PaddleOCR(use_angle_cls=use_angle_cls, lang=lang, rec_batch_num=rec_batch_num)
        except TypeError:
            pass
        try:
            return PaddleOCR(use_angle_cls=use_angle_cls, lang=lang)
        except TypeError:
            pass
        return PaddleOCR(lang=lang)

    def infer(self, image: np.ndarray) -> List[OCRResult]:
        try:
            raw_result = self._engine.ocr(image, cls=False)
        except TypeError:
            # Some versions of PaddleOCR may not have the cls parameter; fallback to default behavior
            raw_result = self._engine.ocr(image)

        if not raw_result or raw_result[0] is None:
            return []

        if self._profiler is not None:
            # Exact sum of the three Recognition sub-stages already measured
            # above (via the engine hooks attached in attach_profiler()) -
            # not an estimate, just addition of real, already-recorded values.
            recognition_total = (
                self._profiler.peek("Recognition Preprocess")
                + self._profiler.peek("Recognition Inference")
                + self._profiler.peek("Recognition Decode")
            )
            self._profiler.record_value("Recognition Total", recognition_total)

        measure = self._profiler.measure if self._profiler is not None else (lambda _name: nullcontext())
        parsed: List[OCRResult] = []
        with measure("OCR Result Merge"):
            for line in raw_result[0]:
                bbox, (text, confidence) = line
                parsed.append((bbox, text, confidence))
        return parsed

    def warmup(self) -> None:
        dummy = np.zeros((64, 256, 3), dtype=np.uint8)
        try:
            self.infer(dummy)
        except Exception:
            pass

    def attach_profiler(self, profiler) -> None:
        from .paddle_profiling import instrument_paddle_engine

        self._profiler = profiler
        instrument_paddle_engine(self._engine, profiler)