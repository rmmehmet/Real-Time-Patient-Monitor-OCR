# -*- coding: utf-8 -*-
"""
pipeline.py
===========
Faz A orchestration: one frame in, one FrameResult out. Always a full
OCR pass - no screen tracking, no VLM bootstrap (Faz B, separate plan).
"""
from typing import Optional

import numpy as np

from ocr_engine import OCREngine
from role_classifier import FrameResult, classify_frame


class VitalsPipeline:
    def __init__(self, engine: Optional[OCREngine] = None):
        self._engine = engine or OCREngine()

    def process_frame(self, frame: np.ndarray) -> FrameResult:
        boxes = self._engine.run(frame)
        height, width = frame.shape[:2]
        return classify_frame(boxes, frame_width=width, frame_height=height)

    def close(self) -> None:
        self._engine.close()
