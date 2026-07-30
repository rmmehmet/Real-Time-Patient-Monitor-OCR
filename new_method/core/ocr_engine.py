# -*- coding: utf-8 -*-
"""
ocr_engine.py
=============
Thin PaddleOCR wrapper. Faz A always runs a full detect+recognize pass
every frame (no ROI-only fast path yet - that's Faz B's screen_tracker,
explicitly out of scope for this plan) via a single `run()` call, since
the role classifier needs recognized TEXT for every detected box before it
can decide which boxes even matter (unlike pc_pipeline/'s pre-recognition
ROI pruning, which only works because it already knows geometric
label/value pairing rules - this project deliberately does not).
"""
from typing import List

import numpy as np

from roles import RawOCRBox

DEFAULT_DET_DB_UNCLIP_RATIO = 3.0


class OCREngine:
    def __init__(self, lang: str = "en", det_db_unclip_ratio: float = DEFAULT_DET_DB_UNCLIP_RATIO):
        from paddleocr import PaddleOCR  # lazy: keeps `import role_classifier` paddle-free for pure unit tests

        self._engine = self._create_engine(PaddleOCR, lang, det_db_unclip_ratio)

    @staticmethod
    def _create_engine(PaddleOCR, lang: str, det_db_unclip_ratio: float):
        try:
            return PaddleOCR(use_angle_cls=False, lang=lang, show_log=False, det_db_unclip_ratio=det_db_unclip_ratio)
        except TypeError:
            pass
        try:
            return PaddleOCR(use_angle_cls=False, lang=lang, det_db_unclip_ratio=det_db_unclip_ratio)
        except TypeError:
            pass
        return PaddleOCR(use_angle_cls=False, lang=lang)

    def run(self, frame: np.ndarray) -> List[RawOCRBox]:
        raw = self._engine.ocr(frame, cls=False)
        if not raw or raw[0] is None:
            return []
        boxes = []
        for quad, (text, confidence) in raw[0]:
            xs = [p[0] for p in quad]
            ys = [p[1] for p in quad]
            boxes.append(RawOCRBox(text=text, confidence=float(confidence), bbox=(min(xs), min(ys), max(xs), max(ys))))
        return boxes

    def close(self) -> None:
        pass
