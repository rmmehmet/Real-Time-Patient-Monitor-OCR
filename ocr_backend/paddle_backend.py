# -*- coding: utf-8 -*-
"""
ocr_backend/paddle_backend.py
==============================
PaddleOCR tabanli OCRBackend implementasyonu (PC / gelistirme ortami icin).

FPS optimizasyonlari (orijinal script'ten korunmustur):
    - use_angle_cls=False  -> aci siniflandirma modeli kapali (STEP 1)
    - rec_batch_num        -> recognizer'a kutular batch halinde verilir (STEP 3)
    - Tek ocr() cagrisi    -> renk kanallari birlestirilip TEK det+rec
                              cagrisi yapilir (STEP 2, bu artik pipeline.py'de)

PaddleOCR surumleri arasinda init parametreleri (use_angle_cls vs
use_textline_orientation) ve ocr() ciktisi zaman zaman degisebilir; bu
yuzden constructor birden fazla parametre setiyle denenir.
"""

from typing import List

import numpy as np

from .base import OCRBackend, OCRResult


class PaddleOCRBackend(OCRBackend):
    def __init__(self, lang: str = "en", use_angle_cls: bool = False, rec_batch_num: int = 16):
        from paddleocr import PaddleOCR  # lazy import: RK3576 tarafinda bu paket kurulu olmayabilir

        self._engine = self._create_engine(PaddleOCR, lang, use_angle_cls, rec_batch_num)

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
            # Bazi PaddleOCR surumleri cls parametresini desteklemiyor olabilir.
            raw_result = self._engine.ocr(image)

        if not raw_result or raw_result[0] is None:
            return []

        parsed: List[OCRResult] = []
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