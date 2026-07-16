# -*- coding: utf-8 -*-
"""
pipeline.py
===========
Color mask generation, combination, OCR inference, and annotation are all combined in this class.
This class does not know which backend (PaddleOCR / RKNN) is being used;
it only relies on the OCRBackend interface (infer()). This way,
when switching to RK3576, no changes are needed in this file.
"""

from typing import Dict, Tuple

import numpy as np

from color_masks import build_all_masks, build_combined_mask
from annotate import annotate_frame
from ocr_backend.base import OCRBackend


class OCRPipeline:
    def __init__(self, backend: OCRBackend):
        self.backend = backend

    def process_frame(self, frame: np.ndarray, active_channels: Dict[str, bool]) -> Tuple[np.ndarray, list]:
        """Frame: mask generate -> combine -> OCR -> annotate.

        Args:
            frame: Original BGR frame from video/camera.
            active_channels: Dictionary indicating which color channels are active (green, yellow, red, white, gray).

        Returns:
            Tuple[np.ndarray, list]: A tuple containing the annotated frame and the OCR results.
        """
        masks = build_all_masks(frame, active_channels)
        combined = build_combined_mask(masks, frame.shape)
        results = self.backend.infer(combined)

        output = frame.copy()
        annotate_frame(output, results, masks)
        return output, results