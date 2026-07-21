# -*- coding: utf-8 -*-
"""
pipeline.py
===========
Color mask generation, combination, OCR inference, and annotation are all combined in this class.
This class does not know which backend (PaddleOCR / RKNN) is being used;
it only relies on the OCRBackend interface (infer()). This way,
when switching to RK3576, no changes are needed in this file.
"""

from contextlib import nullcontext
from typing import Dict, Optional, Tuple

import numpy as np

from color_masks import build_all_masks, build_combined_mask
from annotate import annotate_frame
from ocr_backend.base import OCRBackend
from profiler import FrameProfiler


class OCRPipeline:
    def __init__(self, backend: OCRBackend):
        self.backend = backend

    def process_frame(
        self,
        frame: np.ndarray,
        active_channels: Dict[str, bool],
        profiler: Optional[FrameProfiler] = None,
        masks: Optional[Dict[str, np.ndarray]] = None,
        combined: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, list]:
        """Frame: mask generate -> combine -> OCR -> annotate.

        Args:
            frame: Original BGR frame from video/camera.
            active_channels: Dictionary indicating which color channels are active (green, yellow, red, white, gray).
            profiler: Optional FrameProfiler; when given, each stage below is timed under it.
            masks / combined: Optional pre-computed build_all_masks(frame,
                active_channels) / build_combined_mask(frame, masks) results -
                from a caller that already built them for this exact frame
                (e.g. main.py's FramePrefetcher builds them on a background
                thread, overlapped with the previous frame's GPU inference,
                instead of this method building them synchronously here).
                Recomputed internally (previous behavior, unchanged, still
                measured under "HSV Color Mask"/"Mask Combine") if not given.
        """
        measure = profiler.measure if profiler is not None else (lambda _name: nullcontext())

        if masks is None:
            with measure("HSV Color Mask"):
                masks = build_all_masks(frame, active_channels)
        if combined is None:
            with measure("Mask Combine"):
                combined = build_combined_mask(frame, masks)

        # backend.infer() is not wrapped in a single measure() here: when a
        # FrameProfiler has been attached via backend.attach_profiler(), the
        # backend already reports its own internal stages (e.g. PaddleOCRBackend
        # breaks this down into Detection/Recognition sub-stages - see
        # ocr_backend/paddle_profiling.py). Wrapping it again here would double count.
        # raw_image=frame: detection runs on the color-masked `combined` image
        # (background/graph noise removed), but recognition crops from the
        # original frame - see OCRBackend.infer's docstring for why (thin
        # glyphs like a subscript digit lose their anti-aliased edges to the
        # HSV inRange threshold that produced `combined`).
        # masks=masks: `masks` is already exactly what roi_merge's own color
        # classification would recompute from scratch for `combined` (see
        # prepare_ocr_rois' docstring for why they're guaranteed pixel-
        # identical) - passing it through saves a second full cv2.cvtColor +
        # 4x cv2.inRange pass over the frame every single frame.
        results = self.backend.infer(combined, raw_image=frame, masks=masks)

        with measure("Visualization"):
            # frame.copy() is kept deliberately (not a wasted allocation): it
            # gives annotate_frame a canvas independent from the caller's
            # `frame` reference, so process_frame never surprises a caller by
            # mutating the frame it was handed. The copy is a single ~O(H*W*3)
            # memcpy - negligible next to Detection/Recognition (measured in
            # the tens-to-hundreds of ms), so removing it would trade a real
            # safety guarantee for an unmeasurable gain.
            output = frame.copy()
            annotate_frame(output, results)

        return output, results