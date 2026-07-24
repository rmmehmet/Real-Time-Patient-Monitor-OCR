# -*- coding: utf-8 -*-
"""
ocr_backend/base.py
====================
Abstract interface every OCR backend (PaddleOCR, RKNN, ...) implements, so
pipeline.py/color_masks.py/annotate.py stay independent of the underlying
engine. To add a backend: create a class inheriting `OCRBackend`, wire it
into `get_backend()` in `__init__.py`, and add any config fields it needs.
"""

from abc import ABC, abstractmethod
from typing import Dict, List, Optional, Tuple, TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from profiler import FrameProfiler

# bbox: [[x1,y1],[x2,y2],[x3,y3],[x4,y4]]
BBox = List[List[float]]
# (bbox, text, confidence, channel) - channel comes from roi_merge's own
# classification pass, so annotate.py doesn't need to re-derive it.
OCRResult = Tuple[BBox, str, float, str]


class OCRBackend(ABC):
    """Detection + recognition backend interface. All backends must
    implement this interface."""

    @abstractmethod
    def detect_and_crop(
        self,
        image: np.ndarray,
        raw_image: Optional[np.ndarray] = None,
        masks: Optional[Dict[str, np.ndarray]] = None,
    ):
        """Detection + ROI Merge + Crop half of infer() (see infer()'s
        docstring for `image`/`raw_image`/`masks`). Returns an opaque,
        backend-defined "pending" object that recognize_and_merge() later
        consumes - callers (pipeline.py) never need to know its shape.

        Splitting infer() exactly here mirrors
        rk3576_deploy/infer_hsv_onnx_video.py's own detect_and_crop()/
        recognize_and_merge() thread split - lets app.py run Detection and
        Recognition on separate threads the same way for this backend.
        """
        raise NotImplementedError

    @abstractmethod
    def recognize_and_merge(self, pending) -> List[OCRResult]:
        """Recognition + OCR Result Merge half of infer() - runs recognition
        on whatever crops `pending` carries and returns the List[OCRResult]
        infer() itself returns. Must also update self.last_vitals.
        """
        raise NotImplementedError

    def infer(
        self,
        image: np.ndarray,
        raw_image: Optional[np.ndarray] = None,
        masks: Optional[Dict[str, np.ndarray]] = None,
    ) -> List[OCRResult]:
        """Runs OCR on the given image. Concrete default: composes
        detect_and_crop() + recognize_and_merge() sequentially, for callers
        (benchmarks, warmup()) that want one-call synchronous use rather
        than app.py's threaded producer/consumer split.

        Args:
            image: Color-masked image (BGR, black background) for detection.
            raw_image: Optional original unmasked frame - recognition crops
                from this instead of `image` when given, since `image`'s HSV
                threshold clips anti-aliased glyph edges. Falls back to `image`.
            masks: Optional pre-computed {channel: mask} for `image` - a
                performance hint a backend is free to ignore.

        Returns:
            List[OCRResult], empty if no text detected.
        """
        return self.recognize_and_merge(self.detect_and_crop(image, raw_image, masks))

    def warmup(self) -> None:
        """Optional: run a dummy inference to absorb first-call latency
        (esp. useful for RKNN/NPU engines)."""
        pass

    def close(self) -> None:
        """Optional: release resources (e.g., RKNN runtime.release())."""
        pass

    def attach_profilers(
        self,
        detect_profiler: Optional["FrameProfiler"] = None,
        recognize_profiler: Optional["FrameProfiler"] = None,
    ) -> None:
        """Optional: hook FrameProfilers into backend-internal stages (see
        paddle_profiling.py). Two separate profilers since detect_and_crop()
        and recognize_and_merge() may run on different threads, and
        FrameProfiler isn't thread-safe. No-op by default.
        """
        pass