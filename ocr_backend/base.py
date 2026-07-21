# -*- coding: utf-8 -*-
"""
ocr_backend/base.py
====================
All OCR backends (PaddleOCR, RKNN, TFLite, etc.) must inherit
from this abstract base class and implement the infer() method.
The purpose of this abstraction is to allow code in pipeline.py, color_masks.py,
annotate.py, etc. to remain unchanged and independent of the underlying OCR engine
(PaddleOCR for PC/development or RKNN running on the NPU of RK3576).

This file is not meant to be run directly; it is imported by ocr_backend/__init__.py

New backends can be added by following these steps:
    1. Create a new backend class in ocr_backend/ (e.g., TFLiteBackend.py) that inherits from OCRBackend and implements the infer() method.
    2. get_backend() function in this file should be updated to include the new backend option.
    3. config.py should be updated to include any new configuration options needed for the new backend.
"""

from abc import ABC, abstractmethod
from typing import Dict, List, Optional, Tuple, TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from profiler import FrameProfiler

# bbox: [[x1,y1],[x2,y2],[x3,y3],[x4,y4]]
BBox = List[List[float]]
# (bbox, text, confidence, channel) - channel is whichever color group this
# box was classified under ("green"/"yellow"/"white"/"red"/"unknown"), from
# roi_merge.prepare_ocr_rois's own classification pass (see
# PaddleOCRBackend.infer) - annotate.py uses it directly instead of
# re-deriving the same classification a second time via
# color_masks.classify_channel.
OCRResult = Tuple[BBox, str, float, str]


class OCRBackend(ABC):
    """Detection + recognition backend interface. All backends must
    implement this interface."""

    @abstractmethod
    def infer(
        self,
        image: np.ndarray,
        raw_image: Optional[np.ndarray] = None,
        masks: Optional[Dict[str, np.ndarray]] = None,
    ) -> List[OCRResult]:
        """This method performs OCR inference on the provided image and returns
        a list of OCR results.

        Args:
            image: Color-masked image (BGR, black background) on which text
                detection (and any color classification) is performed.
            raw_image: Optional original, unmasked BGR frame, same size as
                `image`. When given, recognition should crop from this image
                instead of `image` - the HSV inRange threshold that produces
                `image` clips anti-aliased edges off thin glyphs (e.g. a small
                subscript digit next to full-height letters), which detection
                tolerates fine but recognition doesn't. Falls back to `image`
                if not given.
            masks: Optional pre-computed {channel: mask} for `image` (see
                color_masks.build_all_masks), from a caller that already built
                them for something else this frame (pipeline.py builds them
                for annotate.py, then passes the same dict here). Purely a
                performance hint to skip re-deriving them internally (e.g.
                PaddleOCRBackend forwards this straight to
                roi_merge.prepare_ocr_rois) - a backend that has no use for
                them (or doesn't do ROI-merge-style color classification at
                all) is free to ignore this parameter entirely.

        Returns:
            [(bbox, text, confidence), ...] list. An empty list is returned if no
            text is detected.
        """
        raise NotImplementedError

    def warmup(self) -> None:
        """Optional: perform a warmup inference with a dummy image. This is useful for
        reducing the initial latency in RKNN/NPU engines. The first inference is
        generally slower, so this step is recommended for RK3576.
        """
        pass

    def close(self) -> None:
        """Optional: release resources (e.g., RKNN runtime.release())."""
        pass

    def attach_profiler(self, profiler: "FrameProfiler") -> None:
        """Optional: hook a FrameProfiler into backend-internal stages, for
        backends that can report sub-stage timings (e.g. PaddleOCRBackend
        breaking its single infer() call down into detection/recognition
        sub-stages - see ocr_backend/paddle_profiling.py). No-op by default.
        """
        pass