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

    def detect(
        self,
        frame: np.ndarray,
        active_channels: Dict[str, bool],
        profiler: Optional[FrameProfiler] = None,
        masks: Optional[Dict[str, np.ndarray]] = None,
        combined: Optional[np.ndarray] = None,
    ):
        """Detection half of process_frame(): mask generate -> combine ->
        backend.detect_and_crop(). Returns the backend's opaque "pending"
        object, unchanged, for recognize() to consume later - lets a caller
        (main.py) run this on one thread while a previous frame's
        recognize() runs on another (pipeline parallelism, mirroring
        rk3576_deploy/infer_hsv_onnx_video.py's detect_and_crop()/
        recognize_and_merge() thread split, commit 938d35e).

        Args: same as process_frame()'s masks/combined/profiler - see that
        method's docstring for why masks/combined can be precomputed by a
        caller.
        """
        measure = profiler.measure if profiler is not None else (lambda _name: nullcontext())

        if masks is None:
            with measure("HSV Color Mask"):
                masks = build_all_masks(frame, active_channels)
        if combined is None:
            with measure("Mask Combine"):
                combined = build_combined_mask(frame, masks)

        return self.backend.detect_and_crop(combined, raw_image=frame, masks=masks)

    def recognize(
        self,
        frame: np.ndarray,
        pending,
        profiler: Optional[FrameProfiler] = None,
    ) -> Tuple[np.ndarray, list]:
        """Recognition half of process_frame(): backend.recognize_and_merge()
        -> annotate. Takes the original `frame` separately from `pending`
        (the backend's pending object doesn't carry a frame copy - drawing
        stays pipeline.py's responsibility, not the backend's) plus whatever
        detect() returned for this same frame.
        """
        measure = profiler.measure if profiler is not None else (lambda _name: nullcontext())

        results = self.backend.recognize_and_merge(pending)

        with measure("Visualization"):
            # frame.copy() is kept deliberately (not a wasted allocation): it
            # gives annotate_frame a canvas independent from the caller's
            # `frame` reference, so recognize() never surprises a caller by
            # mutating the frame it was handed. The copy is a single ~O(H*W*3)
            # memcpy - negligible next to Detection/Recognition (measured in
            # the tens-to-hundreds of ms), so removing it would trade a real
            # safety guarantee for an unmeasurable gain.
            output = frame.copy()
            annotate_frame(output, results)

        return output, results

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
                from a caller that already built them for this exact frame.
                Recomputed internally (previous behavior, unchanged, still
                measured under "HSV Color Mask"/"Mask Combine") if not given.

        Synchronous, single-thread convenience wrapper around detect() +
        recognize() - for callers that don't need main.py's producer/
        consumer thread split (e.g. benchmark/ocr_runner.py). Behavior is
        byte-for-byte the same as before this method was split.
        """
        pending = self.detect(frame, active_channels, profiler, masks=masks, combined=combined)
        return self.recognize(frame, pending, profiler)