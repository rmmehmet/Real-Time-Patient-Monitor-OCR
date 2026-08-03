# -*- coding: utf-8 -*-
"""
pipeline.py
===========
Per-frame orchestration: color masks -> combine -> OCR -> annotate. Depends
only on the OCRBackend interface, never a concrete backend, so it's
identical regardless of which backend is active.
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
        """Detection half of process_frame(): masks -> combine ->
        backend.detect_and_crop(). Returns the backend's opaque "pending"
        object for recognize() to consume later, letting a caller (app.py)
        run this on one thread while a previous frame's recognize() runs on
        another.

        Args:
            Same as process_frame()'s masks/combined/profiler.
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
        -> annotate. Takes `frame` separately from `pending` since the
        backend's pending object carries no frame copy - drawing stays this
        module's responsibility.
        """
        measure = profiler.measure if profiler is not None else (lambda _name: nullcontext())

        results = self.backend.recognize_and_merge(pending)

        with measure("Visualization"):
            # Copy so annotate_frame never mutates the caller's own `frame` -
            # a single memcpy, negligible next to Detection/Recognition.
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
        """Synchronous, single-thread wrapper around detect() + recognize() -
        for callers (e.g. benchmark/ocr_runner.py) that don't need app.py's
        producer/consumer thread split.

        Args:
            frame: Original BGR frame from video/camera.
            active_channels: Which color channels are active.
            profiler: Optional FrameProfiler timing each stage.
            masks / combined: Optional pre-computed build_all_masks/
                build_combined_mask results; recomputed internally if not given.
        """
        pending = self.detect(frame, active_channels, profiler, masks=masks, combined=combined)
        return self.recognize(frame, pending, profiler)