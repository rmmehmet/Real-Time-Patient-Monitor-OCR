# -*- coding: utf-8 -*-
"""Stdlib unittest coverage for PaddleOCRBackend's screen-tracking additions
(recognize_value_rois/recognize_pending_labels_only). Requires paddleocr
installed (PC dev environment) - see module docstring. Run directly:
    python hsv_color_pipeline/tests/test_paddle_backend_screen_tracking.py -v
"""
import os
import sys
import types
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "core"))

# Importing paddleocr here (before paddle_backend, and before any
# PaddleOCRBackend.__new__() bypass of __init__) triggers the same sys.path
# bootstrap paddleocr.paddleocr does internally (it appends its own package
# dir to sys.path so its bundled `tools.infer.predict_system` resolves as a
# top-level import). In production this always happens because __init__()
# does `from paddleocr import PaddleOCR` before any recognition call; the
# stubbed-out backends below skip __init__, so it must happen here instead.
import paddleocr  # noqa: F401

import tools.infer.predict_system as predict_system

from ocr_backend.paddle_backend import PaddleOCRBackend, _PendingRecognition
from ocr_backend.paddle_profiling import instrument_detector_stages


class _StubEngine:
    def __init__(self, rec_results, drop_score=0.5):
        self._rec_results = rec_results
        self.drop_score = drop_score
        self.args = None

    def text_recognizer(self, crops):
        return list(self._rec_results[: len(crops)]), None


def _make_backend(rec_results, drop_score=0.5):
    backend = PaddleOCRBackend.__new__(PaddleOCRBackend)
    backend._engine = _StubEngine(rec_results, drop_score)
    return backend


class RecognizeValueRoisTests(unittest.TestCase):
    def test_maps_keys_to_recognized_results(self):
        raw_image = np.zeros((100, 200, 3), dtype=np.uint8)
        quads = {
            "HR": [[10, 10], [40, 10], [40, 30], [10, 30]],
            "SpO2": [[60, 10], [90, 10], [90, 30], [60, 30]],
        }
        backend = _make_backend(rec_results=[("78", 0.9), ("100", 0.8)])

        result = backend.recognize_value_rois(raw_image, quads)

        self.assertEqual(result, {"HR": ("78", 0.9), "SpO2": ("100", 0.8)})

    def test_drops_results_below_drop_score(self):
        raw_image = np.zeros((100, 200, 3), dtype=np.uint8)
        quads = {"HR": [[10, 10], [40, 10], [40, 30], [10, 30]]}
        backend = _make_backend(rec_results=[("78", 0.1)], drop_score=0.5)

        result = backend.recognize_value_rois(raw_image, quads)

        self.assertEqual(result, {})

    def test_empty_quads_returns_empty_without_calling_recognizer(self):
        backend = _make_backend(rec_results=[])
        result = backend.recognize_value_rois(np.zeros((10, 10, 3), dtype=np.uint8), {})
        self.assertEqual(result, {})


class RecognizePendingLabelsOnlyTests(unittest.TestCase):
    def test_recognizes_only_label_side_of_pairs(self):
        pending = _PendingRecognition(
            dt_boxes=None,
            pairs=[(0, 1), (2, 3)],
            needed_indices=[0, 1, 2, 3],
            img_crop_list=["crop0", "crop1", "crop2", "crop3"],
            channel_by_index={},
        )
        backend = _make_backend(rec_results=[("HR", 0.9), ("Pulse", 0.9)])

        result = backend.recognize_pending_labels_only(pending)

        self.assertEqual(set(result.keys()), {0, 2})
        self.assertEqual(result[0][0], "HR")
        self.assertEqual(result[2][0], "Pulse")

    def test_empty_pairs_returns_empty(self):
        pending = _PendingRecognition(
            dt_boxes=None, pairs=[], needed_indices=[], img_crop_list=[], channel_by_index={},
        )
        backend = _make_backend(rec_results=[])
        self.assertEqual(backend.recognize_pending_labels_only(pending), {})


class _FakeProfiler:
    """Records which stages `.measure()` was entered for, without any actual
    timing - stands in for a producer-thread FrameProfiler in the tests
    below, so we can assert `recognize_value_rois()` never touches it."""

    def __init__(self):
        self.calls = []

    def measure(self, stage):
        calls = self.calls

        class _CM:
            def __enter__(self_inner):
                calls.append(stage)
                return self_inner

            def __exit__(self_inner, *exc_info):
                return False

        return _CM()


class CropFunctionThreadSafetyTests(unittest.TestCase):
    """Regression coverage for the cross-thread FrameProfiler corruption bug:
    recognize_value_rois() (called from the consumer thread) must never call
    into the crop functions instrument_detector_stages() bound to a
    producer-thread profiler - see paddle_profiling._instrument_crop_functions
    and PaddleOCRBackend._crop_functions_thread_safe().
    """

    _PATCHED_NAMES = (
        "get_rotate_crop_image",
        "get_minarea_rect_crop",
        "_unpatched_get_rotate_crop_image",
        "_unpatched_get_minarea_rect_crop",
    )

    def setUp(self):
        # instrument_detector_stages() monkey-patches module-level state on
        # tools.infer.predict_system that persists across tests - snapshot
        # and restore it so this test class doesn't leak patches into others.
        self._saved = {name: getattr(predict_system, name, None) for name in self._PATCHED_NAMES}

    def tearDown(self):
        for name, value in self._saved.items():
            if value is None:
                if hasattr(predict_system, name):
                    delattr(predict_system, name)
            else:
                setattr(predict_system, name, value)

    def test_recognize_value_rois_never_records_into_producer_profiler(self):
        producer_profiler = _FakeProfiler()
        fake_engine = types.SimpleNamespace(text_detector=None)
        instrument_detector_stages(fake_engine, producer_profiler)  # simulates app.py's producer-side attach_profilers()

        backend = _make_backend(rec_results=[("78", 0.9)])
        raw_image = np.zeros((100, 200, 3), dtype=np.uint8)
        quads = {"HR": [[10, 10], [40, 10], [40, 30], [10, 30]]}

        result = backend.recognize_value_rois(raw_image, quads)

        self.assertEqual(result, {"HR": ("78", 0.9)})
        # The producer's profiler must show zero activity from this call -
        # if recognize_value_rois() had used the patched crop functions, this
        # would contain "Crop Text Regions" entries.
        self.assertEqual(producer_profiler.calls, [])

    def test_recognize_value_rois_uses_unpatched_crop_even_when_module_patched(self):
        producer_profiler = _FakeProfiler()
        fake_engine = types.SimpleNamespace(text_detector=None)
        instrument_detector_stages(fake_engine, producer_profiler)

        # Overwrite the (already-instrumented) module-level function with one
        # that blows up if called - if recognize_value_rois() reached for the
        # live/patched tools.infer.predict_system.get_rotate_crop_image
        # (instead of the stashed _unpatched_* original), this call would
        # raise instead of returning cleanly.
        def _boom(*_args, **_kwargs):
            raise AssertionError("patched crop function must not be called by recognize_value_rois")

        predict_system.get_rotate_crop_image = _boom

        backend = _make_backend(rec_results=[("78", 0.9)])
        raw_image = np.zeros((100, 200, 3), dtype=np.uint8)
        quads = {"HR": [[10, 10], [40, 10], [40, 30], [10, 30]]}

        result = backend.recognize_value_rois(raw_image, quads)

        self.assertEqual(result, {"HR": ("78", 0.9)})


if __name__ == "__main__":
    unittest.main()
