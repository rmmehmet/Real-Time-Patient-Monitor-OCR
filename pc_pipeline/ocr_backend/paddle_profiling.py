# -*- coding: utf-8 -*-
"""
ocr_backend/paddle_profiling.py
================================
Instruments a live `paddleocr.PaddleOCR` engine so a FrameProfiler can time
its Detection/Recognition sub-stages individually, by wrapping PaddleOCR's
own internal calls (TextDetector/TextRecognizer/crop functions) with timing
shims that forward args/return values unchanged. `instrument_detector_stages`
covers detect_and_crop()'s half, `instrument_recognizer_stages` covers
recognize_and_merge()'s. Every hook is best-effort: a missing attribute (a
different PaddleOCR version) just leaves that one stage un-timed.

Note: PaddleOCR batches every crop into a single model + decode call, so
"Recognition Inference"/"Decode" are batch totals; only resize_norm_img*
genuinely runs once per crop, so "Recognition Preprocess" is measured
per-ROI via measure_roi() for a true per-region breakdown.
"""

from typing import Optional

from profiler import FrameProfiler


def instrument_detector_stages(engine, profiler: Optional[FrameProfiler]) -> None:
    """Attaches `profiler` to a PaddleOCR engine's detection-side internals
    (text_detector + crop functions) - the half detect_and_crop() runs. Safe
    to call with profiler=None (no-op); each stage is instrumented
    independently, so a missing attribute just skips that one.
    """
    if profiler is None:
        return

    detector = getattr(engine, "text_detector", None)
    if detector is not None:
        _instrument_detector(detector, profiler)

    _instrument_crop_functions(profiler)


def instrument_recognizer_stages(engine, profiler: Optional[FrameProfiler]) -> None:
    """Attaches `profiler` to a PaddleOCR engine's recognition-side
    internals (text_recognizer) - the half of the pipeline
    recognize_and_merge() runs. Safe to call with profiler=None (no-op).
    """
    if profiler is None:
        return

    recognizer = getattr(engine, "text_recognizer", None)
    if recognizer is not None:
        _instrument_recognizer(recognizer, profiler)


class _TimedCallable:
    """Wraps a callable object (invoked as `obj(...)`) so every call is timed
    under `stage`. Used to replace an attribute like `.postprocess_op` wholesale
    - the caller's `self.postprocess_op(...)` then dispatches to this wrapper's
    own __call__ instead, forwarding straight through to the original."""

    def __init__(self, inner, profiler: FrameProfiler, stage: str):
        self._inner = inner
        self._profiler = profiler
        self._stage = stage

    def __call__(self, *args, **kwargs):
        with self._profiler.measure(self._stage):
            return self._inner(*args, **kwargs)

    def __getattr__(self, name):
        return getattr(self._inner, name)


class _TimedPredictor:
    """Substitutes for `.predictor` so `.run(...)` is timed. Some inference
    engines (paddle-inference's native Predictor) don't allow arbitrary
    attribute assignment on themselves, so this wraps the object from the
    outside via a proxy rather than patching it in place."""

    def __init__(self, inner, profiler: FrameProfiler, stage: str):
        self._inner = inner
        self._profiler = profiler
        self._stage = stage

    def run(self, *args, **kwargs):
        with self._profiler.measure(self._stage):
            return self._inner.run(*args, **kwargs)

    def __getattr__(self, name):
        return getattr(self._inner, name)


def _wrap_bound_method(bound_method, profiler: FrameProfiler, stage: str):
    """Wraps an already-bound method (e.g. `detector.filter_tag_det_res`) so
    calling it is timed under `stage`."""

    def _timed(*args, **kwargs):
        with profiler.measure(stage):
            return bound_method(*args, **kwargs)

    return _timed


def _wrap_bound_method_per_roi(bound_method, profiler: FrameProfiler, stage: str):
    """Like _wrap_bound_method, but for a method that is genuinely called once
    per detected text region within a frame (e.g. `resize_norm_img`, invoked
    once per crop inside TextRecognizer.__call__'s batching loop) - each call
    is kept as its own timed item via measure_roi(), instead of only being
    summed into one aggregate number."""

    def _timed(*args, **kwargs):
        with profiler.measure_roi(stage):
            return bound_method(*args, **kwargs)

    return _timed


_REC_PREPROCESS_METHOD_NAMES = (
    "resize_norm_img",
    "resize_norm_img_vl",
    "resize_norm_img_srn",
    "resize_norm_img_sar",
    "resize_norm_img_spin",
    "resize_norm_img_svtr",
    "resize_norm_img_cppd_padding",
    "resize_norm_img_abinet",
    "norm_img_can",
)


def _instrument_detector(detector, profiler: FrameProfiler) -> None:
    try:
        import tools.infer.predict_det as predict_det

        original_transform = predict_det.transform

        def _timed_transform(data, ops):
            with profiler.measure("Detection Preprocess"):
                return original_transform(data, ops)

        predict_det.transform = _timed_transform
    except Exception:
        pass

    if hasattr(detector, "predictor"):
        detector.predictor = _TimedPredictor(detector.predictor, profiler, "Detection Inference")

    if hasattr(detector, "postprocess_op"):
        detector.postprocess_op = _TimedCallable(detector.postprocess_op, profiler, "Detection Postprocess")

    for name in ("filter_tag_det_res", "filter_tag_det_res_only_clip"):
        if hasattr(detector, name):
            setattr(detector, name, _wrap_bound_method(getattr(detector, name), profiler, "Detection Postprocess"))


def _instrument_recognizer(recognizer, profiler: FrameProfiler) -> None:
    if hasattr(recognizer, "predictor"):
        recognizer.predictor = _TimedPredictor(recognizer.predictor, profiler, "Recognition Inference")

    if hasattr(recognizer, "postprocess_op"):
        recognizer.postprocess_op = _TimedCallable(recognizer.postprocess_op, profiler, "Recognition Decode")

    for name in _REC_PREPROCESS_METHOD_NAMES:
        if hasattr(recognizer, name):
            setattr(recognizer, name, _wrap_bound_method_per_roi(getattr(recognizer, name), profiler, "Recognition Preprocess"))


def _instrument_crop_functions(profiler: FrameProfiler) -> None:
    try:
        import tools.infer.predict_system as predict_system
    except Exception:
        return

    for name in ("get_rotate_crop_image", "get_minarea_rect_crop"):
        original_fn = getattr(predict_system, name, None)
        if original_fn is None:
            continue

        # Stash the pre-patch original under a fixed name before overwriting
        # the module attribute, so any caller that must NOT be timed by
        # (or race against) this particular `profiler` can still get a
        # working, unpatched crop function - see
        # PaddleOCRBackend._crop_functions_thread_safe(). Guarded so a
        # second attach_profilers() call never stashes an already-patched
        # (closed-over-a-stale-profiler) version as if it were original.
        unpatched_name = f"_unpatched_{name}"
        if getattr(predict_system, unpatched_name, None) is None:
            setattr(predict_system, unpatched_name, original_fn)

        def _make_timed(fn):
            def _timed(*args, **kwargs):
                with profiler.measure("Crop Text Regions"):
                    return fn(*args, **kwargs)
            return _timed

        setattr(predict_system, name, _make_timed(original_fn))
