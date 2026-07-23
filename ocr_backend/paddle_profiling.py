# -*- coding: utf-8 -*-
"""
ocr_backend/paddle_profiling.py
================================
Instruments a live `paddleocr.PaddleOCR` engine so a FrameProfiler can time
its Detection/Recognition sub-stages individually, without touching
PaddleOCR's own algorithm, call order, or output in any way.

Two entry points provide split instrumentation:
  - `instrument_detector_stages()` - attaches profiler hooks to the detection
    side (TextDetector + crop functions), for use by detect_and_crop().
  - `instrument_recognizer_stages()` - attaches profiler hooks to the
    recognition side (TextRecognizer), for use by recognize_and_merge().

From the outside, PaddleOCR.ocr() is a single opaque call. Internally
(paddleocr's tools/infer/predict_det.py, predict_rec.py, predict_system.py)
it already calls out to distinct objects/functions for each stage:

    TextDetector.predict()     -> transform(...) for preprocessing, then
                                  self.predictor.run(...) for the model
                                  forward pass, then self.postprocess_op(...)
                                  + self.filter_tag_det_res(...) for DB
                                  decode / box filtering.
    TextSystem.__call__()      -> get_rotate_crop_image()/get_minarea_rect_crop()
                                  per detected box, to build the recognizer's
                                  crop list.
    TextRecognizer.__call__()  -> self.resize_norm_img*(...) per crop for
                                  preprocessing, self.predictor.run(...) for
                                  the model forward pass, and
                                  self.postprocess_op(...) for CTC/attention
                                  decoding.

Each of those calls is wrapped in place with a timing shim that forwards
args/kwargs/return value/exceptions completely unchanged - only wall-clock
time is added around them. Nothing here re-implements or alters what
PaddleOCR computes.

Note on Recognition: PaddleOCR batches every detected crop into a SINGLE
model call (predictor.run()) and a single decode call (postprocess_op()) per
batch of up to rec_batch_num crops - there is no real per-ROI inference/decode
event to measure, so "Recognition Inference"/"Recognition Decode" are batch
totals covering every ROI in that batch. resize_norm_img*, however, genuinely
runs once per ROI inside that same batching loop, so "Recognition Preprocess"
is measured per-ROI via measure_roi() and gives a true per-region breakdown.

PaddleOCR's constructor signature and internal structure have changed across
versions (see paddle_backend.py's fallback-chain constructor), so every hook
below is best-effort: if an expected attribute isn't found, that one stage is
silently left un-timed instead of raising.
"""

from typing import Optional

from profiler import FrameProfiler


def instrument_detector_stages(engine, profiler: Optional[FrameProfiler]) -> None:
    """Attaches `profiler` to a PaddleOCR engine's detection-side internals
    (text_detector + the module-level crop functions) - the half of the
    pipeline detect_and_crop() runs. Safe to call with profiler=None
    (no-op), and safe against a PaddleOCR version whose internals don't
    match what's expected here (each stage is instrumented independently;
    a missing attribute just skips that stage).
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

        def _make_timed(fn):
            def _timed(*args, **kwargs):
                with profiler.measure("Crop Text Regions"):
                    return fn(*args, **kwargs)
            return _timed

        setattr(predict_system, name, _make_timed(original_fn))
