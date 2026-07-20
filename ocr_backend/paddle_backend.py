# -*- coding: utf-8 -*-
"""
ocr_backend/paddle_backend.py
==============================
PaddleOCR backend implementation. This backend uses the PaddleOCR library to
perform text detection and recognition.(PC / for development environment).

FPS optimizations (originally written for RK3576) are applied here as well:
    - use_angle_cls=False  -> angle classification disabled (STEP 1)
    - rec_batch_num        -> bbox recognition batch size (STEP 3)
    - Single ocr() call    -> color channels combined into a single det+rec
                              call (STEP 2, this is now done in pipeline.py)
    - ROI Merge            -> detector boxes are paired up as label+value
                              (e.g. "HR" with its "78") before recognition, and
                              only matched pairs are cropped and recognized -
                              cutting a typical ~60-box frame down to the ~10
                              boxes actually worth reading (STEP 4, see
                              roi_merge.py). This is why infer() calls
                              self._engine.text_detector/text_recognizer
                              directly instead of the single ocr() call PaddleOCR
                              itself offers - there is no hook to intercept
                              boxes between detection and recognition otherwise.

PaddleOCR versions may have different initialization parameters (use_angle_cls vs
use_textline_orientation) and ocr() output formats; therefore, the constructor is tested with multiple parameter sets.
text_detector/text_recognizer/drop_score, unlike ocr()'s kwargs, are core
attributes TextSystem.__init__ always sets (see predict_system.py) so they are
not expected to need the same kind of fallback chain.
"""

from contextlib import nullcontext
from typing import Dict, List, Optional
import numpy as np
from .base import OCRBackend, OCRResult
from roi_merge import (
    DEFAULT_MAX_MATCH_DISTANCE,
    DEFAULT_VALUE_AREA_RATIO,
    build_label_value_output,
    prepare_ocr_rois,
)

class PaddleOCRBackend(OCRBackend):
    def __init__(
        self,
        lang: str = "en",
        use_angle_cls: bool = False,
        rec_batch_num: int = 16,
        roi_value_area_ratio: float = DEFAULT_VALUE_AREA_RATIO,
        roi_max_match_distance: Optional[float] = DEFAULT_MAX_MATCH_DISTANCE,
    ):
        from paddleocr import PaddleOCR  # lazy import: RK3576 board does not have PaddleOCR installed, only PC/development environment does

        self._engine = self._create_engine(PaddleOCR, lang, use_angle_cls, rec_batch_num)
        self._profiler = None
        self._roi_value_area_ratio = roi_value_area_ratio
        self._roi_max_match_distance = roi_max_match_distance
        # Additional output alongside infer()'s List[OCRResult] (which keeps
        # feeding pipeline.py/annotate.py's video overlay unchanged): the
        # clean {label_text: value_text} dict for whichever consumer wants
        # just the final vitals reading (e.g. main.py logging it), with none
        # of the bbox/area/color/confidence detail infer()'s return carries.
        self.last_vitals: Dict[str, str] = {}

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

    def infer(self, image: np.ndarray, raw_image: Optional[np.ndarray] = None) -> List[OCRResult]:
        measure = self._profiler.measure if self._profiler is not None else (lambda _name: nullcontext())
        # Recognition crops from the original, unmasked frame when given (see
        # OCRBackend.infer's docstring): `image` is the color-masked,
        # black-background frame detection runs on, and its hard HSV
        # threshold clips the anti-aliased edges off thin glyphs (e.g. a
        # subscript "2" next to full-height letters), which is harmless for
        # detection (still lands the box) but reads wrong at recognition
        # (the clipped "2" looks like "7"/"?"). Detection itself still runs
        # on `image`, since isolating text from background/graph clutter is
        # exactly what it needs.
        crop_source = raw_image if raw_image is not None else image

        # Detection only (no cls/rec yet) - this is the same self.text_detector
        # PaddleOCR's own ocr()/TextSystem.__call__ would invoke internally;
        # calling it directly here is what gives ROI Merge a place to sit
        # between detection and recognition. Already-attached profiler hooks
        # (Detection Preprocess/Inference/Postprocess - see paddle_profiling.py)
        # still fire exactly as before, since this is the same TextDetector
        # instance with the same instrumented sub-attributes.
        dt_boxes, _ = self._engine.text_detector(image)
        if dt_boxes is None or len(dt_boxes) == 0:
            self.last_vitals = {}
            return []

        with measure("ROI Merge"):
            pairs, passthrough = prepare_ocr_rois(
                dt_boxes,
                image,
                value_area_ratio=self._roi_value_area_ratio,
                max_match_distance=self._roi_max_match_distance,
            )

        if not pairs and not passthrough:
            self.last_vitals = {}
            return []

        # Boxes in a matched (label, value) pair, PLUS any color group's boxes
        # where prepare_ocr_rois() found no value/label split at all (e.g. the
        # detector already fused a label+value into one box itself, like NIBP's
        # "Sys.122/80") - those are still recognized standalone rather than
        # silently dropped, they just won't appear in the {label: value} dict
        # below since they're not part of a pair. Everything else the detector
        # found (unmatched labels/values in a group that DID split) is dropped
        # here, before recognition ever runs on it.
        needed_indices = sorted({idx for pair in pairs for idx in pair} | set(passthrough))

        det_box_type = getattr(getattr(self._engine, "args", None), "det_box_type", "quad")
        get_rotate_crop_image, get_minarea_rect_crop = self._crop_functions()

        img_crop_list = []
        for box_idx in needed_indices:
            quad = dt_boxes[box_idx]
            crop = (
                get_minarea_rect_crop(crop_source, quad)
                if det_box_type == "poly"
                else get_rotate_crop_image(crop_source, quad)
            )
            img_crop_list.append(crop)

        # Same recognizer, same batching, same CTC decode as before (Recognition
        # Preprocess/Inference/Decode hooks still fire) - it just now runs on
        # prepare_ocr_rois()'s (far fewer) crops instead of every raw detector box.
        rec_res, _ = self._engine.text_recognizer(img_crop_list)

        if self._profiler is not None:
            # Exact sum of the three Recognition sub-stages already measured
            # above (via the engine hooks attached in attach_profiler()) -
            # not an estimate, just addition of real, already-recorded values.
            recognition_total = (
                self._profiler.peek("Recognition Preprocess")
                + self._profiler.peek("Recognition Inference")
                + self._profiler.peek("Recognition Decode")
            )
            self._profiler.record_value("Recognition Total", recognition_total)

        drop_score = getattr(self._engine, "drop_score", 0.0)
        texts_by_box_idx: Dict[int, str] = {}
        confident_indices = set()
        parsed: List[OCRResult] = []
        with measure("OCR Result Merge"):
            for box_idx, rec_result in zip(needed_indices, rec_res):
                text, confidence = rec_result[0], rec_result[1]
                texts_by_box_idx[box_idx] = text
                if confidence >= drop_score:
                    confident_indices.add(box_idx)
                    parsed.append((dt_boxes[box_idx].tolist(), text, confidence))

        # A pair only makes it into the final vitals reading if BOTH its label
        # and its value cleared the same confidence bar the visual OCRResult
        # list above already applies - a low-confidence label or value isn't a
        # reliable reading either way.
        confident_pairs = [(l, v) for l, v in pairs if l in confident_indices and v in confident_indices]
        self.last_vitals = build_label_value_output(confident_pairs, texts_by_box_idx)

        return parsed

    def _crop_functions(self):
        """Returns PaddleOCR's own (get_rotate_crop_image, get_minarea_rect_crop)
        helpers, imported from tools.infer.predict_system specifically (not
        tools.infer.utility, where they're originally defined) so that if a
        FrameProfiler is attached, the "Crop Text Regions" timing hooks
        paddle_profiling.py already patches onto that module are picked up
        automatically - same functions PaddleOCR's own TextSystem.__call__
        would have used for these same boxes.
        """
        import tools.infer.predict_system as predict_system

        return predict_system.get_rotate_crop_image, predict_system.get_minarea_rect_crop

    def warmup(self) -> None:
        dummy = np.zeros((64, 256, 3), dtype=np.uint8)
        try:
            self.infer(dummy)
        except Exception:
            pass

    def attach_profiler(self, profiler) -> None:
        from .paddle_profiling import instrument_paddle_engine

        self._profiler = profiler
        instrument_paddle_engine(self._engine, profiler)
