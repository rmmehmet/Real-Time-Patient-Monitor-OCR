# -*- coding: utf-8 -*-
"""
ocr_backend/paddle_backend.py
==============================
Wraps `paddleocr.PaddleOCR` for the PC/dev backend: angle classification off,
batched recognition, and detection/recognition split at exactly the point
roi_merge.prepare_ocr_rois needs to sit between them - so only matched
label+value boxes (~10 of a typical ~60-box frame) get recognized. This is
why detect_and_crop() calls `self._engine.text_detector`/`text_recognizer`
directly instead of PaddleOCR's single `ocr()` call, which offers no hook to
intercept boxes between the two stages.
"""

from contextlib import nullcontext
from typing import Dict, List, NamedTuple, Optional
import numpy as np
from .base import OCRBackend, OCRResult
from roi_merge import (
    DEFAULT_MAX_MATCH_DISTANCE,
    DEFAULT_VALUE_AREA_RATIO,
    build_label_value_output,
    clean_nbp_text,
    extract_nbp_reading,
    prepare_ocr_rois,
)

# DB's default unclip_ratio (1.5) undoes its own training-time shrink, but
# thin glyphs (this footage's "HR" label) get an unstable per-frame
# detection box even on static text - the extra padding absorbs that jitter.
# Measured on this footage: 1.5 -> ~57% correct HR reads, 3.0 -> ~92%,
# 3.5 -> ~96% (no new false merges); past ~4.0 starts bleeding in stray
# neighbor pixels ("JHR"/"HR."). 3.0 is the safe margin below that cliff.
DEFAULT_DET_DB_UNCLIP_RATIO = 3.0

# DB's default box_thresh (0.6) occasionally drops Tperi's big-font value
# box despite clearly rendered text (same per-frame instability as above,
# crossing the box_thresh cutoff instead of just shrinking). Lowering it
# (0.5/0.55) recovers those frames and helps HR/etCO2, but Tperi's OWN
# overall accuracy gets WORSE (70.9% -> 65.4%/66.4%) on a full-video run -
# fixes the tested frames while breaking more elsewhere. Left at
# PaddleOCR's default until a fix is found that doesn't regress Tperi.
DEFAULT_DET_DB_BOX_THRESH = 0.6


class _PendingRecognition(NamedTuple):
    """The package detect_and_crop() hands to recognize_and_merge() - the
    boundary between Detection+ROI Merge+Crop and Recognition+Merge. No
    frame copy here - drawing stays pipeline.py's responsibility, not the
    backend's."""
    dt_boxes: object                  # detector boxes (np.ndarray), or None/empty if nothing detected
    pairs: list                       # (label_idx, value_idx) pairs - see roi_merge/
    needed_indices: list              # box indices going into recognition
    img_crop_list: list               # crops, same order as needed_indices
    channel_by_index: dict            # box_idx -> color channel


class PaddleOCRBackend(OCRBackend):
    def __init__(
        self,
        lang: str = "en",
        use_angle_cls: bool = False,
        rec_batch_num: int = 16,
        det_db_unclip_ratio: float = DEFAULT_DET_DB_UNCLIP_RATIO,
        det_db_box_thresh: float = DEFAULT_DET_DB_BOX_THRESH,
        roi_value_area_ratio: float = DEFAULT_VALUE_AREA_RATIO,
        roi_max_match_distance: Optional[float] = DEFAULT_MAX_MATCH_DISTANCE,
    ):
        from paddleocr import PaddleOCR  # lazy import: RK3576 board does not have PaddleOCR installed, only PC/development environment does

        self._engine = self._create_engine(
            PaddleOCR, lang, use_angle_cls, rec_batch_num, det_db_unclip_ratio, det_db_box_thresh
        )
        self._detect_profiler = None
        self._recognize_profiler = None
        self._roi_value_area_ratio = roi_value_area_ratio
        self._roi_max_match_distance = roi_max_match_distance
        # Clean {label: value} reading alongside infer()'s List[OCRResult] -
        # for a consumer (e.g. app.py logging it) that wants just the vitals.
        self.last_vitals: Dict[str, str] = {}

    @staticmethod
    def _create_engine(
        PaddleOCR, lang: str, use_angle_cls: bool, rec_batch_num: int,
        det_db_unclip_ratio: float, det_db_box_thresh: float,
    ):
        try:
            return PaddleOCR(
                use_angle_cls=use_angle_cls, lang=lang, show_log=False,
                rec_batch_num=rec_batch_num, det_db_unclip_ratio=det_db_unclip_ratio,
                det_db_box_thresh=det_db_box_thresh,
            )
        except TypeError:
            pass
        try:
            return PaddleOCR(
                use_angle_cls=use_angle_cls, lang=lang, show_log=False,
                rec_batch_num=rec_batch_num, det_db_unclip_ratio=det_db_unclip_ratio,
            )
        except TypeError:
            pass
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

    def detect_and_crop(
        self,
        image: np.ndarray,
        raw_image: Optional[np.ndarray] = None,
        masks: Optional[Dict[str, np.ndarray]] = None,
    ) -> _PendingRecognition:
        measure = self._detect_profiler.measure if self._detect_profiler is not None else (lambda _name: nullcontext())
        # Recognition crops from the unmasked frame when given: `image`'s hard
        # HSV threshold clips anti-aliased edges off thin glyphs (harmless for
        # detection, misreads at recognition, e.g. a clipped "2" as "7").
        crop_source = raw_image if raw_image is not None else image

        # Detection only (no cls/rec yet) - calling text_detector directly
        # (instead of PaddleOCR's single ocr() call) is what gives ROI Merge
        # a place to sit between detection and recognition.
        dt_boxes, _ = self._engine.text_detector(image)
        if dt_boxes is None or len(dt_boxes) == 0:
            return _PendingRecognition(dt_boxes, [], [], [], {})

        with measure("ROI Merge"):
            pairs, passthrough, channel_by_index = prepare_ocr_rois(
                dt_boxes,
                image,
                value_area_ratio=self._roi_value_area_ratio,
                max_match_distance=self._roi_max_match_distance,
                masks=masks,
            )

        if not pairs and not passthrough:
            return _PendingRecognition(dt_boxes, [], [], [], {})

        # Matched pairs + passthrough (unsplit or unpaired boxes, still
        # recognized standalone) - everything else the detector found is
        # dropped here, before recognition ever runs on it.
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

        return _PendingRecognition(dt_boxes, pairs, needed_indices, img_crop_list, channel_by_index)

    def recognize_and_merge(self, pending: _PendingRecognition) -> List[OCRResult]:
        measure = self._recognize_profiler.measure if self._recognize_profiler is not None else (lambda _name: nullcontext())
        dt_boxes, pairs, needed_indices, img_crop_list, channel_by_index = pending

        if not img_crop_list:
            self.last_vitals = {}
            return []

        # Same recognizer/batching/CTC decode as before, just on far fewer
        # crops (prepare_ocr_rois()'s matched pairs instead of every box).
        rec_res, _ = self._engine.text_recognizer(img_crop_list)

        if self._recognize_profiler is not None:
            # Exact sum of the 3 sub-stages already measured above - not an estimate.
            recognition_total = (
                self._recognize_profiler.peek("Recognition Preprocess")
                + self._recognize_profiler.peek("Recognition Inference")
                + self._recognize_profiler.peek("Recognition Decode")
            )
            self._recognize_profiler.record_value("Recognition Total", recognition_total)

        drop_score = getattr(self._engine, "drop_score", 0.0)
        texts_by_box_idx: Dict[int, str] = {}
        confident_indices = set()
        parsed: List[OCRResult] = []
        with measure("OCR Result Merge"):
            for box_idx, rec_result in zip(needed_indices, rec_res):
                text, confidence = rec_result[0], rec_result[1]
                text = clean_nbp_text(text)
                texts_by_box_idx[box_idx] = text
                if confidence >= drop_score:
                    confident_indices.add(box_idx)
                    channel = channel_by_index.get(box_idx, "unknown")
                    parsed.append((dt_boxes[box_idx].tolist(), text, confidence, channel))

        # A pair only counts if BOTH its label and value cleared drop_score.
        confident_pairs = [(l, v) for l, v in pairs if l in confident_indices and v in confident_indices]
        self.last_vitals = build_label_value_output(confident_pairs, texts_by_box_idx)

        # NBP never forms a geometric pair (see extract_nbp_reading) - built
        # separately from the same confidence-filtered texts.
        nbp_reading = extract_nbp_reading(texts_by_box_idx[i] for i in confident_indices)
        if nbp_reading is not None:
            self.last_vitals["NBP"] = nbp_reading

        return parsed

    def _crop_functions(self):
        """Returns PaddleOCR's (get_rotate_crop_image, get_minarea_rect_crop),
        imported from tools.infer.predict_system so paddle_profiling.py's
        "Crop Text Regions" timing hooks (patched onto that module) are
        picked up automatically.
        """
        import tools.infer.predict_system as predict_system

        return predict_system.get_rotate_crop_image, predict_system.get_minarea_rect_crop

    def warmup(self) -> None:
        dummy = np.zeros((64, 256, 3), dtype=np.uint8)
        try:
            self.infer(dummy)
        except Exception:
            pass

    def attach_profilers(self, detect_profiler=None, recognize_profiler=None) -> None:
        from .paddle_profiling import instrument_detector_stages, instrument_recognizer_stages

        self._detect_profiler = detect_profiler
        self._recognize_profiler = recognize_profiler
        instrument_detector_stages(self._engine, detect_profiler)
        instrument_recognizer_stages(self._engine, recognize_profiler)
