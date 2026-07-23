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

# DB postprocessing's default (1.5) expands each detected text polygon just
# enough to undo DB's own training-time shrink - but on thin/small glyphs
# (e.g. this footage's "HR" label) the per-frame detection probability map is
# unstable near its threshold even though the on-screen pixels are identical
# frame to frame (confirmed on real footage: same static "HR" text, same HSV
# mask, yet the detector box start-x drifts by several pixels frame to frame,
# occasionally landing past "H"'s left stroke - recognized as "1R"/"IR"/"HF"
# instead of "HR"). A bigger unclip_ratio pads every box with more margin
# before recognition, which absorbs that jitter. Measured on this footage
# (150-frame sample): default 1.5 -> ~57% of HR reads correct, 3.0 -> ~92%,
# 3.5 -> ~96% with no new false box merges (avg boxes/frame unchanged);
# ratios past ~4.0 start bleeding in stray neighboring pixels (extra leading
# characters like "JHR"/"HR."). 3.0 is the safer margin below that cliff.
DEFAULT_DET_DB_UNCLIP_RATIO = 3.0

# DB postprocessing's default box_thresh (0.6, the minimum average detection
# probability a candidate polygon must clear to become a box at all) drops
# Tperi's own big-font value box on a large fraction of frames despite the
# text being clearly, fully rendered on screen (confirmed on real footage:
# frames 343/344/346 - identical-looking "101.0" glyphs to frames right next
# to them where the box IS produced - this is the same per-frame DB
# probability-map instability behind the unclip_ratio note above, just
# crossing the box_thresh cutoff entirely instead of only shrinking).
#
# Tried lowering it (0.5 and 0.55) - both DID recover Tperi's box at the
# specific frames above, and raised HR (~73%->~80-82%) and etCO2
# (~52%->~55%) benchmark accuracy - but Tperi's OWN overall accuracy net
# WORSENED at both (70.9% at 0.6 -> 65.4% at 0.5 / 66.4% at 0.55), i.e. it
# fixes the exact frames it was tested against while breaking a larger
# number of others elsewhere (see benchmark/ - a full-video run is the only
# way this trade-off shows up; a handful of sample frames looked like a
# clean win). Left at PaddleOCR's own default until a fix is found that
# doesn't regress Tperi - see the investigation this constant is currently
# blocked on before changing it again.
DEFAULT_DET_DB_BOX_THRESH = 0.6


class _PendingRecognition(NamedTuple):
    """detect_and_crop()'un uretip recognize_and_merge()'e verdigi paket -
    ana projedeki eski (bolunmemis) infer()'in Detection+ROI Merge+Crop
    kismiyla Recognition+Merge kismi arasindaki tam sinir. rk3576_deploy/
    infer_hsv_onnx_video.py'deki PendingRecognition'in PC karsiligi, ama
    daha dar: `output` (frame.copy()) burada YOK, cunku annotate/frame.copy()
    hala pipeline.py'nin sorumlulugunda (backend degil) - bkz. pipeline.py's
    detect()/recognize()."""
    dt_boxes: object                  # np.ndarray of detector boxes, or None/empty if nothing detected
    pairs: list                       # (label_idx, value_idx) ciftleri (bkz. roi_merge.py)
    needed_indices: list              # recognition'a girecek kutu index'leri
    img_crop_list: list               # needed_indices ile AYNI sirada kirpma goruntuleri
    channel_by_index: dict            # box_idx -> renk kanali ("green"/"yellow"/"white"/"red"/"unknown")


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
        # Additional output alongside infer()'s List[OCRResult] (which keeps
        # feeding pipeline.py/annotate.py's video overlay unchanged): the
        # clean {label_text: value_text} dict for whichever consumer wants
        # just the final vitals reading (e.g. main.py logging it), with none
        # of the bbox/area/color/confidence detail infer()'s return carries.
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

        return _PendingRecognition(dt_boxes, pairs, needed_indices, img_crop_list, channel_by_index)

    def recognize_and_merge(self, pending: _PendingRecognition) -> List[OCRResult]:
        measure = self._recognize_profiler.measure if self._recognize_profiler is not None else (lambda _name: nullcontext())
        dt_boxes, pairs, needed_indices, img_crop_list, channel_by_index = pending

        if not img_crop_list:
            self.last_vitals = {}
            return []

        # Same recognizer, same batching, same CTC decode as before (Recognition
        # Preprocess/Inference/Decode hooks still fire) - it just now runs on
        # prepare_ocr_rois()'s (far fewer) crops instead of every raw detector box.
        rec_res, _ = self._engine.text_recognizer(img_crop_list)

        if self._recognize_profiler is not None:
            # Exact sum of the three Recognition sub-stages already measured
            # above (via the engine hooks attached in attach_profilers()) -
            # not an estimate, just addition of real, already-recorded values.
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

        # A pair only makes it into the final vitals reading if BOTH its label
        # and its value cleared the same confidence bar the visual OCRResult
        # list above already applies - a low-confidence label or value isn't a
        # reliable reading either way.
        confident_pairs = [(l, v) for l, v in pairs if l in confident_indices and v in confident_indices]
        self.last_vitals = build_label_value_output(confident_pairs, texts_by_box_idx)

        # NBP never forms a geometric label:value pair (see extract_nbp_reading's
        # docstring) - built separately here from the same confidence-filtered
        # texts every other reading already comes from.
        nbp_reading = extract_nbp_reading(texts_by_box_idx[i] for i in confident_indices)
        if nbp_reading is not None:
            self.last_vitals["NBP"] = nbp_reading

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

    def attach_profilers(self, detect_profiler=None, recognize_profiler=None) -> None:
        from .paddle_profiling import instrument_detector_stages, instrument_recognizer_stages

        self._detect_profiler = detect_profiler
        self._recognize_profiler = recognize_profiler
        instrument_detector_stages(self._engine, detect_profiler)
        instrument_recognizer_stages(self._engine, recognize_profiler)
