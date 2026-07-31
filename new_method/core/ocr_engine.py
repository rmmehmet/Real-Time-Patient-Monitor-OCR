# -*- coding: utf-8 -*-
"""
ocr_engine.py
=============
Thin PaddleOCR wrapper. Faz A used a single `run()` call combining detect+
recognize on every box every frame (the role classifier needs text for
every detected box before it knows which boxes matter, unlike pc_pipeline/'s
pre-recognition ROI pruning). Faz B adds the split this enables:

    detect(frame)              -> just the detector's boxes (quads)
    recognize(frame, dt_boxes) -> just the recognizer, on already-known boxes
    recognize_rois(frame, quads) -> recognizer only, on CALLER-SUPPLIED
                                     rectangles, no detection at all

`run()` still exists (detect+recognize combined) for anything that doesn't
care about the split. The split exists for two Faz B users:
  - core/screen_tracker.py's steady-state tracking path calls
    recognize_rois() directly on a locked reference's known boxes - no
    detector call at all, which is the actual source of the tracking
    speedup (see the plan's Aşama 3).
  - core/pipeline.py's producer/consumer threading overlaps one frame's
    detect() (producer thread) with the previous frame's recognize()+
    classify_frame (consumer thread) - see pipeline.py's own docstring.
"""
from typing import Dict, List, Tuple

import numpy as np

from roles import BBox, RawOCRBox

DEFAULT_DET_DB_UNCLIP_RATIO = 3.0


class OCREngine:
    def __init__(self, lang: str = "en", det_db_unclip_ratio: float = DEFAULT_DET_DB_UNCLIP_RATIO):
        from paddleocr import PaddleOCR  # lazy: keeps `import role_classifier` paddle-free for pure unit tests

        self._engine = self._create_engine(PaddleOCR, lang, det_db_unclip_ratio)

    @staticmethod
    def _create_engine(PaddleOCR, lang: str, det_db_unclip_ratio: float):
        try:
            return PaddleOCR(use_angle_cls=False, lang=lang, show_log=False, det_db_unclip_ratio=det_db_unclip_ratio)
        except TypeError:
            pass
        try:
            return PaddleOCR(use_angle_cls=False, lang=lang, det_db_unclip_ratio=det_db_unclip_ratio)
        except TypeError:
            pass
        return PaddleOCR(use_angle_cls=False, lang=lang)

    def detect(self, frame: np.ndarray):
        """Returns the detector's raw dt_boxes (an array of quads, PaddleOCR's
        own shape) or None/empty if nothing detected. Callers that just want
        `(text, confidence, bbox)` per box should use `run()` instead - this
        is the low-level half of the detect/recognize split."""
        dt_boxes, _ = self._engine.text_detector(frame)
        return dt_boxes

    def recognize(self, frame: np.ndarray, dt_boxes) -> List[RawOCRBox]:
        """Crops + recognizes exactly the boxes `detect()` already found -
        the other half of the split. Returns the same shape `run()` does."""
        if dt_boxes is None or len(dt_boxes) == 0:
            return []
        get_rotate_crop_image, _get_minarea_rect_crop = self._crop_functions()
        crops = [get_rotate_crop_image(frame, quad) for quad in dt_boxes]
        rec_res, _ = self._engine.text_recognizer(crops)
        boxes = []
        for quad, (text, confidence) in zip(dt_boxes, rec_res):
            xs = [p[0] for p in quad]
            ys = [p[1] for p in quad]
            boxes.append(RawOCRBox(text=text, confidence=float(confidence), bbox=(min(xs), min(ys), max(xs), max(ys))))
        return boxes

    def run(self, frame: np.ndarray) -> List[RawOCRBox]:
        """Detect+recognize in one call - unchanged Faz A behavior, now
        implemented as detect() -> recognize() so there is exactly one
        crop/quad-to-bbox implementation instead of two copies."""
        dt_boxes = self.detect(frame)
        return self.recognize(frame, dt_boxes)

    def recognize_rois(self, frame: np.ndarray, quads: Dict[str, BBox]) -> Dict[str, Tuple[str, float]]:
        """Recognizer-only, on caller-supplied axis-aligned rectangles - NO
        detector call. This is screen_tracker's steady-state fast path:
        once a vital's value/label position is known (locked in a
        ScreenReference), re-reading it every frame costs one small crop +
        recognize instead of a full-frame detect+recognize(every box).
        `quads` keys are caller-chosen names (e.g. "HR", "NBP#ratio") purely
        to route results back - this function has no notion of vitals.
        Returns {key: (text, confidence)}, omitting nothing (unlike `run()`,
        there is no drop_score filtering here - the caller decides what a
        low-confidence read means for its own status logic).
        """
        if not quads:
            return {}
        keys = list(quads.keys())
        get_rotate_crop_image, _get_minarea_rect_crop = self._crop_functions()
        crops = []
        for key in keys:
            x1, y1, x2, y2 = quads[key]
            quad = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=np.float32)
            crops.append(get_rotate_crop_image(frame, quad))
        rec_res, _ = self._engine.text_recognizer(crops)
        return {key: (text, float(confidence)) for key, (text, confidence) in zip(keys, rec_res)}

    def _crop_functions(self):
        """PaddleOCR's own get_rotate_crop_image/get_minarea_rect_crop -
        imported lazily (paddle-dependent) and only here, so tests that
        never touch the engine stay paddle-free."""
        import tools.infer.predict_system as predict_system

        return predict_system.get_rotate_crop_image, predict_system.get_minarea_rect_crop

    def close(self) -> None:
        pass
