# -*- coding: utf-8 -*-
"""
ocr_engine.py
=============
RK3576/NPU port of ../../new_method/core/ocr_engine.py - SAME public
interface (`detect`/`recognize`/`run`/`recognize_rois`/`close`), so
pipeline.py/screen_tracker.py (copied here unchanged) need zero changes to
run on this project's RKNN backend instead of PC's PaddleOCR:

    detect(frame)                -> just the detector's boxes (quads)
    recognize(frame, dt_boxes)   -> just the recognizer, on already-known boxes
    recognize_rois(frame, quads) -> recognizer only, on CALLER-SUPPLIED
                                     rectangles, no detection at all
    run(frame)                   -> detect()+recognize() combined

Internals reuse `engines.py` (`build_engine` - onnx/rknn-sim/board) and
`pp_ocr_pre_post.py` (det_preprocess/det_postprocess/rec_preprocess/
ctc_greedy_decode/get_rotate_crop_image) - both COPIED into this same
core/ directory (not imported from ../ - this new_method/ folder is fully
self-contained, deployable on its own without the rest of rk3576_deploy/
sitting alongside it) from rk3576_deploy/'s own already
numerically-validated-against-Paddle-native versions (see
rk3576_deploy/README.md's own verification chain). If rk3576_deploy/'s
engines.py/pp_ocr_pre_post.py are ever updated, re-copy them here too -
there's no shared single source between the two folders by design.

Import of `engines`/`pp_ocr_pre_post` is lazy (inside `OCREngine.__init__`,
like the PC version's lazy `from paddleocr import PaddleOCR`) so that
importing `role_classifier` for pure unit tests never requires
onnxruntime/rknn-toolkit2/rknnlite to be installed.

No HSV color masking here - `detect()`/`recognize()`/`recognize_rois()` run
directly on the raw frame, same as the PC version's PaddleOCR-based
`ocr_engine.py`. `pp_ocr_pre_post.py::det_preprocess` already does the
aspect-ratio-preserving resize + letterbox padding this model needs (see
that function's own docstring) - no separate resize step required here.
"""
import contextlib
import os
from typing import Dict, List, Tuple

import numpy as np

from roles import BBox, RawOCRBox

# .../new_method/models/ - det_pp_en.rknn/rec_pp_en.rknn/en_dict.txt, copied
# in from rk3576_deploy/models/ (this folder takes nothing from outside
# itself - see this module's own docstring).
_MODELS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models")


def load_char_dict(path: str) -> list:
    """Must match `rk3576_deploy/infer_hsv_onnx_video.py::load_char_dict`
    EXACTLY - `ctc_greedy_decode` indexes this list directly by the model's
    raw class id (blank_idx=0 is skipped, never decoded, but every OTHER
    class id is used as-is, with NO -1 shift). That means class 0 must map
    to a placeholder (never actually read) and class 1 must map to
    `char_dict[1]` == the dict FILE's own first line - which only lines up
    if "blank" occupies slot 0 here. An earlier version of this function
    appended a trailing " " instead of prepending "blank" - en_dict.txt's
    OWN last line is already a space character (verified: `tail -1
    models/en_dict.txt` is a single space), so that trailing append was
    both wrong (no "blank" placeholder -> every real character decoded one
    dict-line PAST where it should - confirmed on real board output:
    "Screen"->"Tdsffo", every letter shifted +1 in the alphabet) and
    redundant (the file already ends in a space)."""
    with open(path, "r", encoding="utf-8") as f:
        return ["blank"] + [line.rstrip("\n") for line in f]


class OCREngine:
    def __init__(
        self,
        engine_name: str = "board",
        det_model: str = None,
        rec_model: str = None,
        char_dict_path: str = None,
        rec_batch_size: int = None,
        core: str = "auto",
        detect_profiler=None,
        recognize_profiler=None,
        debug: bool = False,
    ):
        from engines import REC_BATCH_SIZE_DEFAULT, build_engine

        det_model = det_model or os.path.join(_MODELS_DIR, "det_pp_en.rknn")
        rec_model = rec_model or os.path.join(_MODELS_DIR, "rec_pp_en.rknn")
        char_dict_path = char_dict_path or os.path.join(_MODELS_DIR, "en_dict.txt")
        self._rec_batch_size = rec_batch_size or REC_BATCH_SIZE_DEFAULT
        # Optional core/profiler.py::FrameProfiler pair - stored here (not
        # passed per-call) so detect()/recognize()/recognize_rois() keep the
        # exact same signature pipeline.py/screen_tracker.py already call
        # them with, no changes needed there to get profiling. TWO SEPARATE
        # profiler instances, not one shared - main.py's producer thread
        # only ever calls detect() and the consumer thread only ever calls
        # recognize()/recognize_rois(), so a single shared FrameProfiler
        # would be mutated from two threads at once (same reasoning
        # rk3576_deploy/README.md's own "pipeline parallelism" section gives
        # for using two separate FrameProfiler objects there).
        self._detect_profiler = detect_profiler
        self._recognize_profiler = recognize_profiler
        # --debug: prints raw detect/recognize counts and a sample of
        # recognized text every call - added to diagnose the "vitals={}
        # every frame" report on real board hardware (this couldn't be
        # tested on the dev machine - no rknnlite/rknn-toolkit2/onnxruntime
        # installed there, see this project's README).
        self._debug = debug

        self._engine = build_engine(
            engine_name, det_model, rec_model, rec_batch_size=self._rec_batch_size, core=core,
        )
        self._char_dict = load_char_dict(char_dict_path)

    @staticmethod
    def _measure(profiler, stage_name: str):
        return profiler.measure(stage_name) if profiler is not None else contextlib.nullcontext()

    def detect(self, frame: np.ndarray):
        """Returns the detector's raw quads (list of (4,2) float32 arrays,
        `pp_ocr_pre_post.det_postprocess`'s own shape) or an empty list if
        nothing detected. Callers that just want `(text, confidence, bbox)`
        per box should use `run()` instead - this is the low-level half of
        the detect/recognize split."""
        from pp_ocr_pre_post import det_postprocess, det_preprocess

        with self._measure(self._detect_profiler, "Detection Preprocess"):
            img, meta = det_preprocess(frame)
        with self._measure(self._detect_profiler, "Detection Inference"):
            pred = self._engine.run_det(img)
        with self._measure(self._detect_profiler, "Detection Postprocess"):
            boxes = det_postprocess(pred, meta)
        if self._debug:
            print(f"[ocr_engine] detect(): {len(boxes)} kutu bulundu")
        return boxes

    def recognize(self, frame: np.ndarray, dt_boxes) -> List[RawOCRBox]:
        """Crops + recognizes exactly the boxes `detect()` already found -
        the other half of the split. Returns the same shape `run()` does."""
        from pp_ocr_pre_post import get_rotate_crop_image

        if dt_boxes is None or len(dt_boxes) == 0:
            return []
        with self._measure(self._recognize_profiler, "Crop Text Regions"):
            crops = [get_rotate_crop_image(frame, quad) for quad in dt_boxes]
        rec_res = self._recognize_batched(crops)
        boxes = []
        for quad, (text, confidence) in zip(dt_boxes, rec_res):
            xs, ys = quad[:, 0], quad[:, 1]
            boxes.append(RawOCRBox(
                text=text, confidence=confidence,
                bbox=(float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())),
            ))
        if self._debug:
            sample = [(b.text, round(b.confidence, 2)) for b in boxes[:15]]
            print(f"[ocr_engine] recognize(): {len(boxes)} kutu, ornek: {sample}")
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
        `quads` keys are caller-chosen names (e.g. "HR", "NBP#0") purely to
        route results back - this function has no notion of vitals. Returns
        {key: (text, confidence)}, omitting nothing (unlike `run()`, there
        is no drop_score filtering here - the caller decides what a
        low-confidence read means for its own status logic)."""
        from pp_ocr_pre_post import get_rotate_crop_image

        if not quads:
            return {}
        keys = list(quads.keys())
        crops = []
        with self._measure(self._recognize_profiler, "Crop Text Regions"):
            for key in keys:
                x1, y1, x2, y2 = quads[key]
                quad = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=np.float32)
                crops.append(get_rotate_crop_image(frame, quad))
        rec_res = self._recognize_batched(crops)
        if self._debug:
            sample = list(zip(keys, [(t, round(c, 2)) for t, c in rec_res]))[:15]
            print(f"[ocr_engine] recognize_rois(): {len(rec_res)} roi, ornek: {sample}")
        return {key: (text, confidence) for key, (text, confidence) in zip(keys, rec_res)}

    def _recognize_batched(self, crops: List[np.ndarray]) -> List[Tuple[str, float]]:
        """Splits `crops` into `self._rec_batch_size`-sized chunks (rec.rknn
        is exported with a FIXED batch input, no dynamic batch support - see
        engines.py's own note), zero-pads the last chunk, and drops the
        dummy outputs afterward. Same chunking approach as
        `infer_hsv_onnx_video.py::recognize_batched` - profiler wiring added
        here instead (see `self._measure`/`self._profiler`), same reasoning
        that file's own docstring gives for keeping it separate."""
        from pp_ocr_pre_post import REC_INPUT_SHAPE, ctc_greedy_decode, rec_preprocess

        if not crops:
            return []
        img_h, img_w = REC_INPUT_SHAPE
        results: List[Tuple[str, float]] = []
        batch_input = np.zeros((self._rec_batch_size, img_h, img_w, 3), dtype=np.float32)
        for start in range(0, len(crops), self._rec_batch_size):
            chunk = crops[start:start + self._rec_batch_size]
            if len(chunk) < self._rec_batch_size:
                batch_input[:] = 0  # dummy slots must not leak a previous chunk's content
            with self._measure(self._recognize_profiler, "Recognition Preprocess"):
                for i, crop in enumerate(chunk):
                    rec_preprocess(crop, out=batch_input[i:i + 1])
            with self._measure(self._recognize_profiler, "Recognition Inference"):
                batch_output = self._engine.run_rec(batch_input)  # (rec_batch_size, T, C)
            with self._measure(self._recognize_profiler, "Recognition Decode"):
                for i in range(len(chunk)):
                    results.append(ctc_greedy_decode(batch_output[i:i + 1], self._char_dict))
        return results

    def close(self) -> None:
        self._engine.close()
