# -*- coding: utf-8 -*-
"""
vlm_engine.py
==============
Real PC-side, IMAGE-based backend for core/screen_state_classifier.py's
injectable `llm_call: Callable[[str, str], str]` interface - an alternative
to llm_engine.py's text-only TransformersLlmEngine, using Florence-2's
smallest checkpoint (`microsoft/Florence-2-base`) instead of Qwen2.5-0.5B-
Instruct. main.py's `--screen-state-vlm` flag selects this backend instead
of `--screen-state-llm` - the two are mutually exclusive (pick exactly one
Faz C backend; see main.py's own argparse group).

WHY THIS EXISTS DESPITE THE README ALREADY DOCUMENTING WHY IT WAS DROPPED
ONCE: `hsv_color_pipeline`'s standalone VLM experiment
(`vlm_experiments/vlm_bbox_state_test.py`, see root README's "VLM
experiment" section) found Florence-2 could NOT do open-ended screen-state
classification the way a real instruction-following model (moondream2,
Qwen2.5-0.5B-Instruct) can - it only exposes a small set of FIXED task
tokens (`<CAPTION>`, `<OD>`, `<CAPTION_TO_PHRASE_GROUNDING>`,
`<OCR_WITH_REGION>`, etc.), never "answer this specific question." This
module is re-adding that same limited capability anyway (per explicit
request) as a second, selectable Faz C backend for comparison/experimentation
- NOT because the limitation above stopped applying. It works around it by
running a fixed captioning task (`<MORE_DETAILED_CAPTION>`) and mapping the
resulting free-text caption to one of screen_state_classifier.CATEGORIES via
a keyword heuristic (`_map_caption_to_category`) - conceptually the same
"weaker, best-effort fallback" pattern rk3576_deploy/role_based_vital_ocr/
core/rkllm_engine.py's few-shot priming already uses for a different reason
(no tokenizer binding there; no instruction-following here). Expect this
backend to be LESS reliable than TransformersLlmEngine at telling
NORMAL_MONITORING/SETTINGS_MENU/PAUSED/TREND_GRAPH_VIEW apart - it was never
validated against real footage the way the text LLM route was (see
core/llm_engine.py's own 4/4 held-out verification).

`system_prompt`/`user_prompt` (the OCR word+role JSON summary
core/screen_state_classifier.py builds) are IGNORED here entirely - the
opposite tradeoff from llm_engine.py, which never looks at the frame. This
backend instead needs the actual video frame, which classify_screen_state's
`llm_call: Callable[[str, str], str]` contract has no room for without
changing that contract for BOTH backends. Solved via an extra `set_frame`
method this class exposes (and llm_engine.TransformersLlmEngine does not):
core/pipeline.py's `_maybe_trigger_screen_state_classification` detects it
with a plain `hasattr` check and, only when present, primes it with the
current frame immediately before firing the (unchanged) `llm_call(system_
prompt, user_prompt)` call - see that method's own docstring.

WHY A SEPARATE PROCESS, NOT IN-PROCESS: identical reasoning to
llm_engine.py's own docstring - this project's OCR engine (PaddleOCR/
paddlepaddle-gpu) and torch/transformers each bundle their own
`cudnn_cnn64_9.dll` on Windows; whichever framework touches CUDA FIRST in a
process claims that DLL name, the second one to touch CUDA in the SAME
process then fails with `WinError 127`. A background thread shares the
parent's DLL namespace and can't escape this (confirmed the hard way for
llm_engine.py, see its docstring) - only a separate PROCESS gets its own,
fully isolated one. So this mirrors llm_engine.py's worker-process
architecture exactly, just swapping Qwen2.5-0.5B-Instruct's tokenizer/
scoring round-trip for Florence-2's image/task-prompt round-trip.
"""
import multiprocessing
from multiprocessing import Process, Queue
from typing import Callable, Optional

import numpy as np

_TASK_PROMPT = "<MORE_DETAILED_CAPTION>"

# A real request is either an np.ndarray (a frame) or None ("no frame yet -
# set_frame was never called, just say UNKNOWN" - see __call__'s docstring).
# `close()`'s shutdown signal must therefore be something else entirely, or
# the worker can't tell "no frame yet" apart from "shut down" - it would
# exit on the very first no-frame request instead of answering it, leaving
# the caller's response_queue.get() blocked forever (found by test_vlm_
# engine.py's own test_call_without_set_frame_sends_none hanging). A plain
# string can never collide with an ndarray/None request, checked via
# isinstance first since `ndarray == string` returns an array (or
# NotImplemented), never a clean bool an `if` could use directly.
_SHUTDOWN_SENTINEL = "__VLM_ENGINE_SHUTDOWN__"

# Keyword -> category heuristic over Florence-2's free-text caption output -
# see module docstring for why this exists instead of the closed-category
# output llm_engine.py's scoring approach guarantees by construction. Order
# matters: checked most-specific-first, first match wins (a caption
# mentioning both "paused" and "trend" is rare, but if it happens PAUSED is
# the more actionable read of the two).
_PAUSED_KEYWORDS = ("paused", "frozen", "freeze", "still image", "no motion", "pause")
_SETTINGS_KEYWORDS = ("menu", "setting", "setup screen", "configuration", "alarm limit")
_TREND_KEYWORDS = ("trend", "graph", "chart", "history plot")
# Any of these means "this still looks like a live monitor readout" - the
# NORMAL_MONITORING fallback, checked only after the three more specific
# categories above found nothing.
_NORMAL_KEYWORDS = ("monitor", "vital sign", "heart rate", "patient", "ecg", "waveform", "hospital")


def _map_caption_to_category(caption: str) -> str:
    """Never raises, always returns one of screen_state_classifier.CATEGORIES
    - "UNKNOWN" if the caption doesn't clearly match any keyword group,
    exactly like parse_llm_output's own fallback for the text backend."""
    text = caption.lower()
    if any(keyword in text for keyword in _PAUSED_KEYWORDS):
        return "PAUSED"
    if any(keyword in text for keyword in _SETTINGS_KEYWORDS):
        return "SETTINGS_MENU"
    if any(keyword in text for keyword in _TREND_KEYWORDS):
        return "TREND_GRAPH_VIEW"
    if any(keyword in text for keyword in _NORMAL_KEYWORDS):
        return "NORMAL_MONITORING"
    return "UNKNOWN"


def _default_vlm_worker(model_path: str, request_queue: "Queue", response_queue: "Queue") -> None:
    """Runs in a separate process - see module docstring. MUST be a
    module-level function, not a method/closure (same 'spawn'-picklability
    constraint core/llm_engine.py's _default_worker documents). Loads
    Florence-2 ONCE, then answers requests (a frame as an RGB `np.ndarray`,
    or `None` for "no frame yet - just say UNKNOWN") until the
    `_SHUTDOWN_SENTINEL` string arrives (see that constant's own comment for
    why this can't just be `None` too).

    `trust_remote_code=True` is required by Florence-2's HF repo (its model/
    processor classes are defined in the repo itself, not transformers
    proper) - same as every public example of loading this model family."""
    import torch
    from PIL import Image
    from transformers import AutoModelForCausalLM, AutoProcessor

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        model_path, trust_remote_code=True, torch_dtype=dtype,
    ).to(device).eval()
    processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)

    while True:
        request = request_queue.get()
        if isinstance(request, str) and request == _SHUTDOWN_SENTINEL:
            break
        frame_rgb = request  # np.ndarray (H, W, 3), RGB uint8, or None
        try:
            if frame_rgb is None:
                response_queue.put(("ok", "UNKNOWN"))
                continue
            image = Image.fromarray(frame_rgb)
            inputs = processor(text=_TASK_PROMPT, images=image, return_tensors="pt")
            inputs = {
                key: (value.to(device, dtype) if value.dtype.is_floating_point else value.to(device))
                for key, value in inputs.items()
            }
            generated_ids = model.generate(
                input_ids=inputs["input_ids"],
                pixel_values=inputs["pixel_values"],
                max_new_tokens=200,
                num_beams=3,
                do_sample=False,
            )
            generated_text = processor.batch_decode(generated_ids, skip_special_tokens=False)[0]
            parsed = processor.post_process_generation(
                generated_text, task=_TASK_PROMPT, image_size=image.size,
            )
            caption = parsed.get(_TASK_PROMPT, "")
            response_queue.put(("ok", _map_caption_to_category(caption)))
        except Exception as exc:  # noqa: BLE001 - must never crash the worker
            response_queue.put(("error", str(exc)))


class FlorenceVlmEngine:
    """Spawns `_default_vlm_worker` (or an injected `worker`, for testing
    without loading the real model - see tests/test_vlm_engine.py) in a
    separate process at construction time, and exposes the same synchronous
    `(system_prompt, user_prompt) -> str` callable llm_engine.
    TransformersLlmEngine does - pass an instance as
    VitalsPipeline(llm_call=...) to run Florence-2 instead of Qwen. Also
    exposes `set_frame`, which core/pipeline.py detects and calls right
    before invoking this - see module docstring for why."""

    def __init__(
        self,
        model_path: str = "microsoft/Florence-2-base",
        worker: Optional[Callable] = None,
    ):
        self._worker = worker or _default_vlm_worker
        self._request_queue: "Queue" = multiprocessing.Queue()
        self._response_queue: "Queue" = multiprocessing.Queue()
        self._process = Process(
            target=self._worker,
            args=(model_path, self._request_queue, self._response_queue),
            daemon=True,
        )
        self._process.start()
        self._frame_rgb: Optional[np.ndarray] = None

    def set_frame(self, frame_bgr: np.ndarray) -> None:
        """`frame_bgr` is an OpenCV-convention BGR frame (as read by
        cv2.VideoCapture) - converted to RGB here (what every HF vision
        model/processor expects) once, so the worker process never has to
        know which convention the caller used. Copies nothing itself
        (slicing already returns a new array) - the caller
        (core/pipeline.py) is responsible for handing this a frame it won't
        mutate again."""
        self._frame_rgb = frame_bgr[:, :, ::-1]

    def __call__(self, system_prompt: str, user_prompt: str) -> str:
        """`system_prompt`/`user_prompt` are accepted only to satisfy
        classify_screen_state's `llm_call` contract - see module docstring
        for why they're ignored (Florence-2 has no free-form instruction-
        following to hand them to). Uses whichever frame the most recent
        `set_frame` call stored; `None` if `set_frame` was never called
        (e.g. a caller that constructs this engine but never wires it
        through core/pipeline.py's frame-passing path)."""
        self._request_queue.put(self._frame_rgb)
        status, payload = self._response_queue.get()
        if status == "error":
            raise RuntimeError(f"vlm_engine worker error: {payload}")
        return payload

    def close(self) -> None:
        if self._process.is_alive():
            self._request_queue.put(_SHUTDOWN_SENTINEL)
            self._process.join(timeout=10.0)
