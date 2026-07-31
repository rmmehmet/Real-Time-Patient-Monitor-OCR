# -*- coding: utf-8 -*-
"""
llm_engine.py
==============
Real PC-side backend for core/screen_state_classifier.py's injectable
`llm_call: Callable[[str, str], str]` interface, running Qwen2.5-0.5B-
Instruct via `transformers` (torch, GPU if available) - NOT the RKLLM/RKNN-
converted board format. Separate backend from rk3576_deploy/.../
rkllm_engine.py: same model, same prompt/parsing contract
(screen_state_classifier.py), but two different runtimes for two different
targets - this one is plain HuggingFace `transformers` on PC/GPU, fast to
iterate with and real model output; the other is RKLLM Runtime's C API on
the RK3576 NPU, the actual deployment target.

WHY A SEPARATE PROCESS, NOT IN-PROCESS (found the hard way, 2026-07-31):
this project's core OCR engine (PaddleOCR/`paddlepaddle-gpu`) and
transformers/torch each bundle their OWN `cudnn_cnn64_9.dll`. On Windows,
whichever framework initializes CUDA FIRST in a given process claims that
DLL name for the rest of the process's lifetime; the SECOND framework to
touch CUDA then fails with `WinError 127: The specified procedure could
not be found` - reproducible in EITHER load order (confirmed: importing
`llm_engine`/torch before constructing `VitalsPipeline`'s `OCREngine`
crashes paddle's OWN cudnn load instead, the exact same failure mode
`core/bootstrap_vlm.py` (removed) originally hit and fixed the same way,
just with the two frameworks' roles reversed). A background THREAD
(pipeline.py's `_maybe_trigger_screen_state_classification` already runs
this off the video thread) shares the parent's DLL namespace, so it can't
escape this; a separate PROCESS gets its own, completely isolated one.

The model is loaded ONCE in a persistent worker process (`_default_worker`)
and kept alive for the pipeline's lifetime - unlike bootstrap_vlm's
fire-and-forget one-shot process, `TransformersLlmEngine.__call__` is a
synchronous request/response round-trip over two `multiprocessing.Queue`s,
matching `llm_call`'s expected (system_prompt, user_prompt) -> str contract
exactly. `close()` sends a sentinel to shut the worker down cleanly.
"""
import multiprocessing
from multiprocessing import Process, Queue
from typing import Callable, Optional


def _default_worker(model_path: str, max_new_tokens: int, request_queue: "Queue", response_queue: "Queue") -> None:
    """Runs in a separate process - see module docstring for why. MUST be a
    module-level function, not a method or closure: Windows' multiprocessing
    'spawn' start method re-imports this module in the child process and
    locates the target function by its module + name, it cannot pickle a
    bound method's `self` or a closure's captured variables (same
    constraint core/rkllm_engine.py and the removed core/bootstrap_vlm.py
    both documented). Loads the model ONCE, then answers requests from the
    queue until it receives the `None` shutdown sentinel."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForCausalLM.from_pretrained(model_path).to(device).eval()

    while True:
        request = request_queue.get()
        if request is None:
            break
        system_prompt, user_prompt = request
        try:
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ]
            prompt_text = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True,
            )
            inputs = tokenizer(prompt_text, return_tensors="pt").to(model.device)
            with torch.no_grad():
                output_ids = model.generate(
                    input_ids=inputs["input_ids"],
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    pad_token_id=tokenizer.eos_token_id,
                )
            # Slice at the TOKEN level (new tokens only), not by string
            # length after decoding - see rkllm_conversion/
            # generate_screen_state_calib.py's own fix for the same
            # misalignment bug (skip_special_tokens strips tokens still
            # literally present in the un-decoded chat-template text).
            new_tokens = output_ids[0][inputs["input_ids"].shape[1]:]
            text = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
            response_queue.put(("ok", text))
        except Exception as exc:  # noqa: BLE001 - must never crash the worker
            response_queue.put(("error", str(exc)))


class TransformersLlmEngine:
    """Spawns `_default_worker` (or an injected `worker`, for testing
    without loading the real model - see tests/test_llm_engine.py) in a
    separate process at construction time, and exposes a synchronous
    `(system_prompt, user_prompt) -> str` callable matching
    screen_state_classifier.classify_screen_state's `llm_call` parameter -
    pass an instance as VitalsPipeline(llm_call=...) to run the real model
    on PC."""

    def __init__(
        self,
        model_path: str,
        max_new_tokens: int = 16,
        worker: Optional[Callable] = None,
    ):
        self._worker = worker or _default_worker
        self._request_queue: "Queue" = multiprocessing.Queue()
        self._response_queue: "Queue" = multiprocessing.Queue()
        self._process = Process(
            target=self._worker,
            args=(model_path, max_new_tokens, self._request_queue, self._response_queue),
            daemon=True,
        )
        self._process.start()

    def __call__(self, system_prompt: str, user_prompt: str) -> str:
        self._request_queue.put((system_prompt, user_prompt))
        status, payload = self._response_queue.get()
        if status == "error":
            raise RuntimeError(f"llm_engine worker error: {payload}")
        return payload

    def close(self) -> None:
        if self._process.is_alive():
            self._request_queue.put(None)
            self._process.join(timeout=10.0)
