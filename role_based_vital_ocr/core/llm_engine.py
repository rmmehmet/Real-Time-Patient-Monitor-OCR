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


def _score_completion(model, tokenizer, prompt_text: str, completion: str, device: str) -> float:
    """Length-normalized mean log-probability the model assigns to
    generating `completion` as the continuation of `prompt_text` (teacher-
    forcing scoring - one forward pass, no sampling/generation loop
    needed). Used instead of free-generation-then-parse (see
    `_default_worker`'s own comment for why): scoring guarantees the
    result IS one of the closed CATEGORIES, never arbitrary text."""
    import torch

    full_text = prompt_text + completion
    prompt_ids = tokenizer(prompt_text, return_tensors="pt").input_ids
    full_ids = tokenizer(full_text, return_tensors="pt").input_ids.to(device)
    prompt_len = prompt_ids.shape[1]
    with torch.no_grad():
        logits = model(full_ids).logits[0]
    completion_ids = full_ids[0][prompt_len:]
    if completion_ids.shape[0] == 0:
        return float("-inf")
    log_probs = torch.log_softmax(logits[prompt_len - 1:-1], dim=-1)
    token_log_probs = log_probs.gather(1, completion_ids.unsqueeze(1)).squeeze(1)
    return token_log_probs.mean().item()


def _build_messages(system_prompt: str, user_prompt: str) -> list:
    """Few-shot-primed message list: one example per category (screen_
    state_classifier.FEW_SHOT_EXAMPLES) as prior user/assistant turns,
    then the real query - see _default_worker's own comment for why
    zero-shot scoring alone wasn't enough (it picked the same category
    regardless of input; a 0.5B model needs the examples to anchor which
    JSON shape maps to which category)."""
    from screen_state_classifier import FEW_SHOT_EXAMPLES, build_user_prompt

    messages = [{"role": "system", "content": system_prompt}]
    for example_summary, example_category in FEW_SHOT_EXAMPLES:
        messages.append({"role": "user", "content": build_user_prompt(example_summary)})
        messages.append({"role": "assistant", "content": example_category})
    messages.append({"role": "user", "content": user_prompt})
    return messages


def _default_worker(model_path: str, max_new_tokens: int, request_queue: "Queue", response_queue: "Queue") -> None:
    """Runs in a separate process - see module docstring for why. MUST be a
    module-level function, not a method or closure: Windows' multiprocessing
    'spawn' start method re-imports this module in the child process and
    locates the target function by its module + name, it cannot pickle a
    bound method's `self` or a closure's captured variables (same
    constraint core/rkllm_engine.py and the removed core/bootstrap_vlm.py
    both documented). Loads the model ONCE, then answers requests from the
    queue until it receives the `None` shutdown sentinel.

    Scores each of screen_state_classifier.CATEGORIES as a candidate
    completion and returns the highest-scoring one, instead of free-form
    `model.generate()` + string parsing (found the hard way testing
    against a real paused-monitor screen: Qwen2.5-0.5B-Instruct, greedy-
    decoded, does not reliably follow the "answer with exactly one
    category word" instruction - real observed output "Tek Kelime: STOP",
    which parse_llm_output correctly rejects as unparseable, so the
    classifier silently degraded to UNKNOWN on EVERY call, not just
    malformed ones).

    Plain zero-shot scoring alone still wasn't enough (found by testing
    4 distinct real summaries): raw per-category log-likelihood is
    dominated by how common/short a category STRING is in English, not
    by whether it fits the given context - it picked the exact same
    category for all 4 different inputs. Two corrections, both required:
      1. Few-shot priming (_build_messages) - one worked example per
         category as prior conversation turns.
      2. PMI-style calibration - each category's score is measured
         relative to its OWN baseline score (same few-shot-primed prompt,
         but with a content-free "{}" user query), which cancels out that
         per-string commonness bias and leaves only the part that
         actually depends on THIS context. Standard technique for
         likelihood-based zero/few-shot classification with small models
         (see e.g. Zhao et al., "Calibrate Before Use", 2021).
    Verified on 4 held-out real summaries (normal/settings/trend/paused,
    none identical to the few-shot examples): 4/4 correct, versus 1/4
    (always the same wrong category) without calibration.

    `max_new_tokens` is now unused by this scoring path but kept as a
    constructor/test parameter for backward compatibility with the
    injectable-worker tests."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from screen_state_classifier import CATEGORIES

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForCausalLM.from_pretrained(model_path).to(device).eval()

    # Baseline (content-free query) scores for PMI calibration - lazily
    # computed on the first request and cached per system_prompt (in
    # practice always the same SYSTEM_PROMPT constant, but keying on it
    # rather than hardcoding avoids the baseline silently going stale for
    # a caller that changes prompts between calls).
    baseline_cache: dict = {}

    def _baseline_scores(system_prompt: str) -> dict:
        if system_prompt not in baseline_cache:
            baseline_prompt = tokenizer.apply_chat_template(
                _build_messages(system_prompt, "{}"), tokenize=False, add_generation_prompt=True,
            )
            baseline_cache[system_prompt] = {
                category: _score_completion(model, tokenizer, baseline_prompt, category, device)
                for category in CATEGORIES
            }
        return baseline_cache[system_prompt]

    while True:
        request = request_queue.get()
        if request is None:
            break
        system_prompt, user_prompt = request
        try:
            messages = _build_messages(system_prompt, user_prompt)
            prompt_text = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True,
            )
            baseline = _baseline_scores(system_prompt)
            calibrated_scores = {
                category: _score_completion(model, tokenizer, prompt_text, category, device) - baseline[category]
                for category in CATEGORIES
            }
            text = max(calibrated_scores, key=calibrated_scores.get)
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
