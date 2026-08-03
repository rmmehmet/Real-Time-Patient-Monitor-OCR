# -*- coding: utf-8 -*-
"""
rkllm_engine.py
================
Real board-side backend for core/screen_state_classifier.py's injectable
`llm_call: Callable[[str, str], str]` interface (system_prompt, user_prompt)
-> raw completion text), calling RKLLM Runtime's C API (librkllmrt.so)
directly via ctypes.

WHY CTYPES, NOT A PYTHON PACKAGE: unlike rknn-toolkit-lite2 (core/engines.py
::BoardEngine, a real pip-installable `rknnlite` package), RKLLM Runtime has
NO official Python binding - only a C header (rkllm.h) and a demo C++
program (rknn-llm/examples/rkllm_api_demo/deploy/src/llm_demo.cpp). The
struct/function definitions below are transcribed directly from that header
(rknn-llm/rkllm-runtime/Linux/librkllm_api/include/rkllm.h, 2026-07-31) -
only the subset this module actually uses (plain-text prompt in, plain-text
generation out, synchronous `rkllm_run`) is wired up; multimodal/LoRA/
prompt-cache/streaming-pause features in the header are declared for
struct-layout correctness (ctypes needs the FULL struct layout to compute
correct field offsets) but never exercised.

SADECE GERCEK RK3576 KARTINDA CALISIR: `librkllmrt.so` is an aarch64 build
(rkllm-runtime/Linux/librkllm_api/aarch64/librkllmrt.so) - this project's
PC/WSL dev environment cannot load or run it (wrong architecture), exactly
like BoardEngine's own `rknnlite` import. The `.so` must be deployed onto
the board (alongside this folder, or at a path passed via `lib_path`/
main.py's --screen-state-rkllm-lib) - not something this module can verify
end-to-end outside the physical device. What CAN be verified off-board is
the pure-Python struct-building/callback-accumulation logic, by injecting a
fake ctypes-like object via the `_library` parameter (see tests/
test_rkllm_engine.py) - same dependency-injection pattern this project
already uses everywhere else (OCREngine, VlmBootstrapHint before it, etc.).

FEW-SHOT PRIMING (2026-08-03, UNVERIFIED ON REAL HARDWARE): the PC-side
transformers backend (llm_engine.py) found free-form generation alone
unreliable on this same Qwen2.5-0.5B model (real observed output: "Tek
Kelime: STOP", not one of the 5 valid categories) and fixed it with (1)
few-shot priming - the model shown one worked example per category before
the real query - and (2) PMI-style log-likelihood SCORING of each
candidate category instead of free generation, so the output is always
one of the 5 valid strings by construction. Only (1) is portable here:
scoring requires teacher-forcing a candidate completion and reading back
its per-token log-probability, which needs a TOKENIZER (to know which
vocab id each candidate string's tokens are) - `rkllm_run`'s exposed
surface (this header's transcribed subset) has no tokenizer binding, only
plain-text prompt in / plain-text generation out, so there's no way to map
a candidate string to the ids `RKLLMResult.logits` would score. `_build_
primed_prompt` below instead embeds the SAME few-shot examples
(screen_state_classifier.FEW_SHOT_EXAMPLES) as literal text ahead of the
real query, all within the ONE prompt string this API's single-turn
generate call accepts - the same idea as PC's fix, but weaker (PC's own
testing found few-shot ALONE, without the scoring/calibration half, still
picked the same category regardless of input on held-out cases). This
narrows the gap without needing anything this API doesn't expose, but is
NOT expected to fully close it, and - like every other real-hardware claim
in this module - has not been run against a physical board; it can only be
checked here for "does it build the expected prompt/call the fake library
correctly" (tests/test_rkllm_engine.py), not "does it actually improve the
model's classification accuracy" - that needs the genuine RK3576 device.
"""
import ctypes
import os
from typing import Optional

_HERE = os.path.dirname(os.path.abspath(__file__))

RKLLM_INPUT_PROMPT = 0
RKLLM_INFER_GENERATE = 0
RKLLM_RUN_NORMAL = 0
RKLLM_RUN_WAITING = 1
RKLLM_RUN_FINISH = 2
RKLLM_RUN_ERROR = 3


class RKLLMExtendParam(ctypes.Structure):
    _fields_ = [
        ("base_domain_id", ctypes.c_int32),
        ("embed_flash", ctypes.c_int8),
        ("enabled_cpus_num", ctypes.c_int8),
        ("enabled_cpus_mask", ctypes.c_uint32),
        ("n_batch", ctypes.c_uint8),
        ("use_cross_attn", ctypes.c_int8),
        ("reserved", ctypes.c_uint8 * 104),
    ]


class RKLLMParam(ctypes.Structure):
    _fields_ = [
        ("model_path", ctypes.c_char_p),
        ("max_context_len", ctypes.c_int32),
        ("max_new_tokens", ctypes.c_int32),
        ("top_k", ctypes.c_int32),
        ("n_keep", ctypes.c_int32),
        ("top_p", ctypes.c_float),
        ("temperature", ctypes.c_float),
        ("repeat_penalty", ctypes.c_float),
        ("frequency_penalty", ctypes.c_float),
        ("presence_penalty", ctypes.c_float),
        ("mirostat", ctypes.c_int32),
        ("mirostat_tau", ctypes.c_float),
        ("mirostat_eta", ctypes.c_float),
        ("skip_special_token", ctypes.c_bool),
        ("ignore_eos_token", ctypes.c_bool),
        ("is_async", ctypes.c_bool),
        ("extend_param", RKLLMExtendParam),
    ]


class RKLLMEmbedInput(ctypes.Structure):
    _fields_ = [("embed", ctypes.POINTER(ctypes.c_float)), ("n_tokens", ctypes.c_size_t)]


class RKLLMTokenInput(ctypes.Structure):
    _fields_ = [("input_ids", ctypes.POINTER(ctypes.c_int32)), ("n_tokens", ctypes.c_size_t)]


class _RKLLMImageInput(ctypes.Structure):
    _fields_ = [
        ("image_embed", ctypes.POINTER(ctypes.c_float)),
        ("n_image_tokens", ctypes.c_size_t),
        ("n_image", ctypes.c_size_t),
        ("image_start", ctypes.c_char_p),
        ("image_end", ctypes.c_char_p),
        ("image_content", ctypes.c_char_p),
        ("image_width", ctypes.c_size_t),
        ("image_height", ctypes.c_size_t),
    ]


class _RKLLMVideoInput(ctypes.Structure):
    _fields_ = [
        ("video_embed", ctypes.POINTER(ctypes.c_float)),
        ("n_frame_tokens", ctypes.c_size_t),
        ("n_frame_per_video", ctypes.c_size_t),
        ("n_video", ctypes.c_size_t),
        ("video_start", ctypes.c_char_p),
        ("video_end", ctypes.c_char_p),
        ("video_content", ctypes.c_char_p),
        ("frame_width", ctypes.c_size_t),
        ("frame_height", ctypes.c_size_t),
    ]


class RKLLMMultiModalInput(ctypes.Structure):
    _fields_ = [
        ("prompt", ctypes.c_char_p),
        ("image", _RKLLMImageInput),
        ("video", _RKLLMVideoInput),
    ]


class _RKLLMInputUnion(ctypes.Union):
    _fields_ = [
        ("prompt_input", ctypes.c_char_p),
        ("embed_input", RKLLMEmbedInput),
        ("token_input", RKLLMTokenInput),
        ("multimodal_input", RKLLMMultiModalInput),
    ]


class RKLLMInput(ctypes.Structure):
    _anonymous_ = ("_union",)
    _fields_ = [
        ("role", ctypes.c_char_p),
        ("enable_thinking", ctypes.c_bool),
        ("input_type", ctypes.c_int),
        ("_union", _RKLLMInputUnion),
    ]


class RKLLMLoraParam(ctypes.Structure):
    _fields_ = [("lora_adapter_name", ctypes.c_char_p)]


class RKLLMPromptCacheParam(ctypes.Structure):
    _fields_ = [("save_prompt_cache", ctypes.c_int), ("prompt_cache_path", ctypes.c_char_p)]


class RKLLMSamplingParam(ctypes.Structure):
    _fields_ = [
        ("top_k", ctypes.c_int32), ("top_p", ctypes.c_float), ("temperature", ctypes.c_float),
        ("repeat_penalty", ctypes.c_float), ("frequency_penalty", ctypes.c_float),
        ("presence_penalty", ctypes.c_float), ("mirostat", ctypes.c_int32),
        ("mirostat_tau", ctypes.c_float), ("mirostat_eta", ctypes.c_float),
    ]


class RKLLMInferParam(ctypes.Structure):
    _fields_ = [
        ("mode", ctypes.c_int),
        ("lora_params", ctypes.POINTER(RKLLMLoraParam)),
        ("prompt_cache_params", ctypes.POINTER(RKLLMPromptCacheParam)),
        ("sampling_params", ctypes.POINTER(RKLLMSamplingParam)),
        ("keep_history", ctypes.c_int),
        ("max_new_tokens", ctypes.c_int32),
    ]


class RKLLMResultLastHiddenLayer(ctypes.Structure):
    _fields_ = [
        ("hidden_states", ctypes.POINTER(ctypes.c_float)),
        ("embd_size", ctypes.c_int),
        ("num_tokens", ctypes.c_int),
    ]


class RKLLMResultLogits(ctypes.Structure):
    _fields_ = [
        ("logits", ctypes.POINTER(ctypes.c_float)),
        ("vocab_size", ctypes.c_int),
        ("num_tokens", ctypes.c_int),
    ]


class RKLLMPerfStat(ctypes.Structure):
    _fields_ = [
        ("prefill_time_ms", ctypes.c_float), ("prefill_tokens", ctypes.c_int),
        ("generate_time_ms", ctypes.c_float), ("generate_tokens", ctypes.c_int),
        ("memory_usage_mb", ctypes.c_float),
    ]


class RKLLMResult(ctypes.Structure):
    _fields_ = [
        ("text", ctypes.c_char_p),
        ("token_id", ctypes.c_int32),
        ("last_hidden_layer", RKLLMResultLastHiddenLayer),
        ("logits", RKLLMResultLogits),
        ("perf", RKLLMPerfStat),
    ]


LLMResultCallback = ctypes.CFUNCTYPE(
    ctypes.c_int, ctypes.POINTER(RKLLMResult), ctypes.c_void_p, ctypes.c_int
)


class RKLLMCallback(ctypes.Structure):
    _fields_ = [
        ("result_callback", LLMResultCallback),
        ("result_userdata", ctypes.c_void_p),
        ("tokenizer_callback", ctypes.c_void_p),  # unused (model has its own tokenizer) - NULL
        ("tokenizer_userdata", ctypes.c_void_p),
        ("embed_callback", ctypes.c_void_p),  # unused (model has its own embedding layer) - NULL
        ("embed_userdata", ctypes.c_void_p),
    ]


def _default_lib_path() -> str:
    """Conventional location: librkllmrt.so copied alongside this module on
    the board (see rk3576_deploy/README.md's deployment step) - NOT
    auto-discovered from a system path, since this project's other NPU
    dependency (rknnlite) is a proper installed package while this one
    isn't."""
    return os.path.join(_HERE, "librkllmrt.so")


def _build_primed_prompt(user_prompt: str) -> str:
    """Embeds screen_state_classifier.FEW_SHOT_EXAMPLES as literal text
    ahead of the real query, all within the ONE prompt string rkllm_run's
    single-turn generate call accepts - see this module's own docstring
    ("FEW-SHOT PRIMING") for why this is the portable half of PC's fix and
    not the full thing (no scoring/calibration - this API has no tokenizer
    binding to score a candidate completion against). Imported lazily
    (function-local, not module-level) purely to avoid import-order
    surprises for callers that only need the ctypes struct definitions
    (e.g. tests/test_rkllm_engine.py) without config/ being on sys.path
    yet - screen_state_classifier itself has no rkllm dependency, so
    there's no real circular-import risk, just caution."""
    from screen_state_classifier import FEW_SHOT_EXAMPLES, build_user_prompt

    examples_text = "\n\n".join(
        f"Örnek girdi: {build_user_prompt(summary)}\nDoğru kategori: {category}"
        for summary, category in FEW_SHOT_EXAMPLES
    )
    return (
        "Aşağıda örnek girdi/kategori çiftleri var - aynı formatta, gerçek "
        f"bir girdi için doğru kategoriyi üreteceksin:\n\n{examples_text}\n\n"
        f"Şimdi gerçek girdi:\n{user_prompt}"
    )


def _configure_signatures(lib) -> None:
    lib.rkllm_createDefaultParam.restype = RKLLMParam
    lib.rkllm_createDefaultParam.argtypes = []
    lib.rkllm_init.restype = ctypes.c_int
    lib.rkllm_init.argtypes = [
        ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(RKLLMParam), ctypes.POINTER(RKLLMCallback),
    ]
    lib.rkllm_set_chat_template.restype = ctypes.c_int
    lib.rkllm_set_chat_template.argtypes = [
        ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p,
    ]
    lib.rkllm_run.restype = ctypes.c_int
    lib.rkllm_run.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(RKLLMInput), ctypes.POINTER(RKLLMInferParam), ctypes.c_void_p,
    ]
    lib.rkllm_destroy.restype = ctypes.c_int
    lib.rkllm_destroy.argtypes = [ctypes.c_void_p]


class RkllmScreenStateEngine:
    """Loads a converted `.rkllm` model (see new_method/rkllm_conversion/ -
    the PC-side conversion tooling this is the board-side counterpart of)
    and exposes it as a plain `(system_prompt, user_prompt) -> str`
    callable, matching screen_state_classifier.classify_screen_state's
    `llm_call` parameter exactly - pass an instance of this class as
    VitalsPipeline(llm_call=...) to turn the feature on for real.

    One-shot, synchronous generation only (RKLLM_INFER_GENERATE via the
    blocking `rkllm_run`, not `rkllm_run_async`) - matches this feature's own
    usage pattern (triggered rarely, off the video thread already via
    pipeline.py's background thread, so a blocking C call here is fine).
    """

    def __init__(
        self,
        model_path: str,
        lib_path: Optional[str] = None,
        max_context_len: int = 1024,
        max_new_tokens: int = 16,
        _library=None,
    ):
        self._lib = _library if _library is not None else ctypes.CDLL(lib_path or _default_lib_path())
        _configure_signatures(self._lib)

        param = self._lib.rkllm_createDefaultParam()
        param.model_path = model_path.encode("utf-8")
        param.max_context_len = max_context_len
        param.max_new_tokens = max_new_tokens
        param.top_k = 1
        param.temperature = 0.3
        param.repeat_penalty = 1.1
        param.skip_special_token = True
        param.extend_param.base_domain_id = 0
        param.extend_param.embed_flash = 1

        self._pending_text_chunks = []
        self._result_callback = LLMResultCallback(self._on_result)
        callback_struct = RKLLMCallback()
        callback_struct.result_callback = self._result_callback

        self._handle = ctypes.c_void_p()
        ret = self._lib.rkllm_init(ctypes.pointer(self._handle), ctypes.pointer(param), ctypes.pointer(callback_struct))
        if ret != 0:
            raise RuntimeError(f"rkllm_init failed (ret={ret}) - model_path={model_path!r}")

    def _on_result(self, result_ptr, _userdata, state) -> int:
        if state == RKLLM_RUN_NORMAL:
            result = result_ptr.contents
            if result.text:
                self._pending_text_chunks.append(result.text.decode("utf-8", errors="replace"))
        return 0

    def __call__(self, system_prompt: str, user_prompt: str) -> str:
        """The `llm_call` interface classify_screen_state expects. Sets the
        chat template's system prompt on every call (cheap, and this
        module's own system prompt never changes across calls in practice)
        then runs the (few-shot-primed, see _build_primed_prompt) user
        prompt synchronously, returning the accumulated generated text.

        The priming step is wrapped defensively: if it ever raises for any
        reason (e.g. screen_state_classifier's own import chain breaking),
        this silently falls back to the plain, un-primed user_prompt rather
        than letting an unrelated import problem take down the (already
        rare, background-thread) screen-state call entirely."""
        ret = self._lib.rkllm_set_chat_template(
            self._handle, system_prompt.encode("utf-8"), b"", b"",
        )
        if ret != 0:
            raise RuntimeError(f"rkllm_set_chat_template failed (ret={ret})")

        try:
            primed_prompt = _build_primed_prompt(user_prompt)
        except Exception:
            primed_prompt = user_prompt

        self._pending_text_chunks = []
        rkllm_input = RKLLMInput()
        rkllm_input.role = b"user"
        rkllm_input.enable_thinking = False
        rkllm_input.input_type = RKLLM_INPUT_PROMPT
        rkllm_input.prompt_input = primed_prompt.encode("utf-8")

        infer_param = RKLLMInferParam()
        infer_param.mode = RKLLM_INFER_GENERATE
        infer_param.keep_history = 0

        ret = self._lib.rkllm_run(self._handle, ctypes.pointer(rkllm_input), ctypes.pointer(infer_param), None)
        if ret != 0:
            raise RuntimeError(f"rkllm_run failed (ret={ret})")
        return "".join(self._pending_text_chunks)

    def close(self) -> None:
        if self._handle:
            self._lib.rkllm_destroy(self._handle)
            self._handle = ctypes.c_void_p()
