import ctypes

from rkllm_engine import (
    RKLLM_RUN_FINISH, RKLLM_RUN_NORMAL, RKLLMParam, RKLLMResult, RkllmScreenStateEngine,
)


class _FakeLib:
    """Stands in for the real librkllmrt.so (ctypes.CDLL). Each method is
    assigned as a plain closure INSTANCE attribute (not a bound method) -
    `_configure_signatures` sets `.restype`/`.argtypes` on whatever
    `lib.rkllm_xxx` resolves to, and a bound method wrapper (what a normal
    class method would produce) doesn't support arbitrary attribute
    assignment, while a plain function object does. Nothing actually
    crosses the FFI boundary here - see rkllm_engine.py's own docstring for
    why real end-to-end execution can only happen on the board."""

    def __init__(self, run_should_fail=False, init_should_fail=False):
        self.init_calls = []
        self.chat_template_calls = []
        self.run_calls = []
        self.destroy_calls = []
        self._captured_callback = None

        def rkllm_createDefaultParam():
            return RKLLMParam()

        def rkllm_init(handle_ptr, param_ptr, callback_ptr):
            if init_should_fail:
                return 1
            self.init_calls.append(param_ptr.contents.model_path)
            self._captured_callback = callback_ptr.contents.result_callback
            handle_ptr.contents.value = 12345
            return 0

        def rkllm_set_chat_template(handle, system_prompt, prefix, postfix):
            self.chat_template_calls.append(system_prompt)
            return 0

        def rkllm_run(handle, input_ptr, infer_param_ptr, userdata):
            self.run_calls.append(input_ptr.contents.prompt_input)
            if run_should_fail:
                return 1
            # Simulate RKLLM streaming: one NORMAL chunk, then FINISH.
            chunk = RKLLMResult()
            chunk.text = b"MENU_OR"
            self._captured_callback(ctypes.pointer(chunk), None, RKLLM_RUN_NORMAL)
            chunk2 = RKLLMResult()
            chunk2.text = b"_SETTINGS"
            self._captured_callback(ctypes.pointer(chunk2), None, RKLLM_RUN_NORMAL)
            finish = RKLLMResult()
            finish.text = b""
            self._captured_callback(ctypes.pointer(finish), None, RKLLM_RUN_FINISH)
            return 0

        def rkllm_destroy(handle):
            self.destroy_calls.append(handle)
            return 0

        self.rkllm_createDefaultParam = rkllm_createDefaultParam
        self.rkllm_init = rkllm_init
        self.rkllm_set_chat_template = rkllm_set_chat_template
        self.rkllm_run = rkllm_run
        self.rkllm_destroy = rkllm_destroy


def test_init_passes_model_path_to_rkllm_init():
    fake = _FakeLib()
    RkllmScreenStateEngine(model_path="/models/qwen.rkllm", _library=fake)
    assert fake.init_calls == [b"/models/qwen.rkllm"]


def test_init_raises_when_rkllm_init_fails():
    try:
        RkllmScreenStateEngine(model_path="/models/qwen.rkllm", _library=_FakeLib(init_should_fail=True))
        assert False, "expected RuntimeError"
    except RuntimeError as exc:
        assert "rkllm_init" in str(exc)


def test_call_sets_chat_template_and_returns_accumulated_text():
    fake = _FakeLib()
    engine = RkllmScreenStateEngine(model_path="/models/qwen.rkllm", _library=fake)

    result = engine("SYSTEM PROMPT", '{"chrome_words": []}')

    assert fake.chat_template_calls == [b"SYSTEM PROMPT"]
    assert fake.run_calls == [b'{"chrome_words": []}']
    assert result == "MENU_OR_SETTINGS"


def test_call_raises_when_rkllm_run_fails():
    engine = RkllmScreenStateEngine(model_path="/models/qwen.rkllm", _library=_FakeLib(run_should_fail=True))
    try:
        engine("SYSTEM PROMPT", "user prompt")
        assert False, "expected RuntimeError"
    except RuntimeError as exc:
        assert "rkllm_run" in str(exc)


def test_close_calls_rkllm_destroy():
    fake = _FakeLib()
    engine = RkllmScreenStateEngine(model_path="/models/qwen.rkllm", _library=fake)
    engine.close()
    assert len(fake.destroy_calls) == 1
