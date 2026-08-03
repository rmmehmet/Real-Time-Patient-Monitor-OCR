from llm_engine import TransformersLlmEngine

# Module-level worker functions (not lambdas/closures) - REQUIRED for
# multiprocessing's 'spawn' start method to pickle them by reference, same
# constraint _default_worker's own docstring documents.


def _echo_worker(model_path, max_new_tokens, request_queue, response_queue):
    while True:
        request = request_queue.get()
        if request is None:
            break
        system_prompt, user_prompt = request
        response_queue.put(("ok", f"ECHO:{system_prompt}|{user_prompt}|{max_new_tokens}"))


def _failing_worker(model_path, max_new_tokens, request_queue, response_queue):
    while True:
        request = request_queue.get()
        if request is None:
            break
        response_queue.put(("error", "model failed to load"))


def test_call_roundtrips_through_the_worker_process():
    engine = TransformersLlmEngine(model_path="unused", max_new_tokens=8, worker=_echo_worker)
    result = engine("SYSTEM PROMPT", '{"chrome_words": []}')
    assert result == 'ECHO:SYSTEM PROMPT|{"chrome_words": []}|8'
    engine.close()


def test_call_can_be_invoked_multiple_times():
    engine = TransformersLlmEngine(model_path="unused", worker=_echo_worker)
    first = engine("SYS1", "USER1")
    second = engine("SYS2", "USER2")
    assert first == "ECHO:SYS1|USER1|16"
    assert second == "ECHO:SYS2|USER2|16"
    engine.close()


def test_call_raises_when_worker_reports_an_error():
    engine = TransformersLlmEngine(model_path="unused", worker=_failing_worker)
    try:
        engine("SYSTEM PROMPT", "user prompt")
        assert False, "expected RuntimeError"
    except RuntimeError as exc:
        assert "model failed to load" in str(exc)
    engine.close()


def test_close_stops_the_worker_process():
    engine = TransformersLlmEngine(model_path="unused", worker=_echo_worker)
    engine.close()
    assert engine._process.is_alive() is False
