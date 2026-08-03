import numpy as np

from vlm_engine import _SHUTDOWN_SENTINEL, FlorenceVlmEngine, _map_caption_to_category

# Module-level worker functions (not lambdas/closures) - REQUIRED for
# multiprocessing's 'spawn' start method to pickle them by reference, same
# constraint _default_vlm_worker's own docstring documents. Must check for
# _SHUTDOWN_SENTINEL exactly like the real worker, NOT `is None` - a real
# request can legitimately be None too (no frame set yet), so treating None
# as shutdown would make a real no-frame call hang forever waiting for a
# response the worker never sends (see _SHUTDOWN_SENTINEL's own comment).


def _echo_worker(model_path, request_queue, response_queue):
    while True:
        request = request_queue.get()
        if isinstance(request, str) and request == _SHUTDOWN_SENTINEL:
            break
        frame_rgb = request
        shape = None if frame_rgb is None else frame_rgb.shape
        response_queue.put(("ok", f"ECHO:{model_path}|{shape}"))


def _failing_worker(model_path, request_queue, response_queue):
    while True:
        request = request_queue.get()
        if isinstance(request, str) and request == _SHUTDOWN_SENTINEL:
            break
        response_queue.put(("error", "model failed to load"))


def test_call_roundtrips_through_the_worker_process():
    engine = FlorenceVlmEngine(model_path="unused", worker=_echo_worker)
    engine.set_frame(np.zeros((4, 6, 3), dtype=np.uint8))
    result = engine("SYSTEM PROMPT", '{"chrome_words": []}')
    assert result == "ECHO:unused|(4, 6, 3)"
    engine.close()


def test_call_without_set_frame_sends_none():
    engine = FlorenceVlmEngine(model_path="unused", worker=_echo_worker)
    result = engine("SYSTEM PROMPT", "user prompt")
    assert result == "ECHO:unused|None"
    engine.close()


def test_set_frame_converts_bgr_to_rgb():
    engine = FlorenceVlmEngine(model_path="unused", worker=_echo_worker)
    frame_bgr = np.zeros((2, 2, 3), dtype=np.uint8)
    frame_bgr[0, 0] = [255, 0, 0]  # pure blue in BGR
    engine.set_frame(frame_bgr)
    assert engine._frame_rgb[0, 0].tolist() == [0, 0, 255]  # pure blue as RGB
    engine.close()


def test_call_raises_when_worker_reports_an_error():
    engine = FlorenceVlmEngine(model_path="unused", worker=_failing_worker)
    try:
        engine("SYSTEM PROMPT", "user prompt")
        assert False, "expected RuntimeError"
    except RuntimeError as exc:
        assert "model failed to load" in str(exc)
    engine.close()


def test_close_stops_the_worker_process():
    engine = FlorenceVlmEngine(model_path="unused", worker=_echo_worker)
    engine.close()
    assert engine._process.is_alive() is False


def test_map_caption_to_category_paused():
    assert _map_caption_to_category("The monitor screen appears frozen and paused.") == "PAUSED"


def test_map_caption_to_category_settings_menu():
    assert _map_caption_to_category("A settings menu with configuration options.") == "SETTINGS_MENU"


def test_map_caption_to_category_trend_graph():
    assert _map_caption_to_category("A chart showing a trend graph over time.") == "TREND_GRAPH_VIEW"


def test_map_caption_to_category_normal_monitoring():
    assert _map_caption_to_category("A patient monitor showing heart rate and vital signs.") == "NORMAL_MONITORING"


def test_map_caption_to_category_unknown_when_no_keyword_matches():
    assert _map_caption_to_category("A picture of a cat sitting on a chair.") == "UNKNOWN"


def test_map_caption_to_category_is_case_insensitive():
    assert _map_caption_to_category("PAUSED SCREEN") == "PAUSED"
