import time

from bootstrap_vlm import VlmBootstrapHint


class _FakeFrame:
    def copy(self):
        return self


def test_get_result_is_none_before_any_run():
    hint = VlmBootstrapHint(model_loader=lambda name: (None, None), region_extractor=lambda m, p, f: {})
    assert hint.get_result() is None


def test_start_does_not_block_and_result_appears_after_thread_finishes():
    started = threading_event = __import__("threading").Event()

    def slow_loader(name):
        started.set()
        time.sleep(0.05)
        return "model", "processor"

    hint = VlmBootstrapHint(model_loader=slow_loader, region_extractor=lambda m, p, f: {"regions": ["header"]})
    t0 = time.time()
    hint.start(_FakeFrame())
    elapsed = time.time() - t0
    assert elapsed < 0.05  # start() returned before the slow loader finished - non-blocking

    hint._thread.join(timeout=2.0)
    assert hint.get_result() == {"regions": ["header"]}


def test_start_is_a_noop_while_a_run_is_already_in_flight():
    call_count = {"n": 0}

    def counting_loader(name):
        call_count["n"] += 1
        time.sleep(0.1)
        return "model", "processor"

    hint = VlmBootstrapHint(model_loader=counting_loader, region_extractor=lambda m, p, f: {})
    hint.start(_FakeFrame())
    hint.start(_FakeFrame())  # should be ignored - first run still in flight
    hint._thread.join(timeout=2.0)
    assert call_count["n"] == 1


def test_failed_run_never_crashes_and_leaves_result_none(capsys):
    def broken_extractor(model, processor, frame):
        raise RuntimeError("no GPU available")

    hint = VlmBootstrapHint(model_loader=lambda name: (None, None), region_extractor=broken_extractor)
    hint.start(_FakeFrame())
    hint._thread.join(timeout=2.0)

    assert hint.get_result() is None
    assert hint._failed is True
    captured = capsys.readouterr()
    assert "bootstrap_vlm" in captured.out


def test_start_is_noop_after_a_failure():
    call_count = {"n": 0}

    def counting_loader(name):
        call_count["n"] += 1
        raise RuntimeError("boom")

    hint = VlmBootstrapHint(model_loader=counting_loader, region_extractor=lambda m, p, f: {})
    hint.start(_FakeFrame())
    hint._thread.join(timeout=2.0)
    assert call_count["n"] == 1

    hint.start(_FakeFrame())  # must not retry after a failure
    assert call_count["n"] == 1
