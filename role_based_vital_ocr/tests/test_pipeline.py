import time

import numpy as np

from pipeline import VitalsPipeline, decide_frame_kind
from roles import RawOCRBox
from tests.fixture_loader import load_fixture
from config.settings import load_vocabulary, load_expected_vitals

VOCAB = load_vocabulary()
VITALS = load_expected_vitals()
# Matches fixture1's own coordinate scale (frame_width=1280, frame_height=720)
# so classify_frame's ratio-based thresholds behave the same as the fixture
# tests already validated - only .shape is ever read off this by the code
# under test, so an all-zero array is fine.
FRAME = np.zeros((720, 1280, 3), dtype=np.uint8)


def _fixture1_boxes():
    dump = load_fixture("sample_raw_ocr_dump.json")
    return [RawOCRBox(b["text"], b["confidence"], tuple(b["bbox"])) for b in dump["boxes"]]


class FakeEngine:
    """Counts calls so tests can assert the tracker actually stopped
    calling detect()/recognize() once tracking kicked in."""

    def __init__(self, boxes):
        self._boxes = boxes
        self.detect_calls = 0
        self.recognize_calls = 0
        self.recognize_rois_calls = 0

    def detect(self, frame):
        self.detect_calls += 1
        return "dummy_dt_boxes"

    def recognize(self, frame, dt_boxes):
        self.recognize_calls += 1
        return self._boxes

    def recognize_rois(self, frame, quads):
        self.recognize_rois_calls += 1
        return {key: ("99", 0.99) for key in quads}

    def close(self):
        pass


def test_decide_frame_kind_full_when_tracking_disabled():
    assert decide_frame_kind(None) == "full"


def test_pipeline_locks_reference_after_n_stable_frames_then_stops_calling_detect():
    engine = FakeEngine(_fixture1_boxes())
    pipeline = VitalsPipeline(engine=engine, screen_tracking_enabled=True, vocabulary=VOCAB, expected_vitals=VITALS)
    pipeline.tracker_state.reference_lock_frames = 3

    for _ in range(3):
        pipeline.process_frame(frame=FRAME)
    mode, reference, _elapsed = pipeline.tracker_state.snapshot()
    assert mode == "tracking"
    assert reference is not None
    assert engine.detect_calls == 3  # 3 cold frames, each a real detect+recognize

    engine.detect_calls = 0
    engine.recognize_calls = 0
    for _ in range(5):
        pipeline.process_frame(frame=FRAME)
    assert engine.detect_calls == 0  # tracking mode never calls detect at all
    assert engine.recognize_calls == 0
    assert engine.recognize_rois_calls == 5


def test_pipeline_stays_cold_with_no_confident_vitals():
    engine = FakeEngine(boxes=[])  # nothing ever detected
    pipeline = VitalsPipeline(engine=engine, screen_tracking_enabled=True, vocabulary=VOCAB, expected_vitals=VITALS)
    for _ in range(5):
        pipeline.process_frame(frame=FRAME)
    mode, reference, _elapsed = pipeline.tracker_state.snapshot()
    assert mode == "cold"
    assert reference is None
    assert engine.detect_calls == 5


def test_pipeline_verify_frame_does_a_full_reclassify_and_stays_tracking():
    # A "verify" frame is a full detect+recognize+classify (see
    # extend_or_verify_reference's docstring for why it isn't a cheap
    # label-only check) - it should behave like a "full" frame in terms of
    # engine calls, but then feed the result through extend_or_verify_reference
    # instead of try_build_reference.
    engine = FakeEngine(_fixture1_boxes())
    pipeline = VitalsPipeline(engine=engine, screen_tracking_enabled=True, vocabulary=VOCAB, expected_vitals=VITALS)
    pipeline.tracker_state.reference_lock_frames = 1
    pipeline.process_frame(frame=FRAME)  # locks immediately
    mode, _reference, _elapsed = pipeline.tracker_state.snapshot()
    assert mode == "tracking"

    # Force the verify interval to have elapsed without sleeping.
    pipeline.tracker_state.last_check_time = time.time() - 999.0
    engine.detect_calls = 0
    engine.recognize_calls = 0
    engine.recognize_rois_calls = 0
    result = pipeline.process_frame(frame=FRAME)

    assert engine.detect_calls == 1
    assert engine.recognize_calls == 1
    assert engine.recognize_rois_calls == 0
    assert result.vitals  # a fresh, fully current result, not a stale carry-over
    mode, _reference, _elapsed = pipeline.tracker_state.snapshot()
    assert mode == "tracking"  # same fixture read again -> quorum still met, stays tracking


def test_handle_verify_frame_does_not_crash_when_reference_already_dropped():
    # Regression: main.py's producer/consumer threading decides a frame's
    # kind ONE frame ahead (see decide_frame_kind's own docstring). If a
    # PRIOR verify frame's own failure already dropped the reference
    # (set_cold()) on the consumer thread before this ALREADY-queued
    # "verify" frame gets processed, handle_verify_frame used to call
    # extend_or_verify_reference(None, ...) and crash on
    # `reference.value_quads_by_label` - found on a real 4700+ frame video
    # run. Must degrade to cold-frame behavior instead of raising.
    engine = FakeEngine(_fixture1_boxes())
    pipeline = VitalsPipeline(engine=engine, screen_tracking_enabled=True, vocabulary=VOCAB, expected_vitals=VITALS)
    assert pipeline.tracker_state.reference is None  # never locked - simulates the stale-race state

    result = pipeline.handle_verify_frame(frame=FRAME)  # must not raise

    assert result.vitals  # still did real classification work, just as a "cold" attempt


def test_screen_tracking_disabled_always_calls_full_detect():
    engine = FakeEngine(_fixture1_boxes())
    pipeline = VitalsPipeline(engine=engine, screen_tracking_enabled=False, vocabulary=VOCAB, expected_vitals=VITALS)
    for _ in range(5):
        pipeline.process_frame(frame=FRAME)
    assert pipeline.tracker_state is None
    assert engine.detect_calls == 5
    assert engine.recognize_calls == 5
    assert engine.recognize_rois_calls == 0


def _hr_boxes():
    """Minimal synthetic box pair - proven to classify_frame as a single OK
    HR vital (verified interactively before writing this plan: classify_frame([...], 1280, 720, VOCAB, VITALS).vitals == {"HR": {"value": "83", "status": "OK", ...}})."""
    return [
        RawOCRBox("HR", 1.0, (865, 68, 907, 94)),
        RawOCRBox("83", 1.0, (928, 102, 1061, 208)),
    ]


def _spo2_boxes():
    """Same idea as _hr_boxes() for SpO2 - verified to classify as a single
    OK SpO2 vital with no overlap with _hr_boxes()'s HR."""
    return [
        RawOCRBox("SpO2", 1.0, (863, 202, 936, 232)),
        RawOCRBox("99", 1.0, (929, 238, 1061, 339)),
    ]


def test_first_lock_has_no_screen_change():
    # Nothing to compare the first-ever lock against - see
    # detect_screen_change's own "first observation" behavior.
    engine = FakeEngine(_hr_boxes())
    pipeline = VitalsPipeline(engine=engine, screen_tracking_enabled=True, vocabulary=VOCAB, expected_vitals=VITALS)
    pipeline.tracker_state.reference_lock_frames = 1
    result = pipeline.process_frame(frame=FRAME)
    mode, _reference, _elapsed = pipeline.tracker_state.snapshot()
    assert mode == "tracking"
    assert result.screen_change is None
    assert pipeline.tracker_state.last_known_layout is not None


def test_relock_with_different_layout_reports_screen_change():
    # Lock with HR only, force a drop back to COLD (an empty-box verify
    # frame fails HR's own quorum outright - 0 of 1 tracked label reads
    # back OK), then re-lock on SpO2 only - the resulting lock's
    # screen_change must reflect exactly that HR was lost and SpO2 gained.
    engine = FakeEngine(_hr_boxes())
    pipeline = VitalsPipeline(engine=engine, screen_tracking_enabled=True, vocabulary=VOCAB, expected_vitals=VITALS)
    pipeline.tracker_state.reference_lock_frames = 1
    pipeline.process_frame(frame=FRAME)  # locks on HR
    mode, _reference, _elapsed = pipeline.tracker_state.snapshot()
    assert mode == "tracking"
    first_layout = pipeline.tracker_state.last_known_layout
    assert first_layout.vitals == frozenset({"HR"})

    # Force verify to fire with NOTHING detected - HR's quorum (1 tracked
    # label, 0 read back OK) fails outright, forcing a drop to COLD.
    pipeline.tracker_state.last_check_time = time.time() - 999.0
    engine._boxes = []
    pipeline.process_frame(frame=FRAME)
    mode, _reference, _elapsed = pipeline.tracker_state.snapshot()
    assert mode == "cold"
    assert pipeline.tracker_state.last_known_layout is first_layout  # NOT cleared by the drop

    # Re-lock on a completely different vital.
    engine._boxes = _spo2_boxes()
    pipeline.tracker_state.reference_lock_frames = 1
    result = pipeline.process_frame(frame=FRAME)
    mode, _reference, _elapsed = pipeline.tracker_state.snapshot()
    assert mode == "tracking"
    assert result.screen_change is not None
    assert result.screen_change.lost_vitals == frozenset({"HR"})
    assert result.screen_change.gained_vitals == frozenset({"SpO2"})


def test_tracking_frame_preserves_alarm_status_until_verify_clears_it():
    # read_tracking_frame() itself always writes status=OK (see its own
    # docstring) - VitalsPipeline's alarm cache is what's under test here,
    # not screen_tracker.py.
    alarm_boxes = [
        RawOCRBox("HR High", 1.0, (865, 68, 950, 94)),
        RawOCRBox("83", 1.0, (928, 102, 1061, 208)),
    ]
    engine = FakeEngine(alarm_boxes)
    pipeline = VitalsPipeline(engine=engine, screen_tracking_enabled=True, vocabulary=VOCAB, expected_vitals=VITALS)
    pipeline.tracker_state.reference_lock_frames = 1
    locked_result = pipeline.process_frame(frame=FRAME)  # "full" - locks with HR ALARM_HIGH
    assert locked_result.vitals["HR"]["status"] == "ALARM_HIGH"

    tracking_result = pipeline.process_frame(frame=FRAME)  # "tracking" - alarm must survive
    assert tracking_result.vitals["HR"]["status"] == "ALARM_HIGH"

    # Force a verify with the alarm genuinely cleared - cache must drop it.
    engine._boxes = _hr_boxes()  # plain "HR"/"83", no severity word
    pipeline.tracker_state.last_check_time = time.time() - 999.0
    verify_result = pipeline.process_frame(frame=FRAME)  # "verify"
    assert verify_result.vitals["HR"]["status"] == "OK"

    tracking_after_clear = pipeline.process_frame(frame=FRAME)  # "tracking" again
    assert tracking_after_clear.vitals["HR"]["status"] == "OK"


def test_alarm_banner_populated_on_full_frame():
    boxes = _fixture1_boxes() + [RawOCRBox("** Tperi", 0.90, (294, 33, 394, 65))]
    engine = FakeEngine(boxes)
    pipeline = VitalsPipeline(engine=engine, screen_tracking_enabled=True, vocabulary=VOCAB, expected_vitals=VITALS)
    result = pipeline.process_frame(frame=FRAME)
    assert any(b.vital == "Tperi" for b in result.alarm_banners)


def test_pipeline_triggers_screen_state_classification_after_persistent_loss():
    # Persistent loss is checked on TWO paths (see pipeline.py's
    # _maybe_lock_reference docstring): a verify-quorum failure (Faz B
    # dropping TRACKING->COLD) counts as cycle 1, and then - since a screen
    # with genuinely no readable vitals (e.g. a real menu) never reaches
    # handle_verify_frame's own branch again without first relocking -
    # remaining stuck COLD for another verify_interval_sec counts as
    # cycle 2 via the cold-mode check.
    #
    # A SEPARATE, one-shot "prime" trigger (handle_verify_frame's own
    # comment) also fires unconditionally on the very first VERIFY cycle
    # of any run, independent of the loss counter - a stable video would
    # otherwise never exercise this path at all. Cycle 1 below is that
    # same first VERIFY call, so it now ALSO primes (1 call already);
    # cycle 2 then adds the genuine loss-triggered call (2nd call).
    calls = []

    def fake_llm(system_prompt, user_prompt):
        calls.append(user_prompt)
        return "SETTINGS_MENU"

    engine = FakeEngine(_hr_boxes())
    pipeline = VitalsPipeline(
        engine=engine, screen_tracking_enabled=True, vocabulary=VOCAB, expected_vitals=VITALS, llm_call=fake_llm,
    )
    pipeline.tracker_state.reference_lock_frames = 1
    pipeline.tracker_state.reference_loss_tracker.persistent_loss_cycles = 2
    pipeline.process_frame(frame=FRAME)  # locks on HR

    engine._boxes = []  # nothing readable from here on - a menu-like screen
    pipeline.tracker_state.last_check_time = time.time() - 999.0
    pipeline.process_frame(frame=FRAME)  # verify fails -> cycle 1, drops to COLD
    assert pipeline.screen_state_thread is not None  # primed by the first-ever VERIFY
    pipeline.screen_state_thread.join(timeout=5.0)
    assert len(calls) == 1

    pipeline.tracker_state.last_check_time = time.time() - 999.0
    pipeline.process_frame(frame=FRAME)  # still COLD after another interval -> cycle 2

    assert pipeline.screen_state_thread is not None
    pipeline.screen_state_thread.join(timeout=5.0)
    assert pipeline.screen_mode_hint == "SETTINGS_MENU"
    assert len(calls) == 2  # prime (cycle 1) + genuine persistent-loss trigger (cycle 2)


def test_pipeline_persistent_loss_cycles_constructor_arg_overrides_default():
    # main.py's --persistent-loss-cycles wires through here - lets a caller
    # lower the ~15s real-world threshold for testing without reaching into
    # tracker_state after construction (existing tests above do that, but a
    # CLI user can't).
    engine = FakeEngine(_hr_boxes())
    pipeline = VitalsPipeline(
        engine=engine, screen_tracking_enabled=True, vocabulary=VOCAB, expected_vitals=VITALS,
        persistent_loss_cycles=1,
    )
    assert pipeline.tracker_state.reference_loss_tracker.persistent_loss_cycles == 1


def test_pipeline_does_not_trigger_screen_state_classification_before_threshold():
    # The genuine persistent-loss mechanism must still respect its own
    # threshold ON TOP OF the guaranteed one-shot prime (handle_verify_
    # frame's first call always primes once - see the test above) - i.e.
    # a second call, still below threshold, must not add a SECOND llm_call.
    calls = []

    def fake_llm(system_prompt, user_prompt):
        calls.append(user_prompt)
        return "SETTINGS_MENU"

    engine = FakeEngine(_hr_boxes())
    pipeline = VitalsPipeline(
        engine=engine, screen_tracking_enabled=True, vocabulary=VOCAB, expected_vitals=VITALS,
        llm_call=fake_llm,
    )
    pipeline.tracker_state.reference_lock_frames = 1
    pipeline.tracker_state.reference_loss_tracker.persistent_loss_cycles = 3
    pipeline.process_frame(frame=FRAME)  # locks on HR

    engine._boxes = []
    pipeline.tracker_state.last_check_time = time.time() - 999.0
    pipeline.process_frame(frame=FRAME)  # first-ever VERIFY -> primes once (cycle 1 of 3)

    assert pipeline.screen_state_thread is not None
    pipeline.screen_state_thread.join(timeout=5.0)
    assert len(calls) == 1
    assert pipeline.screen_mode_hint == "SETTINGS_MENU"

    pipeline.tracker_state.last_check_time = time.time() - 999.0
    pipeline.process_frame(frame=FRAME)  # cycle 2 of 3 - still below the loss threshold

    assert len(calls) == 1  # no additional call: already primed, and loss threshold not reached


def test_pipeline_primes_an_image_based_llm_call_with_the_current_frame():
    # core/vlm_engine.py's FlorenceVlmEngine (unlike TransformersLlmEngine)
    # exposes set_frame - _maybe_trigger_screen_state_classification detects
    # it via hasattr and must call it with a COPY of the current frame
    # before the fire-and-forget classify_screen_state call (see that
    # method's own docstring for why: the video loop may reuse/overwrite
    # its frame buffer before the background thread ever calls llm_call).
    class FakeVlmCall:
        def __init__(self):
            self.frames_seen = []

        def set_frame(self, frame):
            self.frames_seen.append(frame)

        def __call__(self, system_prompt, user_prompt):
            return "NORMAL_MONITORING"

    fake_vlm = FakeVlmCall()
    engine = FakeEngine(_hr_boxes())
    pipeline = VitalsPipeline(
        engine=engine, screen_tracking_enabled=True, vocabulary=VOCAB, expected_vitals=VITALS,
        llm_call=fake_vlm,
    )
    pipeline.tracker_state.reference_lock_frames = 1
    pipeline.process_frame(frame=FRAME)  # locks on HR
    pipeline.tracker_state.last_check_time = time.time() - 999.0
    pipeline.process_frame(frame=FRAME)  # first-ever VERIFY -> primes once

    assert pipeline.screen_state_thread is not None
    pipeline.screen_state_thread.join(timeout=5.0)
    assert len(fake_vlm.frames_seen) == 1
    assert fake_vlm.frames_seen[0].shape == FRAME.shape
    assert fake_vlm.frames_seen[0] is not FRAME  # copied, not the caller's own array


def test_pipeline_does_not_trigger_screen_state_classification_without_llm_call():
    engine = FakeEngine(_hr_boxes())
    pipeline = VitalsPipeline(
        engine=engine, screen_tracking_enabled=True, vocabulary=VOCAB, expected_vitals=VITALS,
    )  # no llm_call given - feature stays off, no crash
    pipeline.tracker_state.reference_lock_frames = 1
    pipeline.tracker_state.reference_loss_tracker.persistent_loss_cycles = 1
    pipeline.process_frame(frame=FRAME)  # locks on HR

    engine._boxes = []
    pipeline.tracker_state.last_check_time = time.time() - 999.0
    pipeline.process_frame(frame=FRAME)  # crosses threshold, but no llm_call configured

    assert pipeline.screen_state_thread is None
    assert pipeline.screen_mode_hint is None


def test_tracking_frame_has_no_alarm_banners_or_screen_change():
    # classify_frame doesn't run at all on a tracking-kind frame (Faz B's
    # whole point) - these fields must stay at their defaults, not carry
    # over stale data from the locking frame.
    engine = FakeEngine(_fixture1_boxes())
    pipeline = VitalsPipeline(engine=engine, screen_tracking_enabled=True, vocabulary=VOCAB, expected_vitals=VITALS)
    pipeline.tracker_state.reference_lock_frames = 1
    pipeline.process_frame(frame=FRAME)  # locks
    result = pipeline.process_frame(frame=FRAME)  # tracking-kind frame
    assert result.alarm_banners == []
    assert result.screen_change is None
