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


def test_screen_tracking_disabled_always_calls_full_detect():
    engine = FakeEngine(_fixture1_boxes())
    pipeline = VitalsPipeline(engine=engine, screen_tracking_enabled=False, vocabulary=VOCAB, expected_vitals=VITALS)
    for _ in range(5):
        pipeline.process_frame(frame=FRAME)
    assert pipeline.tracker_state is None
    assert engine.detect_calls == 5
    assert engine.recognize_calls == 5
    assert engine.recognize_rois_calls == 0
