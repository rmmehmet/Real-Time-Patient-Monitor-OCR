from roles import RawOCRBox
from role_classifier import classify_frame
from screen_tracker import (
    ScreenReference, ScreenTrackerState, try_build_reference,
    read_tracking_frame, extend_or_verify_reference,
    _growth_direction, _pad_bbox_directional, ReferenceLossTracker,
)
from tests.fixture_loader import load_fixture
from config.settings import load_vocabulary, load_expected_vitals

VOCAB = load_vocabulary()
VITALS = load_expected_vitals()


def _boxes_from_fixture(dump):
    return [RawOCRBox(b["text"], b["confidence"], tuple(b["bbox"])) for b in dump["boxes"]]


def _classify_fixture1():
    dump = load_fixture("sample_raw_ocr_dump.json")
    return classify_frame(_boxes_from_fixture(dump), dump["frame_width"], dump["frame_height"], VOCAB, VITALS)


class FakeEngine:
    """Stand-in for OCREngine.recognize_rois in tests - never touches
    PaddleOCR, just returns whatever the test wants for each quad name."""

    def __init__(self, responses):
        self._responses = responses  # {quad_name: (text, confidence)}

    def recognize_rois(self, frame, quads):
        return {name: self._responses[name] for name in quads if name in self._responses}


def test_try_build_reference_requires_consecutive_stable_frames():
    state = ScreenTrackerState(reference_lock_frames=3)
    result = _classify_fixture1()

    assert try_build_reference(result, state) is None  # frame 1
    assert state.consecutive_stable_frames == 1
    assert try_build_reference(result, state) is None  # frame 2
    assert state.consecutive_stable_frames == 2
    reference = try_build_reference(result, state)  # frame 3 - locks
    assert reference is not None
    assert state.consecutive_stable_frames == 3


def test_try_build_reference_tolerates_a_transient_empty_frame():
    """A single momentarily-empty frame (e.g. a total OCR miss) must NOT
    throw away progress already accumulated toward the lock - it was
    exactly this kind of per-frame noise that made the earlier
    exact-set-every-frame design fail to ever include most real vitals
    (see try_build_reference's docstring)."""
    state = ScreenTrackerState(reference_lock_frames=3)
    result = _classify_fixture1()

    try_build_reference(result, state)
    try_build_reference(result, state)
    assert state.consecutive_stable_frames == 2

    empty_result = classify_frame([], 1280, 720, VOCAB, VITALS)
    reference = try_build_reference(empty_result, state)  # contributes nothing new, doesn't reset either
    assert state.consecutive_stable_frames == 3
    assert reference is not None  # locks on frame 3 regardless of this frame being empty


def test_try_build_reference_accumulates_union_across_partial_frames():
    """The real bug this fixes: on real video, no single frame ever had
    every vital confidently read at once, but each vital DID individually
    appear across a handful of frames. The reference must end up covering
    the union, not just whichever subset one lucky frame happened to have.
    """
    hr = RawOCRBox("HR", 1.0, (865, 68, 907, 94))
    hr_value = RawOCRBox("83", 1.0, (928, 102, 1061, 208))
    spo2 = RawOCRBox("SpO2", 1.0, (863, 202, 936, 232))
    spo2_value = RawOCRBox("99", 1.0, (929, 238, 1061, 339))

    from role_classifier import FrameResult

    frame_with_only_hr = FrameResult(
        vitals={"HR": {"value": "83", "unit": None, "status": "OK", "raw_label": "HR"}},
        label_boxes={"HR": hr}, value_source_boxes={"HR": [hr_value]},
    )
    frame_with_only_spo2 = FrameResult(
        vitals={"SpO2": {"value": "99", "unit": None, "status": "OK", "raw_label": "SpO2"}},
        label_boxes={"SpO2": spo2}, value_source_boxes={"SpO2": [spo2_value]},
    )

    state = ScreenTrackerState(reference_lock_frames=3)
    assert try_build_reference(frame_with_only_hr, state) is None  # union={HR}, count=1
    assert try_build_reference(frame_with_only_spo2, state) is None  # union={HR,SpO2}, count=1 (grew, reset)
    assert try_build_reference(frame_with_only_spo2, state) is None  # union unchanged, count=2
    reference = try_build_reference(frame_with_only_hr, state)  # union unchanged, count=3 -> locks

    assert reference is not None
    assert set(reference.value_quads_by_label.keys()) == {"HR", "SpO2"}
    assert set(reference.label_boxes.keys()) == {"HR", "SpO2"}


def test_try_build_reference_reference_shape():
    state = ScreenTrackerState(reference_lock_frames=1)
    result = _classify_fixture1()
    reference = try_build_reference(result, state)

    assert reference is not None
    assert "HR" in reference.value_quads_by_label
    assert len(reference.value_quads_by_label["HR"]) == 1
    assert "HR#0" in reference.quads
    assert "HR" in reference.label_boxes  # fixture1 has a plain "HR" text box

    # NBP is anchored via the Sys. keyword fallback in fixture 1 - no plain
    # "NBP" label text exists, so it must have quads (value trackable) but
    # no label_boxes entry (nothing to re-verify by label text later).
    assert reference.value_quads_by_label["NBP"] == ["NBP#0", "NBP#1"]
    assert "NBP" not in reference.label_boxes


def test_read_tracking_frame_simple_vital():
    reference = ScreenReference(
        label_boxes={"HR": (865, 68, 907, 94)},
        value_quads_by_label={"HR": ["HR#0"]},
        quads={"HR#0": (900, 100, 1000, 200)},
        units={"HR": None},
    )
    engine = FakeEngine({"HR#0": ("84", 0.99)})
    vitals = read_tracking_frame(engine, frame=None, reference=reference)
    assert vitals == {"HR": {"value": "84", "unit": None, "status": "OK", "raw_label": "HR"}}


def test_read_tracking_frame_composite_vital():
    reference = ScreenReference(
        label_boxes={},
        value_quads_by_label={"NBP": ["NBP#0", "NBP#1"]},
        quads={"NBP#0": (0, 0, 10, 10), "NBP#1": (20, 0, 30, 10)},
        units={"NBP": None},
    )
    engine = FakeEngine({"NBP#0": ("122/80", 1.0), "NBP#1": ("(94)", 1.0)})
    vitals = read_tracking_frame(engine, frame=None, reference=reference)
    assert vitals["NBP"]["value"] == "122/80 (94)"


def test_read_tracking_frame_skips_vital_with_no_readable_quad():
    reference = ScreenReference(
        label_boxes={}, value_quads_by_label={"HR": ["HR#0"]}, quads={"HR#0": (0, 0, 10, 10)}, units={"HR": None},
    )
    engine = FakeEngine({})  # OCR failed to produce anything for this quad
    vitals = read_tracking_frame(engine, frame=None, reference=reference)
    assert vitals == {}


def test_extend_or_verify_reference_confirms_unchanged_layout():
    from role_classifier import FrameResult

    reference = ScreenReference(value_quads_by_label={"HR": ["HR#0"], "SpO2": ["SpO2#0"]})
    fresh_result = FrameResult(vitals={
        "HR": {"value": "84", "unit": None, "status": "OK", "raw_label": "HR"},
        "SpO2": {"value": "99", "unit": None, "status": "OK", "raw_label": "SpO2"},
    })
    new_reference, unchanged = extend_or_verify_reference(reference, fresh_result, quorum_ratio=0.7)
    assert unchanged is True
    assert new_reference is not None
    assert set(new_reference.value_quads_by_label.keys()) == {"HR", "SpO2"}


def test_extend_or_verify_reference_drops_below_quorum():
    from role_classifier import FrameResult

    reference = ScreenReference(value_quads_by_label={"HR": ["HR#0"], "SpO2": ["SpO2#0"]})
    fresh_result = FrameResult(vitals={
        "HR": {"value": None, "unit": None, "status": "UNKNOWN", "raw_label": "HR"},
        "SpO2": {"value": None, "unit": None, "status": "UNKNOWN", "raw_label": "SpO2"},
    })
    new_reference, unchanged = extend_or_verify_reference(reference, fresh_result, quorum_ratio=0.7)
    assert unchanged is False
    assert new_reference is None


def test_extend_or_verify_reference_grows_with_newly_appeared_vitals():
    """The real bug this fixes: a reference locked early (monitor still
    initializing) must pick up vitals that start appearing later, not stay
    frozen at whatever subset was visible when it first locked."""
    from role_classifier import FrameResult

    hr_label = RawOCRBox("HR", 1.0, (865, 68, 907, 94))
    hr_value = RawOCRBox("83", 1.0, (928, 102, 1061, 208))

    reference = ScreenReference(value_quads_by_label={"SpO2": ["SpO2#0"]}, quads={"SpO2#0": (0, 0, 10, 10)})
    fresh_result = FrameResult(
        vitals={
            "SpO2": {"value": "99", "unit": None, "status": "OK", "raw_label": "SpO2"},
            "HR": {"value": "83", "unit": None, "status": "OK", "raw_label": "HR"},  # newly appeared
        },
        label_boxes={"HR": hr_label},
        value_source_boxes={"HR": [hr_value]},
    )
    new_reference, unchanged = extend_or_verify_reference(reference, fresh_result, quorum_ratio=0.7)
    assert unchanged is True
    assert set(new_reference.value_quads_by_label.keys()) == {"SpO2", "HR"}
    assert "HR" in new_reference.label_boxes
    assert new_reference.quads["SpO2#0"] == (0, 0, 10, 10)  # already-tracked quad untouched


def test_extend_or_verify_reference_remembers_neighbor_across_verifies_even_if_one_verify_misses_it():
    """Regression test for the Pulse bleed ("124"->"124*") that survived
    the initial gap-cap fix: a single verify frame occasionally fails to
    detect a real nearby alarm-limit box (OCR noise), which must NOT erase
    a neighbor already learned on an earlier verify - see
    ScreenReference.neighbor_bboxes' own docstring and
    benchmark/diagnose_pulse.py."""
    from role_classifier import FrameResult

    pulse_label = RawOCRBox("Pulse", 1.0, (863, 202, 936, 232))
    pulse_value = RawOCRBox("124", 1.0, (929, 238, 1061, 338))  # height=100, grows right

    # First verify: the "*" neighbor 20px to the right WAS detected.
    reference = ScreenReference(
        value_quads_by_label={"Pulse": ["Pulse#0"]}, quads={"Pulse#0": (929, 238, 1061, 338)},
        neighbor_bboxes={},
    )
    first_result = FrameResult(
        vitals={"Pulse": {"value": "124", "unit": None, "status": "OK", "raw_label": "Pulse"}},
        label_boxes={"Pulse": pulse_label}, value_source_boxes={"Pulse": [pulse_value]},
        limit_source_boxes={"Pulse": [RawOCRBox("*", 1.0, (1081, 240, 1120, 330))]},
    )
    first_ref, unchanged = extend_or_verify_reference(reference, first_result, quorum_ratio=0.7)
    assert unchanged is True
    assert first_ref.quads["Pulse#0"][2] == 1061 + 10  # capped at half the 20px gap

    # Second verify: the SAME "*" is still there in reality, but THIS frame's
    # OCR simply failed to detect it (empty limit_source_boxes) - the fix
    # must still cap the pad using the neighbor remembered from the first verify.
    second_result = FrameResult(
        vitals={"Pulse": {"value": "125", "unit": None, "status": "OK", "raw_label": "Pulse"}},
        label_boxes={"Pulse": pulse_label}, value_source_boxes={"Pulse": [pulse_value]},
        limit_source_boxes={},
    )
    second_ref, unchanged = extend_or_verify_reference(first_ref, second_result, quorum_ratio=0.7)
    assert unchanged is True
    assert second_ref.quads["Pulse#0"][2] == 1061 + 10  # still capped, not the flat 50px ratio pad


def test_extend_or_verify_reference_no_tracked_labels_is_not_unchanged():
    from role_classifier import FrameResult

    reference = ScreenReference()
    new_reference, unchanged = extend_or_verify_reference(reference, FrameResult(), quorum_ratio=0.7)
    assert unchanged is False
    assert new_reference is None


def test_screen_tracker_state_transitions():
    state = ScreenTrackerState()
    mode, reference, _elapsed = state.snapshot()
    assert mode == "cold" and reference is None

    ref = ScreenReference()
    state.set_tracking(ref)
    mode, reference, _elapsed = state.snapshot()
    assert mode == "tracking" and reference is ref

    state.set_cold()
    mode, reference, _elapsed = state.snapshot()
    assert mode == "cold" and reference is None


def test_growth_direction_label_left_of_value_grows_right():
    label_bbox = (863, 202, 936, 232)  # "SpO2" label
    value_bbox = (929, 238, 1061, 339)  # value box to its right
    assert _growth_direction(value_bbox, label_bbox) == "right"


def test_growth_direction_label_right_of_value_grows_left():
    label_bbox = (1000, 202, 1073, 232)  # label now to the RIGHT of the value
    value_bbox = (863, 238, 995, 339)
    assert _growth_direction(value_bbox, label_bbox) == "left"


def test_growth_direction_no_label_is_none():
    assert _growth_direction((863, 238, 995, 339), None) is None


def test_pad_bbox_directional_pads_only_the_growth_side():
    value_bbox = (929, 238, 1061, 338)  # height=100
    label_bbox = (863, 202, 936, 232)  # left of value -> grows right

    x1, y1, x2, y2 = _pad_bbox_directional(value_bbox, label_bbox)
    assert (x1, y1) == (929, 238)  # label-facing (left) side untouched
    assert x2 == 1061 + 50  # away-from-label (right) side grew by 0.5 * height
    assert y2 == 338


def test_pad_bbox_directional_no_label_applies_no_padding():
    value_bbox = (929, 238, 1061, 338)
    assert _pad_bbox_directional(value_bbox, None) == value_bbox


def test_pad_bbox_directional_caps_growth_at_a_close_real_neighbor():
    """Regression test for the awRR/Pulse bleed ("16"->"16*", "122"->"122*")
    introduced by an earlier version of this padding that used a flat
    height-ratio with no awareness of real neighboring text - see this
    module's own padding-history comment. A neighbor only 20px away must
    cap the pad well below the flat ratio, not get swallowed by it."""
    value_bbox = (929, 238, 1061, 338)  # height=100, flat ratio would want 50px
    label_bbox = (863, 202, 936, 232)  # grows right
    close_neighbor = (1081, 240, 1120, 330)  # only 20px to the right, vertically overlapping

    x1, y1, x2, y2 = _pad_bbox_directional(value_bbox, label_bbox, [close_neighbor])
    assert (x1, y1) == (929, 238)
    assert x2 == 1061 + 10  # capped at half the real 20px gap, not the flat 50px ratio pad
    assert y2 == 338


def test_pad_bbox_directional_ignores_neighbor_with_no_vertical_overlap():
    """A box far above/below (e.g. a different row's label) must not
    constrain this value's own growth room even if it's close on the X
    axis - only vertically-overlapping neighbors are real obstacles."""
    value_bbox = (929, 238, 1061, 338)
    label_bbox = (863, 202, 936, 232)
    unrelated_row = (1070, 0, 1100, 50)  # far above, no vertical overlap

    x1, y1, x2, y2 = _pad_bbox_directional(value_bbox, label_bbox, [unrelated_row])
    assert x2 == 1061 + 50  # full flat-ratio pad applies, neighbor doesn't count


def test_try_build_reference_pads_value_box_away_from_its_label():
    """Regression test for the tracking-mode SpO2 accuracy collapse
    (%99.7 -> %80.8, see README's Faz B section / benchmark/diagnose_spo2.py):
    a value box locked while displaying a 2-digit reading must have room to
    grow on the side facing away from its own label, so a later 3-digit
    reading doesn't get clipped before the next VERIFY re-measures it."""
    hr_label = RawOCRBox("HR", 1.0, (865, 68, 907, 94))
    hr_value = RawOCRBox("83", 1.0, (928, 102, 1061, 202))  # height=100, label to its left

    from role_classifier import FrameResult

    frame_result = FrameResult(
        vitals={"HR": {"value": "83", "unit": None, "status": "OK", "raw_label": "HR"}},
        label_boxes={"HR": hr_label}, value_source_boxes={"HR": [hr_value]},
    )
    state = ScreenTrackerState(reference_lock_frames=1)
    reference = try_build_reference(frame_result, state)

    assert reference is not None
    x1, y1, x2, y2 = reference.quads["HR#0"]
    assert (x1, y1) == (928, 102)  # label-facing side untouched
    assert x2 == 1061 + 50  # grew away from the label by 0.5 * height
    assert y2 == 202


def test_screen_tracker_state_starts_with_no_known_layout():
    state = ScreenTrackerState()
    assert state.last_known_layout is None


def test_screen_tracker_state_last_known_layout_survives_set_cold():
    from roles import ScreenLayout

    state = ScreenTrackerState()
    layout = ScreenLayout(vitals=frozenset({"HR"}), paused=False)
    state.last_known_layout = layout
    state.set_cold()
    assert state.last_known_layout is layout  # NOT reset - see this field's own comment


def test_screen_tracker_state_last_known_layout_survives_set_tracking():
    from roles import ScreenLayout

    state = ScreenTrackerState()
    layout = ScreenLayout(vitals=frozenset({"HR"}), paused=False)
    state.last_known_layout = layout
    state.set_tracking(ScreenReference())
    assert state.last_known_layout is layout


def test_reference_loss_tracker_does_not_trigger_below_threshold():
    tracker = ReferenceLossTracker(persistent_loss_cycles=3)
    assert tracker.on_verify_failed() is False
    assert tracker.on_verify_failed() is False


def test_reference_loss_tracker_triggers_at_threshold():
    tracker = ReferenceLossTracker(persistent_loss_cycles=3)
    tracker.on_verify_failed()
    tracker.on_verify_failed()
    assert tracker.on_verify_failed() is True


def test_reference_loss_tracker_keeps_triggering_past_threshold():
    tracker = ReferenceLossTracker(persistent_loss_cycles=1)
    assert tracker.on_verify_failed() is True
    assert tracker.on_verify_failed() is True  # still persistent, still True


def test_reference_loss_tracker_reset_by_rebuild():
    tracker = ReferenceLossTracker(persistent_loss_cycles=2)
    tracker.on_verify_failed()
    tracker.on_reference_rebuilt()
    assert tracker.on_verify_failed() is False  # counter restarted from 0


def test_screen_tracker_state_owns_a_reference_loss_tracker():
    state = ScreenTrackerState()
    assert isinstance(state.reference_loss_tracker, ReferenceLossTracker)


def test_screen_tracker_state_set_tracking_resets_the_loss_tracker():
    state = ScreenTrackerState()
    state.reference_loss_tracker.on_verify_failed()
    state.reference_loss_tracker.on_verify_failed()
    state.set_tracking(ScreenReference())
    assert state.reference_loss_tracker.on_verify_failed() is False  # restarted from 0
