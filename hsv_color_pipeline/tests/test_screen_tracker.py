# -*- coding: utf-8 -*-
"""Stdlib unittest coverage for screen_tracker.py's pure logic (no pytest,
per CLAUDE.md - this repo has no test suite/CI). Run directly:
    python hsv_color_pipeline/tests/test_screen_tracker.py -v
"""
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "core"))

from screen_tracker import (
    LabelEntry,
    NbpEntry,
    ScreenReference,
    _pad_box_horizontally,
    match_label_to_expected,
    read_tracking_frame,
    similarity_ratio,
    try_build_reference,
    verify_reference,
)

EXPECTED_LABELS = ("HR", "Pulse", "SpO2", "NBP", "etCO2", "awRR", "Tperi")


class SimilarityRatioTests(unittest.TestCase):
    def test_identical_strings_are_1(self):
        self.assertEqual(similarity_ratio("SpO2", "SpO2"), 1.0)

    def test_single_char_typo_is_close_to_1(self):
        self.assertGreater(similarity_ratio("SpO7", "SpO2"), 0.7)

    def test_completely_different_is_low(self):
        self.assertLess(similarity_ratio("HR", "Tperi"), 0.5)

    def test_case_insensitive(self):
        self.assertEqual(similarity_ratio("spo2", "SpO2"), 1.0)

    def test_empty_strings_are_identical(self):
        self.assertEqual(similarity_ratio("", ""), 1.0)


class MatchLabelToExpectedTests(unittest.TestCase):
    def test_exact_match(self):
        self.assertEqual(match_label_to_expected("SpO2", EXPECTED_LABELS, 0.75), "SpO2")

    def test_ocr_typo_still_matches(self):
        self.assertEqual(match_label_to_expected("SP02", EXPECTED_LABELS, 0.6), "SpO2")

    def test_below_threshold_returns_none(self):
        self.assertIsNone(match_label_to_expected("xyz123", EXPECTED_LABELS, 0.9))

    def test_leading_noise_char(self):
        self.assertEqual(match_label_to_expected("-etCO2", EXPECTED_LABELS, 0.75), "etCO2")


def _box(x, y, w=20, h=10):
    return [[x, y], [x + w, y], [x + w, y + h], [x, y + h]]


def _padded_box(x, y, w=20, h=10):
    """Mirrors screen_tracker._pad_box_horizontally() applied to _box(x, y, w,
    h): each corner is pushed outward from the box's own center, along x
    only, by max(_VALUE_BOX_MIN_PADDING_PX, w * _VALUE_BOX_PADDING_RATIO).
    Used to assert try_build_reference()'s stored value/NBP boxes come back
    padded (finding 4), without hardcoding the padding formula in more than
    one place."""
    box = _box(x, y, w, h)
    cx = x + w / 2.0
    pad = max(15.0, w * 0.5)
    return [[px + pad if px >= cx else px - pad, py] for px, py in box]


class PadBoxHorizontallyTests(unittest.TestCase):
    def test_narrow_box_pads_by_the_floor_not_the_ratio(self):
        box = _box(0, 20, w=20, h=10)  # center x = 10; 20*0.5=10 < floor 15
        padded = _pad_box_horizontally(box)
        self.assertEqual(padded, [[-15, 20], [35, 20], [35, 30], [-15, 30]])

    def test_wide_box_pads_proportionally_to_its_own_width(self):
        box = _box(0, 20, w=50, h=10)  # center x = 25; 50*0.5=25 > floor 15
        padded = _pad_box_horizontally(box)
        self.assertEqual(padded, [[-25, 20], [75, 20], [75, 30], [-25, 30]])

    def test_y_is_left_untouched(self):
        box = _box(0, 20, w=20, h=10)
        padded = _pad_box_horizontally(box)
        self.assertEqual([y for _x, y in padded], [20, 20, 30, 30])


class TryBuildReferenceTests(unittest.TestCase):
    def _full_confident_boxes(self):
        return {
            0: (_box(0, 0), "HR", 0.9), 1: (_box(0, 20), "78", 0.9),
            2: (_box(50, 0), "Pulse", 0.9), 3: (_box(50, 20), "78", 0.9),
            4: (_box(100, 0), "SpO2", 0.9), 5: (_box(100, 20), "100", 0.9),
            6: (_box(150, 0), "etCO2", 0.9), 7: (_box(150, 20), "35", 0.9),
            8: (_box(200, 0), "awRR", 0.9), 9: (_box(200, 20), "16", 0.9),
            10: (_box(250, 0), "Tperi", 0.9), 11: (_box(250, 20), "98.7", 0.9),
            12: (_box(300, 0), "Sys.141/85", 0.9),
            13: (_box(300, 20), "(104)", 0.9),
        }

    def _full_confident_pairs(self):
        return [(0, 1), (2, 3), (4, 5), (6, 7), (8, 9), (10, 11)]

    def test_builds_reference_when_all_expected_labels_present(self):
        ref = try_build_reference(
            self._full_confident_boxes(), self._full_confident_pairs(),
            EXPECTED_LABELS, 0.75,
        )
        self.assertIsNotNone(ref)
        self.assertEqual(
            set(ref.labels.keys()),
            {"HR", "Pulse", "SpO2", "etCO2", "awRR", "Tperi"},
        )
        # value_box/sys_box/mean_box come back padded outward horizontally
        # (finding 4) - label_box does not, since only value-side content
        # changes width frame to frame.
        self.assertEqual(ref.labels["HR"].label_box, _box(0, 0))
        self.assertEqual(ref.labels["HR"].value_box, _padded_box(0, 20))
        self.assertEqual(ref.nbp.sys_box, _padded_box(300, 0))
        self.assertEqual(ref.nbp.mean_box, _padded_box(300, 20))

    def test_returns_none_when_a_label_is_missing(self):
        boxes = self._full_confident_boxes()
        pairs = [p for p in self._full_confident_pairs() if p != (8, 9)]
        del boxes[8]
        del boxes[9]
        ref = try_build_reference(boxes, pairs, EXPECTED_LABELS, 0.75)
        self.assertIsNone(ref)

    def test_returns_none_when_nbp_sys_box_missing(self):
        boxes = self._full_confident_boxes()
        del boxes[12]
        ref = try_build_reference(
            boxes, self._full_confident_pairs(), EXPECTED_LABELS, 0.75,
        )
        self.assertIsNone(ref)


class _FakePending:
    def __init__(self, dt_boxes, pairs):
        self.dt_boxes = dt_boxes
        self.pairs = pairs


class VerifyReferenceTests(unittest.TestCase):
    def _reference(self):
        return ScreenReference(labels={
            "HR": LabelEntry(label_box=_box(0, 0), value_box=_box(0, 20)),
            "Pulse": LabelEntry(label_box=_box(50, 0), value_box=_box(50, 20)),
            "SpO2": LabelEntry(label_box=_box(100, 0), value_box=_box(100, 20)),
        })

    def test_unchanged_when_all_labels_match_at_same_position(self):
        pending = _FakePending(
            dt_boxes={0: _box(0, 0), 1: _box(50, 0), 2: _box(100, 0)},
            pairs=[(0, 10), (1, 11), (2, 12)],
        )
        label_texts = {0: ("HR", 0.9), 1: ("Pulse", 0.9), 2: ("SpO2", 0.9)}
        self.assertTrue(verify_reference(
            self._reference(), pending, label_texts,
            0.75, 40.0, 0.7,
        ))

    def test_changed_when_most_labels_missing(self):
        pending = _FakePending(dt_boxes={0: _box(0, 0)}, pairs=[(0, 10)])
        label_texts = {0: ("HR", 0.9)}
        self.assertFalse(verify_reference(
            self._reference(), pending, label_texts,
            0.75, 40.0, 0.7,
        ))

    def test_changed_when_label_drifted_past_tolerance(self):
        pending = _FakePending(
            dt_boxes={0: _box(500, 500), 1: _box(50, 0), 2: _box(100, 0)},
            pairs=[(0, 10), (1, 11), (2, 12)],
        )
        label_texts = {0: ("HR", 0.9), 1: ("Pulse", 0.9), 2: ("SpO2", 0.9)}
        # Only 2/3 within tolerance = 0.667, below the 0.7 quorum.
        self.assertFalse(verify_reference(
            self._reference(), pending, label_texts,
            0.75, 40.0, 0.7,
        ))

    def test_tolerates_a_typo_in_one_label(self):
        pending = _FakePending(
            dt_boxes={0: _box(0, 0), 1: _box(50, 0), 2: _box(100, 0)},
            pairs=[(0, 10), (1, 11), (2, 12)],
        )
        label_texts = {0: ("HR", 0.9), 1: ("Pulse", 0.9), 2: ("SpO7", 0.9)}
        self.assertTrue(verify_reference(
            self._reference(), pending, label_texts,
            0.6, 40.0, 0.7,
        ))


class _FakeBackend:
    def __init__(self, responses):
        self.responses = responses  # {key: (text, confidence)}
        self.received_quads = None

    def recognize_value_rois(self, raw_image, quads):
        self.received_quads = quads
        return {key: value for key, value in self.responses.items() if key in quads}


class ReadTrackingFrameTests(unittest.TestCase):
    def test_reads_value_rois_and_builds_vitals(self):
        reference = ScreenReference(labels={
            "HR": LabelEntry(label_box=_box(0, 0), value_box=_box(0, 20)),
            "SpO2": LabelEntry(label_box=_box(50, 0), value_box=_box(50, 20)),
        })
        backend = _FakeBackend({"HR": ("78", 0.9), "SpO2": ("100", 0.85)})

        vitals, results = read_tracking_frame(backend, "fake-frame", reference)

        self.assertEqual(vitals, {"HR": "78", "SpO2": "100"})
        self.assertEqual(len(results), 2)
        self.assertIn((_box(0, 20), "78", 0.9, "tracking"), results)

    def test_missing_read_omits_that_label(self):
        reference = ScreenReference(labels={
            "HR": LabelEntry(label_box=_box(0, 0), value_box=_box(0, 20)),
            "SpO2": LabelEntry(label_box=_box(50, 0), value_box=_box(50, 20)),
        })
        backend = _FakeBackend({"HR": ("78", 0.9)})  # SpO2 below drop_score, omitted upstream

        vitals, _results = read_tracking_frame(backend, "fake-frame", reference)

        self.assertEqual(vitals, {"HR": "78"})

    def test_nbp_reading_assembled_from_sys_and_mean_boxes(self):
        reference = ScreenReference(
            labels={},
            nbp=NbpEntry(sys_box=_box(300, 0), mean_box=_box(300, 20)),
        )
        backend = _FakeBackend({
            "__nbp_sys__": ("Sys.141/85", 0.9),
            "__nbp_mean__": ("(104)", 0.9),
        })

        vitals, _results = read_tracking_frame(backend, "fake-frame", reference)

        self.assertEqual(vitals, {"NBP": "141/85 (104)"})

    def test_nbp_omitted_when_sys_box_not_tracked(self):
        reference = ScreenReference(labels={}, nbp=NbpEntry())
        backend = _FakeBackend({})

        vitals, results = read_tracking_frame(backend, "fake-frame", reference)

        self.assertEqual(vitals, {})
        self.assertEqual(results, [])

    def test_value_text_is_normalized_same_as_full_detect_path(self):
        # Mirrors roi_merge/text_cleanup.py's _normalize_value_text(): strips
        # a stray leading non-alphanumeric char and surrounding whitespace,
        # so a tracking-mode reading formats identically to a full-detect
        # reading of the same underlying text (finding 3).
        reference = ScreenReference(labels={
            "HR": LabelEntry(label_box=_box(0, 0), value_box=_box(0, 20)),
        })
        backend = _FakeBackend({"HR": (" -78 ", 0.9)})

        vitals, results = read_tracking_frame(backend, "fake-frame", reference)

        self.assertEqual(vitals, {"HR": "78"})
        self.assertEqual(results[0][1], "78")

    def test_nbp_reading_is_normalized(self):
        reference = ScreenReference(
            labels={},
            nbp=NbpEntry(sys_box=_box(300, 0), mean_box=_box(300, 20)),
        )
        backend = _FakeBackend({
            "__nbp_sys__": (" Sys.141/85", 0.9),
            "__nbp_mean__": ("(104)", 0.9),
        })

        vitals, _results = read_tracking_frame(backend, "fake-frame", reference)

        self.assertEqual(vitals, {"NBP": "141/85 (104)"})


if __name__ == "__main__":
    unittest.main()
