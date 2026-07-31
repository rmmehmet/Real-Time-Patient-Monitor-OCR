from roles import RawOCRBox
from geometry_grouper import cluster_by_label, classify_cluster, is_numeric_text


def test_is_numeric_text():
    assert is_numeric_text("130") is True
    assert is_numeric_text("98.8") is True
    assert is_numeric_text("122/80") is False
    assert is_numeric_text("(94)") is False
    assert is_numeric_text("X") is False
    assert is_numeric_text("HR") is False


def test_cluster_by_label_fixture1_hr():
    hr_label = RawOCRBox("HR", 1.0, (865, 68, 907, 94))
    spo2_label = RawOCRBox("SpO2", 1.0, (863, 202, 936, 232))
    candidates = [
        RawOCRBox("130", 1.0, (877, 96, 917, 131)),
        RawOCRBox("83", 1.0, (928, 102, 1061, 208)),
        RawOCRBox("50", 1.0, (888, 123, 913, 147)),
        RawOCRBox("100", 1.0, (879, 234, 917, 259)),
    ]
    clusters = cluster_by_label({"HR": hr_label, "SpO2": spo2_label}, candidates, cluster_distance=192.0)
    hr_texts = sorted(b.text for b in clusters["HR"])
    assert hr_texts == ["130", "50", "83"]
    assert "100" not in [b.text for b in clusters["HR"]]


def test_classify_cluster_label_anchored_ratio_fixture1_hr():
    # HR label (865,68,907,94) -> area 42*26=1092. "83" area 14098 is
    # 12.9x the label - clears the 2.5x ratio easily. "130"/"50" (1400/600)
    # are 1.28x/0.55x - both well below it.
    candidates = [
        RawOCRBox("130", 1.0, (877, 96, 917, 131)),
        RawOCRBox("83", 1.0, (928, 102, 1061, 208)),
        RawOCRBox("50", 1.0, (888, 123, 913, 147)),
    ]
    values, limits = classify_cluster(candidates, label_area=1092.0, min_value_to_label_ratio=2.5)
    assert [b.text for b in values] == ["83"]
    assert sorted(b.text for b in limits) == ["130", "50"]


def test_classify_cluster_single_candidate_bypasses_ratio_check():
    # Real regression case: fixture 3's MAP label (862,422,896,434, area
    # 408) vs its value "90" (943,416,968,433, area 425) - ratio only
    # 1.04, far below 2.5. A single candidate must still become the value
    # unconditionally (no competing box means no ambiguity to resolve).
    candidates = [RawOCRBox("90", 1.0, (943, 416, 968, 433))]
    values, limits = classify_cluster(candidates, label_area=408.0, min_value_to_label_ratio=2.5)
    assert [b.text for b in values] == ["90"]
    assert limits == []


def test_classify_cluster_no_qualifying_candidate_returns_no_value():
    # The bug this fix targets: an NBP cluster left with ONLY its two alarm
    # limits ("160" area 1728, "90" area 1015 - ratio to each other only
    # 1.70, no internal jump) and no real value that frame. Neither is
    # anywhere near 2.5x a representative label area (~700) - nothing
    # should be force-promoted; both stay limits.
    candidates = [
        RawOCRBox("160", 1.0, (871, 267, 899, 283)),  # area 28*16=448... use real-ish values below
        RawOCRBox("90", 1.0, (876, 283, 899, 299)),
    ]
    values, limits = classify_cluster(candidates, label_area=700.0, min_value_to_label_ratio=2.5)
    assert values == []
    assert sorted(b.text for b in limits) == ["160", "90"]


def test_classify_cluster_skip_value_split_for_composites():
    candidates = [
        RawOCRBox("160", 1.0, (871, 267, 899, 283)),
        RawOCRBox("90", 1.0, (876, 283, 899, 299)),
    ]
    values, limits = classify_cluster(candidates, label_area=700.0, min_value_to_label_ratio=2.5, skip_value_split=True)
    assert values == []
    assert sorted(b.text for b in limits) == ["160", "90"]


def test_classify_cluster_empty_when_no_numeric_candidates():
    candidates = [RawOCRBox("X", 0.69, (1085, 159, 1116, 191))]
    values, limits = classify_cluster(candidates, label_area=1000.0, min_value_to_label_ratio=2.5)
    assert values == []
    assert limits == []
