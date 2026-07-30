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


def test_classify_cluster_big_jump():
    candidates = [
        RawOCRBox("130", 1.0, (877, 96, 917, 131)),   # area 1400
        RawOCRBox("83", 1.0, (928, 102, 1061, 208)),   # area 14098
        RawOCRBox("50", 1.0, (888, 123, 913, 147)),    # area 600
    ]
    values, limits = classify_cluster(candidates, value_area_jump_ratio=3.0)
    assert [b.text for b in values] == ["83"]
    assert sorted(b.text for b in limits) == ["130", "50"]


def test_classify_cluster_single_candidate_is_value():
    candidates = [RawOCRBox("13", 1.0, (931, 598, 959, 619))]
    values, limits = classify_cluster(candidates, value_area_jump_ratio=3.0)
    assert [b.text for b in values] == ["13"]
    assert limits == []


def test_classify_cluster_skip_value_split_for_composites():
    candidates = [
        RawOCRBox("160", 1.0, (871, 267, 899, 283)),
        RawOCRBox("90", 1.0, (876, 283, 899, 299)),
    ]
    values, limits = classify_cluster(candidates, value_area_jump_ratio=3.0, skip_value_split=True)
    assert values == []
    assert sorted(b.text for b in limits) == ["160", "90"]
