from roles import RawOCRBox
from pairing import pair_labels_to_values

# NOT: max_distance degerleri, pairing.py'nin geometry.label_candidate_distance
# (adayin SOL-USTU vs label'in MERKEZI) kullanmasina gore secildi. Eskiden
# merkez-merkez olculuyordu ve bu testler 256.0 gibi cok daha gevsek bir cap
# ile yaziliydi; ayni kutular icin yeni metrik ~30-47px uretiyor (gercek
# fixture'larda 0.014-0.037 x frame genisligi), bu yuzden 100.0 hem gecerli
# esleşmeleri kabul eden hem de uzak adayi reddeden anlamli bir cap.


def test_simple_one_to_one():
    hr = RawOCRBox("HR", 1.0, (865, 68, 907, 94))
    spo2 = RawOCRBox("SpO2", 1.0, (863, 202, 936, 232))
    hr_value = RawOCRBox("83", 1.0, (928, 102, 1061, 208))
    spo2_value = RawOCRBox("99", 1.0, (929, 238, 1061, 339))
    result, unmatched = pair_labels_to_values(
        {"HR": hr, "SpO2": spo2},
        {"HR": [hr_value], "SpO2": [spo2_value]},
        max_distance=100.0,
    )
    assert result == {"HR": hr_value, "SpO2": spo2_value}
    assert unmatched == []


def test_no_candidate_is_unmatched():
    hr = RawOCRBox("HR", 1.0, (865, 68, 907, 94))
    result, unmatched = pair_labels_to_values({"HR": hr}, {"HR": []}, max_distance=100.0)
    assert result == {}
    assert unmatched == ["HR"]


def test_multiple_value_candidates_picks_nearest():
    hr = RawOCRBox("HR", 1.0, (865, 68, 907, 94))
    far_value = RawOCRBox("999", 1.0, (2000, 2000, 2050, 2050))
    near_value = RawOCRBox("83", 1.0, (928, 102, 1061, 208))
    result, unmatched = pair_labels_to_values(
        {"HR": hr}, {"HR": [far_value, near_value]}, max_distance=100.0,
    )
    assert result == {"HR": near_value}
    assert unmatched == []


def test_max_distance_rejects_far_candidate():
    hr = RawOCRBox("HR", 1.0, (865, 68, 907, 94))
    far_value = RawOCRBox("999", 1.0, (2000, 2000, 2050, 2050))
    result, unmatched = pair_labels_to_values({"HR": hr}, {"HR": [far_value]}, max_distance=100.0)
    assert result == {}
    assert unmatched == ["HR"]


def test_value_box_not_shared_across_labels():
    hr = RawOCRBox("HR", 1.0, (0, 0, 10, 10))
    pulse = RawOCRBox("Pulse", 1.0, (5, 0, 15, 10))  # very close to HR
    shared_candidate = RawOCRBox("80", 1.0, (2, 2, 12, 12))
    result, unmatched = pair_labels_to_values(
        {"HR": hr, "Pulse": pulse},
        {"HR": [shared_candidate], "Pulse": [shared_candidate]},
        max_distance=100.0,
    )
    assert len(result) == 1
    assert list(result.values())[0] is shared_candidate
    assert len(unmatched) == 1


def test_multiple_candidates_use_asymmetric_metric_not_center_to_center():
    """Ayni cluster'da iki VITAL_VALUE adayi varsa, secim
    geometry.label_candidate_distance ile yapilmali. Burada tall_value
    (gercek deger kutusu) merkez-merkez olcumde daha UZAK gorunuyor
    (131.3px vs 128.6px) ama sol-ust vs merkez olcumde acik ara daha yakin
    (47.0px vs 109.9px) - merkez-merkez'e donen bir regresyon bu testi
    kirar."""
    hr = RawOCRBox("HR", 1.0, (865, 68, 907, 94))
    tall_value = RawOCRBox("83", 1.0, (928, 102, 1061, 208))
    lower_small_box = RawOCRBox("40", 1.0, (900, 190, 940, 220))
    result, unmatched = pair_labels_to_values(
        {"HR": hr}, {"HR": [lower_small_box, tall_value]}, max_distance=150.0,
    )
    assert result == {"HR": tall_value}
    assert unmatched == []
