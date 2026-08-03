from geometry import box_center, box_area, distance, label_candidate_distance


def test_box_center():
    assert box_center((0, 0, 10, 20)) == (5.0, 10.0)


def test_box_area():
    assert box_area((0, 0, 10, 20)) == 200.0


def test_distance():
    assert distance((0, 0), (3, 4)) == 5.0


def test_label_candidate_distance_is_asymmetric():
    """Aday tarafi SOL-UST, label tarafi MERKEZ kullanilmali (merkez-merkez
    DEGIL) - fixture 1'in HR "83" kutusuyla olculmus rakamlar."""
    hr_label = (865, 68, 907, 94)
    hr_value = (928, 102, 1061, 208)
    assert round(label_candidate_distance(hr_value, hr_label), 1) == 47.0
    # merkez-merkez ayni cift icin cok daha buyuk cikar
    assert round(distance(box_center(hr_value), box_center(hr_label)), 1) == 131.3
    # ve asimetriktir: argumanlarin yeri degistirilirse ayni sonuc cikmaz
    assert label_candidate_distance(hr_label, hr_value) != label_candidate_distance(hr_value, hr_label)
