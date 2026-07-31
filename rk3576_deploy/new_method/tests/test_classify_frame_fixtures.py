from roles import RawOCRBox
from role_classifier import classify_frame
from tests.fixture_loader import load_fixture, load_multi_frame_fixture
from config.settings import load_vocabulary, load_expected_vitals

VOCAB = load_vocabulary()
VITALS = load_expected_vitals()


def _boxes_from_fixture(dump: dict):
    return [RawOCRBox(b["text"], b["confidence"], tuple(b["bbox"])) for b in dump["boxes"]]


def test_fixture1_chrome_and_header():
    dump = load_fixture("sample_raw_ocr_dump.json")
    result = classify_frame(_boxes_from_fixture(dump), dump["frame_width"], dump["frame_height"], VOCAB, VITALS)
    expected_chrome = {
        "Silence", "Pause", "Start", "Graph", "Main", "Alarms", "Stop",
        "Trends", "Setup", "Screen", "Pleth", "CO2", "3wave",
    }
    expected_header = {"Healthy Patient", "Adult", "3/28/2019 07:50AM", "NBP Auto 1 min 07:49 AM"}
    assert expected_chrome.issubset(set(result.chrome))
    assert expected_header.issubset(set(result.header))


def test_fixture1_vital_values_and_nbp():
    dump = load_fixture("sample_raw_ocr_dump.json")
    result = classify_frame(_boxes_from_fixture(dump), dump["frame_width"], dump["frame_height"], VOCAB, VITALS)
    expected_values = {
        "HR": "83", "SpO2": "99", "etCO2": "35", "Pulse": "83",
        "awRR": "16", "Tperi": "98.8",
    }
    for label, value in expected_values.items():
        assert result.vitals[label]["value"] == value, label
        assert result.vitals[label]["status"] == "OK"
    assert result.vitals["NBP"]["value"] == "122/80 (94)"


def test_fixture1_unknowns_not_misassigned():
    dump = load_fixture("sample_raw_ocr_dump.json")
    result = classify_frame(_boxes_from_fixture(dump), dump["frame_width"], dump["frame_height"], VOCAB, VITALS)
    all_values = {v["value"] for v in result.vitals.values()}
    for stray in ["A", "K", "50", "25", "90", "160"]:
        # all_values EXACT deger stringlerini tutar; NBP composite'i
        # "122/80 (94)" olarak gecer, yani "80"/"94" alt-dizgileri burada
        # ayri bir deger olarak gorunmez - dolayisiyla duz bir kontrol yeter.
        assert stray not in all_values
    unknown_texts = {b.text for b in result.unknown}
    assert "A" in unknown_texts
    assert "K" in unknown_texts


def test_fixture2_generalization():
    dump = load_fixture("sample_raw_ocr_dump_2.json")
    result = classify_frame(_boxes_from_fixture(dump), dump["frame_width"], dump["frame_height"], VOCAB, VITALS)

    assert result.vitals["HR"]["value"] == "79"
    assert result.vitals["Pulse"]["value"] == "79"
    assert result.vitals["SpO2"]["value"] == "97"
    assert result.vitals["Tperi"]["status"] == "NO_SIGNAL"
    assert result.vitals["Tperi"]["value"] is None
    assert result.vitals["ABP"]["value"] == "125/84 (98)"
    assert result.vitals["PAP"]["value"] == "24/10 (14)"
    assert result.vitals["etCO2"]["value"] == "35"
    assert result.vitals["awRR"]["value"] == "11"
    assert result.vitals["NBP"]["status"] == "NO_CUFF"

    for stray in ["ABR", "AF"]:
        assert stray not in {v.get("raw_label") for v in result.vitals.values()}


def test_fixture2_brand_specific_buttons_recognized():
    dump = load_fixture("sample_raw_ocr_dump_2.json")
    result = classify_frame(_boxes_from_fixture(dump), dump["frame_width"], dump["frame_height"], VOCAB, VITALS)
    for chrome_word in ["Zero", "Cardiac", "Wedge", "Manual"]:
        assert chrome_word in result.chrome


def test_fixture3_three_frames_same_labels_different_values():
    dump = load_multi_frame_fixture("sample_raw_ocr_dump_3.json")
    label_sets = []
    values_over_time = []
    for frame in dump["frames"]:
        boxes = _boxes_from_fixture(frame)
        result = classify_frame(boxes, dump["frame_width"], dump["frame_height"], VOCAB, VITALS)
        label_sets.append(frozenset(result.vitals.keys()))
        values_over_time.append({k: v["value"] for k, v in result.vitals.items()})

    assert label_sets[0] == label_sets[1] == label_sets[2]
    assert values_over_time[0]["ABP"] == "115/81"
    assert values_over_time[1]["ABP"] == "114/80"
    assert values_over_time[2]["ABP"] == "115/80"
    assert values_over_time[0]["SpO2"] == "99"
    assert values_over_time[2]["SpO2"] == "100"
    assert values_over_time[2]["MAP"] == "06"  # OCR's own misread - classify_frame
    # must not crash and must not silently invent "90" here


def test_fixture3_unit_attachment():
    dump = load_multi_frame_fixture("sample_raw_ocr_dump_3.json")
    boxes = _boxes_from_fixture(dump["frames"][0])
    result = classify_frame(boxes, dump["frame_width"], dump["frame_height"], VOCAB, VITALS)
    assert result.vitals["etCO2"]["value"] == "5.2"
    assert result.vitals["etCO2"]["unit"] == "kPa"


def test_fixture1_etco2_has_no_unit():
    dump = load_fixture("sample_raw_ocr_dump.json")
    result = classify_frame(_boxes_from_fixture(dump), dump["frame_width"], dump["frame_height"], VOCAB, VITALS)
    assert result.vitals["etCO2"]["unit"] is None


def test_duplicate_label_candidate_prefers_box_with_numeric_neighbors():
    # Regression for the real-video "Tperi" bug: a top-of-screen alarm
    # banner ("** Tperi") also normalizes to the canonical name "Tperi" and,
    # read BEFORE the real label this frame, used to win the label slot
    # outright under old first-seen-wins logic - stealing it from the real
    # label (whose own value/limits then fell to `unknown`, reporting
    # value=None every time this happened). The banner has zero numeric
    # neighbors; the real label has three (value + 2 limits) - the fix must
    # pick the real label regardless of OCR read order.
    banner = RawOCRBox("** Tperi", 0.90, (294, 33, 394, 65))  # far away, alone
    real_label = RawOCRBox("Tperi", 1.00, (1083, 467, 1157, 500))
    real_value = RawOCRBox("98.8", 1.00, (1144, 507, 1279, 605))
    high_limit = RawOCRBox("101.0", 1.00, (1079, 500, 1135, 529))
    low_limit = RawOCRBox("79.0", 1.00, (1092, 525, 1132, 551))
    boxes = [banner, real_value, high_limit, real_label, low_limit]  # banner listed BEFORE real_label on purpose

    result = classify_frame(boxes, 1280, 720, VOCAB, VITALS)

    assert result.vitals["Tperi"]["raw_label"] == "Tperi"
    assert result.vitals["Tperi"]["value"] == "98.8"
    assert result.vitals["Tperi"]["status"] == "OK"


def test_fixture1_tracking_boxes_exposed_for_ok_vitals():
    # Faz B (screen_tracker.py) reads these to build a reference - simple
    # vitals expose exactly their value_box; NBP (no literal label here,
    # anchored via the Sys. keyword fallback) exposes ratio+mean but no
    # label_box; a vital with no confident value contributes nothing.
    dump = load_fixture("sample_raw_ocr_dump.json")
    result = classify_frame(_boxes_from_fixture(dump), dump["frame_width"], dump["frame_height"], VOCAB, VITALS)

    assert result.label_boxes["HR"].text == "HR"
    assert [b.text for b in result.value_source_boxes["HR"]] == ["83"]

    assert "NBP" not in result.label_boxes  # no plain "NBP" text in this fixture
    assert [b.text for b in result.value_source_boxes["NBP"]] == ["122/80", "(94)"]

    assert "imCO2" not in result.value_source_boxes  # label present, no confident value
