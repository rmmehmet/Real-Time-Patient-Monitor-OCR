from roles import RawOCRBox
from role_classifier import classify_frame
from config.settings import load_vocabulary, load_expected_vitals

VOCAB = load_vocabulary()
VITALS = load_expected_vitals()
FRAME_WIDTH, FRAME_HEIGHT = 1280, 720


def test_classify_frame_marks_alarm_high_without_disturbing_the_value():
    boxes = [
        RawOCRBox("Tperi High", 0.90, (294, 33, 394, 65)),
        RawOCRBox("39.5", 0.98, (300, 70, 360, 100)),
    ]
    result = classify_frame(boxes, FRAME_WIDTH, FRAME_HEIGHT, vocabulary=VOCAB, expected_vitals=VITALS)
    assert result.vitals["Tperi"]["status"] == "ALARM_HIGH"
    assert result.vitals["Tperi"]["value"] == "39.5"


def test_classify_frame_marks_alarm_low_split_boxes():
    boxes = [
        RawOCRBox("HR", 1.0, (865, 68, 907, 94)),
        RawOCRBox("Low", 0.9, (910, 68, 950, 94)),
        RawOCRBox("38", 1.0, (928, 102, 1061, 208)),
    ]
    result = classify_frame(boxes, FRAME_WIDTH, FRAME_HEIGHT, vocabulary=VOCAB, expected_vitals=VITALS)
    assert result.vitals["HR"]["status"] == "ALARM_LOW"
    assert result.vitals["HR"]["value"] == "38"


def test_classify_frame_normal_vitals_unaffected():
    boxes = [
        RawOCRBox("HR", 1.0, (865, 68, 907, 94)),
        RawOCRBox("83", 1.0, (928, 102, 1061, 208)),
    ]
    result = classify_frame(boxes, FRAME_WIDTH, FRAME_HEIGHT, vocabulary=VOCAB, expected_vitals=VITALS)
    assert result.vitals["HR"]["status"] == "OK"
    assert result.vitals["HR"]["value"] == "83"
