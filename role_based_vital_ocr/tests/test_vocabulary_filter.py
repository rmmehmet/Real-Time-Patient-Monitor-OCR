from tests.fixture_loader import load_fixture
from vocabulary_filter import classify_vocabulary, is_bp_keyword
from roles import Role
from config.settings import load_vocabulary

VOCAB = load_vocabulary()


def test_chrome_buttons_matched():
    for text in ["Silence", "Pause", "Start", "Stop", "Alarms", "Graph", "Main", "Trends", "Setup", "Screen"]:
        assert classify_vocabulary(text, VOCAB) == Role.CHROME, text


def test_waveform_channel_labels_are_chrome():
    for text in ["Pleth", "CO2", "3wave"]:
        assert classify_vocabulary(text, VOCAB) == Role.CHROME, text


def test_patient_info_words_are_header():
    for text in ["Adult", "Healthy Patient"]:
        assert classify_vocabulary(text, VOCAB) == Role.HEADER, text


def test_vital_labels_not_matched():
    for text in ["HR", "SpO2", "etCO2", "Pulse", "awRR", "Tperi", "imCO2"]:
        assert classify_vocabulary(text, VOCAB) is None, text


def test_numeric_values_not_matched():
    for text in ["130", "83", "50", "16", "101.0"]:
        assert classify_vocabulary(text, VOCAB) is None, text


def test_bp_keyword():
    assert is_bp_keyword("Sys.", VOCAB) is True
    assert is_bp_keyword("Dia", VOCAB) is True
    assert is_bp_keyword("HR", VOCAB) is False


def test_fixture1_all_chrome_and_header_words_recognized():
    dump = load_fixture("sample_raw_ocr_dump.json")
    expected_chrome = {
        "Silence", "Pause", "Start", "Graph", "Main", "Alarms", "Stop",
        "Trends", "Setup", "Screen", "Pleth", "CO2", "3wave",
    }
    expected_header = {"Healthy Patient", "Adult"}
    found_chrome = {b["text"] for b in dump["boxes"] if classify_vocabulary(b["text"], VOCAB) == Role.CHROME}
    found_header = {b["text"] for b in dump["boxes"] if classify_vocabulary(b["text"], VOCAB) == Role.HEADER}
    assert expected_chrome.issubset(found_chrome)
    assert expected_header.issubset(found_header)
