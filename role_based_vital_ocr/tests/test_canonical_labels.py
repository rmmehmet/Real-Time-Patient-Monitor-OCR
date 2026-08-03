from canonical_labels import normalize_label
from config.settings import load_expected_vitals

VITALS = load_expected_vitals()


def test_exact_canonical_names():
    for name in ["HR", "SpO2", "etCO2", "Pulse", "awRR", "Tperi", "NBP"]:
        assert normalize_label(name, VITALS) == name


def test_known_misspellings_fixture1():
    assert normalize_label("imCO2", VITALS) == "imCO2"


def test_known_misspellings_fixture2():
    assert normalize_label("Sp02", VITALS) == "SpO2"
    assert normalize_label("imc02", VITALS) == "imCO2"
    assert normalize_label("nN20", VITALS) == "nN2O"
    assert normalize_label("etNO", VITALS) == "etNO"
    assert normalize_label("etO2", VITALS) == "etO2"
    assert normalize_label("inO2", VITALS) == "inO2"
    assert normalize_label("C.O", VITALS) == "C.O"


def test_known_misspellings_fixture3():
    assert normalize_label("Sp02", VITALS) == "SpO2"
    assert normalize_label("RR", VITALS) == "awRR"
    assert normalize_label("MAP", VITALS) == "MAP"
    assert normalize_label("ABP", VITALS) == "ABP"


def test_unrelated_short_strings_not_forced():
    for text in ["A", "K", "AF", "ABR", "Iis."]:
        assert normalize_label(text, VITALS) is None, text


def test_etco2_variant_from_brief():
    # brief mentions etCO7 as a real-world OCR misread of etCO2 - not present
    # in any fixture JSON verbatim, but must still normalize correctly.
    assert normalize_label("etCO7", VITALS) == "etCO2"
    assert normalize_label("etc02", VITALS) == "etCO2"
