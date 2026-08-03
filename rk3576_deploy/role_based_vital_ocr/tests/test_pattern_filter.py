from roles import RawOCRBox
from pattern_filter import (
    classify_header_pattern, is_ratio_box, is_mean_box, is_id_code,
    has_no_cuff_indicator, build_bp_composites, is_placeholder_text,
    extract_ratio_text, detect_alarm_severity,
)
from config.settings import load_vocabulary, load_expected_vitals

VOCAB = load_vocabulary()
EXPECTED_VITALS = load_expected_vitals()


def test_is_placeholder_text():
    for text in ["--", "---", "..", "N/A", "n/a", "NA"]:
        assert is_placeholder_text(text) is True, text
    for text in ["83", "HR", "X", "-", "."]:
        assert is_placeholder_text(text) is False, text


def test_datetime_header():
    assert classify_header_pattern("3/28/2019 07:50AM") is True


def test_nbp_auto_header():
    assert classify_header_pattern("NBP Auto 1 min 07:49 AM") is True


def test_time_only_header():
    assert classify_header_pattern("04:43PM") is True


def test_non_header_text():
    assert classify_header_pattern("HR") is False
    assert classify_header_pattern("130") is False


def test_id_code():
    assert is_id_code("76U92") is True
    assert is_id_code("HR") is False       # pure alpha, no digit
    assert is_id_code("130") is False      # pure digit, no letter
    assert is_id_code("SpO2") is True      # NOTE: only ever called on
    # leftover text AFTER vital-label matching already ran (see Task 10) -
    # this function alone can't tell "SpO2" apart from a real ID code.


def test_ratio_and_mean_boxes():
    assert is_ratio_box("122/80") is True
    assert is_ratio_box("HR") is False
    assert is_mean_box("(94)") is True
    assert is_mean_box("94") is False


def test_ratio_box_accepts_merged_keyword_prefix():
    """Regression test: the RK3576/RKNN port's detector merges the "Sys."
    keyword and the ratio into ONE box's text ("sys.122/80") instead of two
    separate boxes like PaddleOCR (PC) produces - is_ratio_box must accept
    this too, or NBP never forms a composite at all (confirmed missing on
    real board output: vitals had no "NBP" key whatsoever)."""
    assert is_ratio_box("sys.122/80") is True
    assert is_ratio_box("Sys.122/80") is True
    assert is_ratio_box("dia122/80") is True
    assert extract_ratio_text("sys.122/80") == "122/80"
    assert extract_ratio_text("122/80") == "122/80"  # unchanged when no prefix


def test_no_cuff_indicator():
    boxes = [RawOCRBox("xNBP No Cuff", 0.98, (5, 521, 296, 564))]
    assert has_no_cuff_indicator(boxes) is True
    assert has_no_cuff_indicator([RawOCRBox("HR", 1.0, (0, 0, 1, 1))]) is False


def test_build_bp_composites_nbp_fixture1():
    boxes = [
        RawOCRBox("Sys.", 1.00, (11, 506, 57, 525)),
        RawOCRBox("122/80", 1.00, (52, 495, 194, 536)),
        RawOCRBox("(94)", 1.00, (89, 540, 168, 585)),
    ]
    composites, composite_boxes, consumed = build_bp_composites(
        boxes, vital_label_boxes={}, vocabulary=VOCAB, cluster_distance=200.0
    )
    assert composites == {"NBP": "122/80 (94)"}
    assert len(consumed) == 3
    ratio_box, mean_box = composite_boxes["NBP"]
    assert ratio_box.text == "122/80"
    assert mean_box.text == "(94)"


def test_build_bp_composites_merged_keyword_ratio_box():
    """Regression test for the RK3576/RKNN board's NBP-never-appears bug:
    no separate "Sys." box exists (the detector merged it into the ratio's
    own text), so the nearby-keyword fallback has nothing to find - the
    ratio's OWN text must be recognized as a self-labeled NBP anchor."""
    boxes = [
        RawOCRBox("sys.122/80", 1.00, (52, 495, 194, 536)),
        RawOCRBox("(94)", 1.00, (89, 540, 168, 585)),
    ]
    composites, composite_boxes, consumed = build_bp_composites(
        boxes, vital_label_boxes={}, vocabulary=VOCAB, cluster_distance=200.0
    )
    assert composites == {"NBP": "122/80 (94)"}
    assert len(consumed) == 2
    ratio_box, mean_box = composite_boxes["NBP"]
    assert ratio_box.text == "sys.122/80"  # original box preserved, only display text is cleaned
    assert mean_box.text == "(94)"


def test_build_bp_composites_abp_pap_fixture2():
    abp_label = RawOCRBox("ABP", 1.00, (864, 226, 901, 246))
    pap_label = RawOCRBox("PAP", 1.00, (864, 320, 900, 340))
    boxes = [
        RawOCRBox("125/84", 0.95, (921, 246, 1049, 279)),
        RawOCRBox("(98)", 1.00, (935, 280, 1003, 321)),
        RawOCRBox("24/10", 1.00, (941, 339, 1048, 372)),
        RawOCRBox("(14)", 1.00, (936, 377, 1005, 413)),
    ]
    composites, composite_boxes, consumed = build_bp_composites(
        boxes, vital_label_boxes={"ABP": abp_label, "PAP": pap_label},
        vocabulary=VOCAB, cluster_distance=192.0,
    )
    assert composites == {"ABP": "125/84 (98)", "PAP": "24/10 (14)"}
    assert len(consumed) == 4
    assert composite_boxes["ABP"][0].text == "125/84"
    assert composite_boxes["ABP"][1].text == "(98)"
    assert composite_boxes["PAP"][0].text == "24/10"
    assert composite_boxes["PAP"][1].text == "(14)"


def test_build_bp_composites_ratio_anchors_by_top_left_not_center():
    """Regression (found by Task 10's fixture-2/3 integration tests): a BP ratio
    box is drawn in a large font BELOW/RIGHT of its own label, so its own CENTER
    is dragged down toward the NEXT row's label. With the real fixture-2 boxes,
    "24/10" is center-nearest to "C.O" (110.0px) rather than "PAP" (115.4px);
    by top-left-vs-label-center it is PAP (59.7px) vs C.O (160.8px). Same class
    of bug as the one fixed in geometry_grouper.cluster_by_label in Task 7.
    """
    labels = {
        "ABP": RawOCRBox("ABP", 1.00, (864, 226, 901, 246)),
        "PAP": RawOCRBox("PAP", 1.00, (864, 320, 900, 340)),
        # the neighbour column that makes center-to-center pick wrong:
        "C.O": RawOCRBox("C.O", 0.76, (1084, 320, 1119, 340)),
        "Tblood": RawOCRBox("Tblood", 1.00, (1085, 228, 1148, 246)),
    }
    boxes = [
        RawOCRBox("125/84", 0.95, (921, 246, 1049, 279)),
        RawOCRBox("24/10", 1.00, (941, 339, 1048, 372)),
    ]
    composites, _composite_boxes, _consumed = build_bp_composites(
        boxes, vital_label_boxes=labels, vocabulary=VOCAB, cluster_distance=192.0,
    )
    assert composites == {"ABP": "125/84", "PAP": "24/10"}


def test_build_bp_composites_ratio_prefers_own_label_over_label_below():
    """Fixture 3: "115/81" sits between "ABP" (above) and "MAP" (below). Its
    center is nearer MAP (83.6px vs ABP 90.4px) - which would hand the composite
    to MAP and leave ABP with no value at all. Top-left resolves it to ABP.
    """
    labels = {
        "ABP": RawOCRBox("ABP", 1.00, (856, 306, 895, 327)),
        "MAP": RawOCRBox("MAP", 1.00, (862, 422, 896, 434)),
    }
    boxes = [RawOCRBox("115/81", 1.00, (880, 358, 1008, 393))]
    composites, _composite_boxes, _consumed = build_bp_composites(
        boxes, vital_label_boxes=labels, vocabulary=VOCAB, cluster_distance=165.0,
    )
    assert composites == {"ABP": "115/81"}


def test_detect_alarm_severity_combined_string_one_box():
    # OCR read the label and severity word as a single box - real fixture
    # pattern (e.g. "Tperi High" rendered close enough to read as one span).
    label_boxes = {"Tperi": RawOCRBox("Tperi", 1.00, (294, 33, 340, 65))}
    boxes = [RawOCRBox("Tperi High", 0.90, (294, 33, 394, 65))]
    result = detect_alarm_severity(boxes, label_boxes, VOCAB, cluster_distance=192.0)
    assert result == {"Tperi": "HIGH"}


def test_detect_alarm_severity_combined_string_with_banner_decoration():
    # Real monitor rendering: the top-of-screen alarm banner glues decorative
    # marks onto the label ("** Tperi High"), same shape
    # screen_events.py::detect_alarm_banner already tolerates via
    # normalize_label's fuzzy matching - detect_alarm_severity must too.
    label_boxes = {"Tperi": RawOCRBox("Tperi", 1.00, (294, 33, 340, 65))}
    boxes = [RawOCRBox("** Tperi High", 0.90, (294, 33, 394, 65))]
    result = detect_alarm_severity(boxes, label_boxes, VOCAB, cluster_distance=192.0)
    assert result == {"Tperi": "HIGH"}


def test_detect_alarm_severity_combined_string_wrapped_both_sides():
    # Real monitor banners often wrap BOTH sides ("** Tperi High **") - the
    # trailing "**" must not stop the LAST real token ("High") from still
    # being recognized as the severity word.
    label_boxes = {"Tperi": RawOCRBox("Tperi", 1.00, (294, 33, 340, 65))}
    boxes = [RawOCRBox("** Tperi High **", 0.90, (294, 33, 394, 65))]
    result = detect_alarm_severity(boxes, label_boxes, VOCAB, cluster_distance=192.0)
    assert result == {"Tperi": "HIGH"}


def test_detect_alarm_severity_standalone_word_wrapped_in_decoration():
    label_boxes = {"HR": RawOCRBox("HR", 1.00, (865, 68, 907, 94))}
    boxes = [RawOCRBox("** High **", 0.90, (908, 68, 950, 94))]
    result = detect_alarm_severity(boxes, label_boxes, VOCAB, cluster_distance=192.0)
    assert result == {"HR": "HIGH"}


def test_detect_alarm_severity_split_across_two_boxes():
    # OCR read the label and severity word as two separate boxes, close
    # together - matched by geometry, same as build_bp_composites' anchoring.
    label_boxes = {"Tperi": RawOCRBox("Tperi", 1.00, (294, 33, 340, 65))}
    boxes = [
        RawOCRBox("Tperi", 1.00, (294, 33, 340, 65)),
        RawOCRBox("High", 0.90, (345, 33, 390, 65)),
    ]
    result = detect_alarm_severity(boxes, label_boxes, VOCAB, cluster_distance=192.0)
    assert result == {"Tperi": "HIGH"}


def test_detect_alarm_severity_low_variants():
    label_boxes = {"HR": RawOCRBox("HR", 1.00, (865, 68, 907, 94))}
    for word in ["Low", "Lo", "LOW"]:
        boxes = [RawOCRBox(f"HR {word}", 0.90, (865, 68, 950, 94))]
        result = detect_alarm_severity(boxes, label_boxes, VOCAB, cluster_distance=192.0)
        assert result == {"HR": "LOW"}, word


def test_detect_alarm_severity_no_match_when_no_severity_word_present():
    label_boxes = {"HR": RawOCRBox("HR", 1.00, (865, 68, 907, 94))}
    boxes = [RawOCRBox("HR", 1.00, (865, 68, 907, 94)), RawOCRBox("83", 1.00, (928, 102, 1061, 208))]
    assert detect_alarm_severity(boxes, label_boxes, VOCAB, cluster_distance=192.0) == {}


def test_detect_alarm_severity_ignores_severity_word_too_far_from_any_label():
    label_boxes = {"HR": RawOCRBox("HR", 1.00, (865, 68, 907, 94))}
    boxes = [RawOCRBox("High", 0.90, (0, 0, 40, 20))]  # far away, no cluster_distance match
    assert detect_alarm_severity(boxes, label_boxes, VOCAB, cluster_distance=50.0) == {}


def test_detect_alarm_severity_named_condition_no_geometry_needed():
    # Real bug (screenshot report): "*** EXTREME BRADY" has no vital-name
    # token AND no plain High/Low severity word - it's a named condition
    # (config/vocabulary.yaml's alarm_condition_words) that implies HR/LOW
    # on its own, regardless of where any label box sits.
    label_boxes = {"HR": RawOCRBox("HR", 1.00, (1770, 68, 1830, 94))}
    boxes = [RawOCRBox("*** EXTREME BRADY", 0.90, (0, 20, 400, 60))]
    result = detect_alarm_severity(boxes, label_boxes, VOCAB, cluster_distance=192.0)
    assert result == {"HR": "LOW"}


def test_detect_alarm_severity_named_condition_variants():
    label_boxes = {"HR": RawOCRBox("HR", 1.00, (1770, 68, 1830, 94))}
    for text, expected in [
        ("Brady", "LOW"), ("Asystole", "LOW"), ("Tachy", "HIGH"), ("Extreme Tachy", "HIGH"),
    ]:
        boxes = [RawOCRBox(text, 0.90, (0, 20, 400, 60))]
        result = detect_alarm_severity(boxes, label_boxes, VOCAB, cluster_distance=192.0)
        assert result == {"HR": expected}, text


def test_detect_alarm_severity_banner_names_vital_far_from_real_label():
    # Real bug (screenshot report): this monitor's alarm banner splits
    # "** etCO2" and "Low" into two separate boxes, side by side, near the
    # TOP of the screen - physically far from the real etCO2 label in the
    # vitals row (label_boxes). Without expected_vitals, this must still
    # fail exactly like before (backward compatible); with it, the nearby
    # "** etCO2" box's own text should resolve the vital.
    label_boxes = {"etCO2": RawOCRBox("etCO2", 1.00, (1290, 700, 1350, 720))}
    boxes = [
        RawOCRBox("** etCO2", 0.90, (400, 20, 500, 60)),
        RawOCRBox("Low", 0.90, (505, 20, 550, 60)),
    ]
    assert detect_alarm_severity(boxes, label_boxes, VOCAB, cluster_distance=192.0) == {}
    result = detect_alarm_severity(
        boxes, label_boxes, VOCAB, cluster_distance=192.0, expected_vitals=EXPECTED_VITALS,
    )
    assert result == {"etCO2": "LOW"}


def test_detect_alarm_severity_named_condition_with_explicit_vital_in_parens():
    # Real bug (2nd screenshot report): "*** BRADY (Pulse)" names the vital
    # explicitly in parentheses - even more reliable than the implicit
    # "EXTREME BRADY" form (no vital guessing needed at all), geometry-
    # independent like the plain named-condition case.
    label_boxes = {
        "Pulse": RawOCRBox("Pulse", 1.00, (951.0, 605.0, 1078.0, 671.0)),
        "HR": RawOCRBox("HR", 1.00, (1266.0, 56.0, 1342.0, 112.0)),
    }
    boxes = [RawOCRBox("*** BRADY (Pulse)", 0.90, (1144.0, 12.0, 1444.0, 62.0))]
    result = detect_alarm_severity(
        boxes, label_boxes, VOCAB, cluster_distance=1896 * 0.15, expected_vitals=EXPECTED_VITALS,
    )
    assert result == {"Pulse": "LOW"}


def test_detect_alarm_severity_named_condition_explicit_vital_variants():
    label_boxes = {"Pulse": RawOCRBox("Pulse", 1.00, (951.0, 605.0, 1078.0, 671.0))}
    for text, expected in [
        ("BRADY (Pulse)", "LOW"), ("TACHY (Pulse)", "HIGH"), ("ASYSTOLE(Pulse)", "LOW"),
    ]:
        boxes = [RawOCRBox(text, 0.90, (1144.0, 12.0, 1444.0, 62.0))]
        result = detect_alarm_severity(
            boxes, label_boxes, VOCAB, cluster_distance=1896 * 0.15, expected_vitals=EXPECTED_VITALS,
        )
        assert result == {"Pulse": expected}, text


def test_detect_alarm_severity_explicit_vital_paren_needs_expected_vitals():
    # Backward compatible: without expected_vitals, this pattern can't
    # normalize the parenthesized vital name, so it's silently skipped -
    # same as the banner-row text match's own compatibility guarantee.
    label_boxes = {"Pulse": RawOCRBox("Pulse", 1.00, (951.0, 605.0, 1078.0, 671.0))}
    boxes = [RawOCRBox("*** BRADY (Pulse)", 0.90, (1144.0, 12.0, 1444.0, 62.0))]
    assert detect_alarm_severity(boxes, label_boxes, VOCAB, cluster_distance=1896 * 0.15) == {}


def test_detect_alarm_severity_standalone_word_far_banner_row_real_screenshot():
    # Real bug (1st screenshot report): "** Pulse" + "Low" as two boxes in
    # the top banner strip, far from the real vitals-row Pulse label -
    # same shape as the earlier etCO2 regression, different vital/monitor.
    label_boxes = {"Pulse": RawOCRBox(" Pulse", 1.00, (943.0, 620.0, 1068.0, 679.0))}
    boxes = [
        RawOCRBox("** Pulse", 0.90, (451.0, 29.0, 612.0, 71.0)),
        RawOCRBox("Low", 0.90, (886.0, 33.0, 950.0, 71.0)),
    ]
    result = detect_alarm_severity(
        boxes, label_boxes, VOCAB, cluster_distance=1896 * 0.15, expected_vitals=EXPECTED_VITALS,
    )
    assert result == {"Pulse": "LOW"}


def test_detect_alarm_severity_banner_row_not_confused_with_row_below():
    # Regression (found testing against the real screenshot, not a
    # fixture): the alarm-banner strip sits directly ABOVE the vitals
    # row's own HR label (only ~9px apart) - a plain y-center-distance
    # "same row" test called HR "same row" as the banner too, and HR's
    # x-position sometimes out-competed the real "** etCO2" banner
    # fragment on horizontal distance. Real box positions from that frame.
    label_boxes = {
        "HR": RawOCRBox("HR", 1.00, (1254.0, 55.0, 1321.0, 104.0)),
        "etCO2": RawOCRBox("etCO2", 1.00, (1246.0, 423.0, 1373.0, 481.0)),
    }
    boxes = [
        RawOCRBox("*** EXTREME BRADY", 0.90, (1126.0, 12.0, 1458.0, 61.0)),
        RawOCRBox("Low", 0.90, (875.0, 14.0, 944.0, 61.0)),
        RawOCRBox("** etCO2", 0.90, (440.0, 8.0, 618.0, 63.0)),
        RawOCRBox("HR", 1.00, (1254.0, 55.0, 1321.0, 104.0)),
    ]
    result = detect_alarm_severity(
        boxes, label_boxes, VOCAB, cluster_distance=1896 * 0.15, expected_vitals=EXPECTED_VITALS,
    )
    assert result == {"HR": "LOW", "etCO2": "LOW"}


def test_detect_alarm_severity_multiple_vitals():
    label_boxes = {
        "Tperi": RawOCRBox("Tperi", 1.00, (294, 33, 340, 65)),
        "HR": RawOCRBox("HR", 1.00, (865, 68, 907, 94)),
    }
    boxes = [
        RawOCRBox("Tperi High", 0.90, (294, 33, 394, 65)),
        RawOCRBox("HR", 1.00, (865, 68, 907, 94)),
        RawOCRBox("Low", 0.90, (910, 68, 950, 94)),
    ]
    result = detect_alarm_severity(boxes, label_boxes, VOCAB, cluster_distance=192.0)
    assert result == {"Tperi": "HIGH", "HR": "LOW"}
