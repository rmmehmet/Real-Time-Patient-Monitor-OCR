import json

from role_classifier import FrameResult
from roles import RawOCRBox
from screen_state_classifier import (
    CATEGORIES, SYSTEM_PROMPT, build_summary, build_user_prompt,
    cheap_prefilter, parse_llm_output, classify_screen_state,
)


def _settings_menu_frame_result():
    return FrameResult(
        chrome=["Setup", "Alarms", "Menu"],
        header=["Adult"],
        vitals={"HR": {"value": None, "unit": None, "status": "UNKNOWN"}},
        unknown=[RawOCRBox("Options", 0.8, (0, 0, 10, 10))],
    )


def _trend_graph_frame_result():
    return FrameResult(
        chrome=["Trends", "Graph"],
        header=[],
        vitals={},
        unknown=[RawOCRBox("1hr", 0.8, (0, 0, 10, 10))],
    )


def _normal_frame_result():
    return FrameResult(
        chrome=["Silence"],
        header=["Adult", "04:43PM"],
        vitals={"HR": {"value": "83", "unit": None, "status": "OK"}},
        unknown=[],
    )


def _inconclusive_frame_result():
    # Genuinely inconclusive under BOTH rules cheap_prefilter checks: no
    # vital majority-monitored (empty vitals) and chrome not dominated by
    # either settings- or trend-words - must fall through to the LLM.
    return FrameResult(
        chrome=["Silence"],
        header=["Adult", "04:43PM"],
        vitals={},
        unknown=[],
    )


def _alarm_flagged_but_normal_frame_result():
    # A vital is alarm-flagged (Section 1, deterministic) but only a
    # MINORITY of vitals are actively read (1 of 3) - stays below cheap_
    # prefilter's majority-monitored threshold, so this still reaches the
    # LLM (unlike a majority-monitored screen, which now short-circuits to
    # NORMAL_MONITORING directly - see cheap_prefilter's own docstring).
    # The LLM should still see this as NORMAL_MONITORING (or at least not
    # be misled into thinking no vital is being read), since ALARM_HIGH/LOW
    # is masked out of the summary before it ever reaches the LLM.
    return FrameResult(
        chrome=["Silence"],
        header=["Adult"],
        vitals={
            "Tperi": {"value": "39.5", "unit": None, "status": "ALARM_HIGH"},
            "HR": {"value": None, "unit": None, "status": "NO_VALUE"},
            "SpO2": {"value": None, "unit": None, "status": "NO_VALUE"},
        },
        unknown=[],
    )


def test_categories_no_longer_include_alarm():
    assert "ALARM_OR_WARNING_BANNER" not in CATEGORIES
    assert set(CATEGORIES) == {
        "NORMAL_MONITORING", "SETTINGS_MENU", "PAUSED", "TREND_GRAPH_VIEW", "UNKNOWN",
    }


def test_system_prompt_names_all_categories_and_disclaims_alarm_duty():
    for category in CATEGORIES:
        assert category in SYSTEM_PROMPT
    assert "alarm" in SYSTEM_PROMPT.lower() or "Alarm" in SYSTEM_PROMPT


def test_cheap_prefilter_returns_settings_menu():
    assert cheap_prefilter(_settings_menu_frame_result()) == "SETTINGS_MENU"


def test_cheap_prefilter_returns_trend_graph_view():
    assert cheap_prefilter(_trend_graph_frame_result()) == "TREND_GRAPH_VIEW"


def test_cheap_prefilter_returns_normal_monitoring_when_majority_of_vitals_ok():
    # Real bug (Anesthesia Scenario video): this monitor's chrome ALWAYS
    # lists every nav button ("Setup", "Trends", "Alarms", ...) regardless
    # of which menu is actually open, so chrome-word dominance is not a
    # reliable SETTINGS_MENU signal - but a majority of vitals actively
    # reading IS unambiguously normal monitoring, and must win over
    # settings-heavy chrome.
    result = _settings_menu_frame_result()
    result.vitals["HR"]["status"] = "OK"
    assert cheap_prefilter(result) == "NORMAL_MONITORING"


def test_cheap_prefilter_treats_alarm_status_as_effectively_ok():
    # An ALARM_HIGH/LOW vital is still an ACTIVELY-read vital (see
    # build_summary's own masking) - counts toward the majority-monitored
    # check the same as OK.
    result = _settings_menu_frame_result()
    result.vitals["HR"]["status"] = "ALARM_HIGH"
    assert cheap_prefilter(result) == "NORMAL_MONITORING"


def test_cheap_prefilter_returns_normal_monitoring_when_vitals_majority_ok_and_chrome_ordinary():
    assert cheap_prefilter(_normal_frame_result()) == "NORMAL_MONITORING"


def test_cheap_prefilter_returns_none_when_inconclusive():
    assert cheap_prefilter(_inconclusive_frame_result()) is None


def test_cheap_prefilter_returns_none_when_chrome_empty():
    assert cheap_prefilter(FrameResult()) is None


def test_cheap_prefilter_returns_none_when_settings_and_trend_words_mixed():
    result = FrameResult(chrome=["Setup", "Trends"], vitals={})
    assert cheap_prefilter(result) is None


def test_build_summary_shape():
    summary = build_summary(_normal_frame_result(), persistent_loss_cycles=3)
    assert summary == {
        "chrome_words": ["Silence"],
        "header_words": ["Adult", "04:43PM"],
        "vitals_status": {"HR": "OK"},
        "unknown_words": [],
        "persistent_loss_cycles": 3,
    }


def test_build_summary_masks_alarm_severity_status():
    # Section 2.2: the LLM is never told about alarm severity - only
    # whether the screen looks like a normal monitoring view.
    summary = build_summary(_alarm_flagged_but_normal_frame_result(), persistent_loss_cycles=3)
    assert summary["vitals_status"] == {"Tperi": "OK", "HR": "NO_VALUE", "SpO2": "NO_VALUE"}


def test_build_user_prompt_is_valid_json_of_the_summary():
    summary = build_summary(_normal_frame_result(), persistent_loss_cycles=3)
    prompt = build_user_prompt(summary)
    assert json.loads(prompt) == summary


def test_parse_llm_output_exact_match():
    assert parse_llm_output("NORMAL_MONITORING") == "NORMAL_MONITORING"


def test_parse_llm_output_strips_whitespace_and_case():
    assert parse_llm_output("  paused \n") == "PAUSED"


def test_parse_llm_output_falls_back_to_unknown_for_extra_text():
    assert parse_llm_output("I think it's NORMAL_MONITORING because...") == "UNKNOWN"


def test_parse_llm_output_falls_back_to_unknown_for_garbage():
    assert parse_llm_output("blah blah") == "UNKNOWN"


def test_parse_llm_output_falls_back_to_unknown_for_empty():
    assert parse_llm_output("") == "UNKNOWN"


def test_parse_llm_output_rejects_the_old_removed_alarm_category():
    # ALARM_OR_WARNING_BANNER is no longer a valid category (Section 1 owns
    # alarm detection deterministically now) - even if the LLM (an older
    # prompt cache, a bug) somehow emitted it, it must fall back to UNKNOWN.
    assert parse_llm_output("ALARM_OR_WARNING_BANNER") == "UNKNOWN"


def test_classify_screen_state_uses_prefilter_without_calling_llm():
    calls = []

    def fake_llm(system_prompt, user_prompt):
        calls.append((system_prompt, user_prompt))
        return "NORMAL_MONITORING"

    result = classify_screen_state(_settings_menu_frame_result(), persistent_loss_cycles=3, llm_call=fake_llm)
    assert result == "SETTINGS_MENU"
    assert calls == []  # prefilter short-circuited - LLM never invoked


def test_classify_screen_state_calls_llm_when_prefilter_is_inconclusive():
    calls = []

    def fake_llm(system_prompt, user_prompt):
        calls.append((system_prompt, user_prompt))
        return "PAUSED"

    result = classify_screen_state(_inconclusive_frame_result(), persistent_loss_cycles=3, llm_call=fake_llm)
    assert result == "PAUSED"
    assert len(calls) == 1
    assert calls[0][0] == SYSTEM_PROMPT


def test_classify_screen_state_llm_prompt_never_contains_alarm_severity():
    calls = []

    def fake_llm(system_prompt, user_prompt):
        calls.append(user_prompt)
        return "NORMAL_MONITORING"

    classify_screen_state(_alarm_flagged_but_normal_frame_result(), persistent_loss_cycles=3, llm_call=fake_llm)
    assert "ALARM" not in calls[0]


def test_classify_screen_state_falls_back_to_unknown_on_malformed_llm_output():
    result = classify_screen_state(
        _inconclusive_frame_result(), persistent_loss_cycles=3, llm_call=lambda s, u: "garbage output"
    )
    assert result == "UNKNOWN"


def test_classify_screen_state_never_raises_when_llm_call_itself_raises():
    def broken_llm(system_prompt, user_prompt):
        raise RuntimeError("board unreachable")

    result = classify_screen_state(_inconclusive_frame_result(), persistent_loss_cycles=3, llm_call=broken_llm)
    assert result == "UNKNOWN"
