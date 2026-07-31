import json

from role_classifier import FrameResult
from roles import RawOCRBox
from screen_state_classifier import (
    CATEGORIES, SYSTEM_PROMPT, build_summary, build_user_prompt,
    cheap_prefilter, parse_llm_output, classify_screen_state,
)


def _menu_frame_result():
    return FrameResult(
        chrome=["Trends", "Graph", "Setup"],
        header=["Adult"],
        vitals={"HR": {"value": None, "unit": None, "status": "UNKNOWN"}},
        unknown=[RawOCRBox("Menu", 0.8, (0, 0, 10, 10))],
    )


def _normal_frame_result():
    return FrameResult(
        chrome=["Silence"],
        header=["Adult", "04:43PM"],
        vitals={"HR": {"value": "83", "unit": None, "status": "OK"}},
        unknown=[],
    )


def test_cheap_prefilter_returns_menu_when_chrome_dominated_and_no_vitals_ok():
    assert cheap_prefilter(_menu_frame_result()) == "MENU_OR_SETTINGS"


def test_cheap_prefilter_returns_none_when_a_vital_is_ok():
    result = _menu_frame_result()
    result.vitals["HR"]["status"] = "OK"
    assert cheap_prefilter(result) is None


def test_cheap_prefilter_returns_none_when_chrome_not_menu_dominated():
    assert cheap_prefilter(_normal_frame_result()) is None


def test_cheap_prefilter_returns_none_when_chrome_empty():
    assert cheap_prefilter(FrameResult()) is None


def test_build_summary_shape():
    summary = build_summary(_normal_frame_result(), persistent_loss_cycles=3)
    assert summary == {
        "chrome_words": ["Silence"],
        "header_words": ["Adult", "04:43PM"],
        "vitals_status": {"HR": "OK"},
        "unknown_words": [],
        "persistent_loss_cycles": 3,
    }


def test_build_user_prompt_is_valid_json_of_the_summary():
    summary = build_summary(_normal_frame_result(), persistent_loss_cycles=3)
    prompt = build_user_prompt(summary)
    assert json.loads(prompt) == summary


def test_system_prompt_names_all_five_categories():
    for category in CATEGORIES:
        assert category in SYSTEM_PROMPT


def test_parse_llm_output_exact_match():
    assert parse_llm_output("NORMAL_VITALS") == "NORMAL_VITALS"


def test_parse_llm_output_strips_whitespace_and_case():
    assert parse_llm_output("  alarm_or_warning_banner \n") == "ALARM_OR_WARNING_BANNER"


def test_parse_llm_output_falls_back_to_unknown_for_extra_text():
    assert parse_llm_output("I think it's NORMAL_VITALS because...") == "UNKNOWN"


def test_parse_llm_output_falls_back_to_unknown_for_garbage():
    assert parse_llm_output("blah blah") == "UNKNOWN"


def test_parse_llm_output_falls_back_to_unknown_for_empty():
    assert parse_llm_output("") == "UNKNOWN"


def test_classify_screen_state_uses_prefilter_without_calling_llm():
    calls = []

    def fake_llm(system_prompt, user_prompt):
        calls.append((system_prompt, user_prompt))
        return "NORMAL_VITALS"

    result = classify_screen_state(_menu_frame_result(), persistent_loss_cycles=3, llm_call=fake_llm)
    assert result == "MENU_OR_SETTINGS"
    assert calls == []  # prefilter short-circuited - LLM never invoked


def test_classify_screen_state_calls_llm_when_prefilter_is_inconclusive():
    calls = []

    def fake_llm(system_prompt, user_prompt):
        calls.append((system_prompt, user_prompt))
        return "TREND_GRAPH_VIEW"

    result = classify_screen_state(_normal_frame_result(), persistent_loss_cycles=3, llm_call=fake_llm)
    assert result == "TREND_GRAPH_VIEW"
    assert len(calls) == 1
    assert calls[0][0] == SYSTEM_PROMPT


def test_classify_screen_state_falls_back_to_unknown_on_malformed_llm_output():
    result = classify_screen_state(
        _normal_frame_result(), persistent_loss_cycles=3, llm_call=lambda s, u: "garbage output"
    )
    assert result == "UNKNOWN"


def test_classify_screen_state_never_raises_when_llm_call_itself_raises():
    def broken_llm(system_prompt, user_prompt):
        raise RuntimeError("board unreachable")

    result = classify_screen_state(_normal_frame_result(), persistent_loss_cycles=3, llm_call=broken_llm)
    assert result == "UNKNOWN"
