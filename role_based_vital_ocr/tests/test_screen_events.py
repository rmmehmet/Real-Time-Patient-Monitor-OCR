from roles import AlarmBanner, RawOCRBox, ScreenLayout, ScreenChangeEvent
from role_classifier import FrameResult
from screen_events import detect_alarm_banner
from config.settings import load_expected_vitals

VITALS = load_expected_vitals()


def test_alarm_banner_fields():
    banner = AlarmBanner(vital="Tperi", banner_text="** Tperi")
    assert banner.vital == "Tperi"
    assert banner.banner_text == "** Tperi"


def test_screen_layout_fields():
    layout = ScreenLayout(vitals=frozenset({"HR", "SpO2"}), paused=False)
    assert layout.vitals == frozenset({"HR", "SpO2"})
    assert layout.paused is False


def test_screen_change_event_fields():
    event = ScreenChangeEvent(
        lost_vitals=frozenset({"NBP"}), gained_vitals=frozenset({"ABP"}),
        pause_changed=True, now_paused=True,
    )
    assert event.lost_vitals == frozenset({"NBP"})
    assert event.gained_vitals == frozenset({"ABP"})
    assert event.pause_changed is True
    assert event.now_paused is True


def test_detect_alarm_banner_finds_a_banner_naming_a_real_vital():
    result = FrameResult(unknown=[RawOCRBox("** Tperi", 0.90, (294, 33, 394, 65))])
    banners = detect_alarm_banner(result, VITALS)
    assert banners == [AlarmBanner(vital="Tperi", banner_text="** Tperi")]


def test_detect_alarm_banner_empty_when_unknown_is_empty():
    result = FrameResult(unknown=[])
    assert detect_alarm_banner(result, VITALS) == []


def test_detect_alarm_banner_ignores_text_that_matches_no_vital():
    result = FrameResult(unknown=[RawOCRBox("random garbage text", 0.5, (0, 0, 10, 10))])
    assert detect_alarm_banner(result, VITALS) == []


def test_detect_alarm_banner_finds_multiple_banners():
    result = FrameResult(unknown=[
        RawOCRBox("** Tperi", 0.90, (294, 33, 394, 65)),
        RawOCRBox("** SpO2", 0.88, (400, 33, 500, 65)),
    ])
    banners = detect_alarm_banner(result, VITALS)
    assert {b.vital for b in banners} == {"Tperi", "SpO2"}


from screen_events import is_paused, detect_screen_change


def test_is_paused_true_when_pause_in_chrome():
    assert is_paused(FrameResult(chrome=["Pause", "Silence"])) is True


def test_is_paused_true_when_freeze_in_chrome():
    assert is_paused(FrameResult(chrome=["Freeze"])) is True


def test_is_paused_false_when_neither_present():
    assert is_paused(FrameResult(chrome=["Silence", "Start"])) is False


def test_detect_screen_change_none_on_first_observation():
    new = ScreenLayout(vitals=frozenset({"HR", "SpO2"}), paused=False)
    assert detect_screen_change(None, new) is None


def test_detect_screen_change_none_when_identical():
    layout = ScreenLayout(vitals=frozenset({"HR", "SpO2"}), paused=False)
    assert detect_screen_change(layout, layout) is None


def test_detect_screen_change_reports_lost_vital():
    old = ScreenLayout(vitals=frozenset({"HR", "SpO2"}), paused=False)
    new = ScreenLayout(vitals=frozenset({"HR"}), paused=False)
    event = detect_screen_change(old, new)
    assert event.lost_vitals == frozenset({"SpO2"})
    assert event.gained_vitals == frozenset()
    assert event.pause_changed is False
    assert event.now_paused is False


def test_detect_screen_change_reports_gained_vital():
    old = ScreenLayout(vitals=frozenset({"HR"}), paused=False)
    new = ScreenLayout(vitals=frozenset({"HR", "ABP"}), paused=False)
    event = detect_screen_change(old, new)
    assert event.lost_vitals == frozenset()
    assert event.gained_vitals == frozenset({"ABP"})


def test_detect_screen_change_reports_pause_flip():
    old = ScreenLayout(vitals=frozenset({"HR"}), paused=False)
    new = ScreenLayout(vitals=frozenset({"HR"}), paused=True)
    event = detect_screen_change(old, new)
    assert event.lost_vitals == frozenset()
    assert event.gained_vitals == frozenset()
    assert event.pause_changed is True
    assert event.now_paused is True


def test_detect_screen_change_reports_everything_at_once():
    old = ScreenLayout(vitals=frozenset({"HR", "NBP"}), paused=False)
    new = ScreenLayout(vitals=frozenset({"HR", "ABP"}), paused=True)
    event = detect_screen_change(old, new)
    assert event.lost_vitals == frozenset({"NBP"})
    assert event.gained_vitals == frozenset({"ABP"})
    assert event.pause_changed is True
    assert event.now_paused is True


def test_frame_result_has_screen_event_defaults():
    result = FrameResult()
    assert result.alarm_banners == []
    assert result.screen_change is None
