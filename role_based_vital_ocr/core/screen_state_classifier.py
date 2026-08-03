# -*- coding: utf-8 -*-
"""
screen_state_classifier.py
===========================
Faz C (revised twice): text-based screen-STATE classification, triggered
ONLY when core/screen_tracker.py's ReferenceLossTracker reports a
PERSISTENT reference loss (default: 3 consecutive verify-quorum failures,
~15s at verify_interval_sec's default). VERIFY already runs a full
classify_frame() every cycle, producing the same words+roles a VLM would
have had to re-derive from pixels, so this is free, monitor-brand-
independent input a small text LLM can classify directly.

Guncelleme 2: alarm SEVERITY detection ("Tperi High"/"HR Lo") moved OUT of
this module entirely, into the deterministic
core/role_classifier/pattern_filter.py::detect_alarm_severity (reads the
severity word directly off-screen, no LLM latency/uncertainty needed for
something OCR already sees). This module's job narrowed accordingly: it
now ONLY classifies the screen's current OPERATING MODE (is this a normal
monitoring view, a settings menu, paused, a trend/graph view, or unclear) -
never asked an alarm question at all. `build_summary` actively MASKS
ALARM_HIGH/ALARM_LOW status values back to "OK" before they ever reach the
LLM, so a clinically-alarming-but-otherwise-normal screen is never
misread as "something's wrong with this screen" by the mode classifier.

PC/board split (see docs/superpowers/specs/2026-07-31-phase-c-screen-state-
rkllm-design.md): the real LLM (Qwen2.5-0.5B-Instruct, converted to
`.rkllm`) can only run via RKLLM Runtime's C API on the Rockchip NPU
(board-side, ARM) - not on this x86 PC. Everything in this module is
therefore built around an INJECTABLE `llm_call: Callable[[str, str], str]`
(system_prompt, user_prompt) -> raw completion text, so it's fully testable
here without any real model; the board-side caller supplies the real
RKLLM-backed implementation.

No clinical decision-making: the LLM (and the cheap pre-filter) only ever
selects one of CATEGORIES, never free text. Malformed/unexpected output
(extra words, wrong case after normalizing, an empty string, or the LLM
call itself raising) always falls back to "UNKNOWN" - never raises, never
crashes the caller.
"""
from typing import Callable, Optional
import json

from role_classifier import FrameResult

CATEGORIES = (
    "NORMAL_MONITORING",
    "SETTINGS_MENU",
    "PAUSED",
    "TREND_GRAPH_VIEW",
    "UNKNOWN",
)

SYSTEM_PROMPT = (
    "Sen bir hasta monitörü ekranının o anki ÇALIŞMA MODUNU tespit eden bir\n"
    "sınıflandırıcısın. Görevin SADECE ekranın hangi modda olduğunu bulmak -\n"
    "NORMAL_MONITORING, SETTINGS_MENU, PAUSED, TREND_GRAPH_VIEW, UNKNOWN\n"
    "kategorilerinden BİRİNİ, başka hiçbir kelime eklemeden döndür.\n"
    "\n"
    "Alarm durumları veya vital değerlerinin klinik anlamı SENİN GÖREVİN\n"
    "DEĞİL - bunlarla hiç ilgilenme, sadece ekranın genel çalışma modunu\n"
    "belirle.\n"
    "\n"
    "Sana ekrandan okunan kelimeler ve rolleri (chrome/header/vital-label/\n"
    "bilinmeyen) verilecek. Cevabın TEK KELİME olacak, yukarıdaki 5\n"
    "kategoriden biri."
)

# Statuses that mean "this vital is actively being read/monitored" for
# screen-MODE purposes - ALARM_HIGH/LOW is deliberately included: an
# alarm-flagged vital is still a normally-displayed, actively-monitored
# reading (see build_summary's own masking of these same two statuses
# before they reach the LLM).
_EFFECTIVELY_OK_STATUSES = {"OK", "ALARM_HIGH", "ALARM_LOW"}

# Cheap rule-based pre-filter (checked BEFORE ever calling the LLM).
_SETTINGS_CHROME_WORDS = {"setup", "alarms", "menu"}
_TREND_CHROME_WORDS = {"trends", "graph"}


def build_summary(frame_result: FrameResult, persistent_loss_cycles: int) -> dict:
    """FrameResult -> the small JSON-able dict the LLM actually sees. No
    absolute pixels, no monitor-specific fields - just words and roles
    (see the design doc's "Girdi Formatı"). ALARM_HIGH/ALARM_LOW are
    masked back to "OK" - the mode classifier is never told about alarm
    severity (Section 2.2 of the guncelleme-2 design: that's
    pattern_filter.detect_alarm_severity's job now, not this module's)."""
    vitals_status = {}
    for name, v in frame_result.vitals.items():
        status = v["status"]
        vitals_status[name] = "OK" if status in ("ALARM_HIGH", "ALARM_LOW") else status
    return {
        "chrome_words": list(frame_result.chrome),
        "header_words": list(frame_result.header),
        "vitals_status": vitals_status,
        "unknown_words": [box.text for box in frame_result.unknown],
        "persistent_loss_cycles": persistent_loss_cycles,
    }


def build_user_prompt(summary: dict) -> str:
    return json.dumps(summary, ensure_ascii=False)


# Few-shot examples for llm_engine.py's PC-side scoring backend (see that
# module's own comment for why plain zero-shot generation/scoring wasn't
# enough - a 0.5B model needs these to anchor which JSON shape maps to
# which category; without them it picked the same category regardless of
# input). One canonical example per category (UNKNOWN deliberately has
# none - it's the "none of the above" fallback, not a pattern to anchor).
# Kept here (not in llm_engine.py) because this is prompt/task design, not
# scoring mechanics - the board-side RKLLM backend will need the same
# examples whenever it adopts this technique too.
FEW_SHOT_EXAMPLES = (
    (
        {
            "chrome_words": ["Silence", "Pause", "Main"], "header_words": [],
            "vitals_status": {"HR": "OK", "SpO2": "OK"}, "unknown_words": [], "persistent_loss_cycles": 3,
        },
        "NORMAL_MONITORING",
    ),
    (
        {
            "chrome_words": ["Setup", "Alarms", "Menu"], "header_words": [], "vitals_status": {},
            "unknown_words": ["Alarm Limits", "Volume"], "persistent_loss_cycles": 3,
        },
        "SETTINGS_MENU",
    ),
    (
        {
            "chrome_words": ["Trends", "Graph"], "header_words": [], "vitals_status": {},
            "unknown_words": ["24 Hour Trend"], "persistent_loss_cycles": 3,
        },
        "TREND_GRAPH_VIEW",
    ),
    (
        {
            "chrome_words": ["Pause", "Freeze"], "header_words": [],
            "vitals_status": {"HR": "NO_VALUE"}, "unknown_words": [], "persistent_loss_cycles": 3,
        },
        "PAUSED",
    ),
    (
        # Real bug (Anesthesia Scenario video, 2026-08-03): this monitor's
        # chrome ALWAYS lists every nav button ("Setup", "Trends", "Alarms",
        # "Screen", ...) as permanent labels, not "you are currently inside
        # this menu" - the LLM misread this exact shape as SETTINGS_MENU
        # despite 3 actively-OK vitals. cheap_prefilter now catches this
        # specific case deterministically before the LLM ever sees it (see
        # its own docstring), but this example still teaches the model the
        # underlying pattern for genuinely borderline cases (a minority of
        # vitals monitored) that DO still reach the LLM.
        {
            "chrome_words": ["Screen", "Setup", "Trends", "Stop", "Alarms", "Silence", "Graph", "Main", "Start"],
            "header_words": ["Adult"],
            "vitals_status": {"HR": "OK", "SpO2": "OK", "Pulse": "OK"},
            "unknown_words": [], "persistent_loss_cycles": 3,
        },
        "NORMAL_MONITORING",
    ),
)


def cheap_prefilter(frame_result: FrameResult) -> Optional[str]:
    """Returns "NORMAL_MONITORING" if a clear MAJORITY of tracked vitals
    are actively being read, "SETTINGS_MENU"/"TREND_GRAPH_VIEW" if chrome
    is clearly dominated by one of those word groups and no vital is
    currently being actively read (see _EFFECTIVELY_OK_STATUSES); None
    otherwise (caller must fall through to the LLM). Mixed/ambiguous
    chrome (both settings- and trend-words present) is NOT confidently
    either - falls through.

    The majority-vitals check runs FIRST and deliberately ignores chrome
    entirely - found via a real misclassification (Anesthesia Scenario
    video, 5/8 vitals actively OK, LLM still said SETTINGS_MENU): that
    monitor's chrome always lists ALL its nav buttons at once ("Setup",
    "Trends", "Alarms", ... as permanent button-bar labels, not "you are
    currently inside this menu"), so chrome-word dominance is not a
    reliable signal for THIS monitor brand at all - but "most vitals are
    actively updating" unambiguously IS normal monitoring, deterministic,
    same reasoning pattern already used for alarm severity (no LLM
    guessing needed for something OCR already answers directly)."""
    if frame_result.vitals:
        monitored_count = sum(
            1 for v in frame_result.vitals.values() if v.get("status") in _EFFECTIVELY_OK_STATUSES
        )
        if monitored_count >= len(frame_result.vitals) / 2:
            return "NORMAL_MONITORING"

    if not frame_result.chrome:
        return None
    any_vital_monitored = any(
        v.get("status") in _EFFECTIVELY_OK_STATUSES for v in frame_result.vitals.values()
    )
    if any_vital_monitored:
        return None

    words_lower = [word.strip().lower() for word in frame_result.chrome]
    settings_count = sum(1 for w in words_lower if w in _SETTINGS_CHROME_WORDS)
    trend_count = sum(1 for w in words_lower if w in _TREND_CHROME_WORDS)
    total = len(words_lower)

    if settings_count > 0 and trend_count == 0 and settings_count >= total / 2:
        return "SETTINGS_MENU"
    if trend_count > 0 and settings_count == 0 and trend_count >= total / 2:
        return "TREND_GRAPH_VIEW"
    return None


def parse_llm_output(raw_text: str) -> str:
    """Exact match (case/whitespace-insensitive) against CATEGORIES, or
    "UNKNOWN" for anything else - extra words, wrong category name, empty
    output, or a category from a since-removed prompt version (e.g. the
    old ALARM_OR_WARNING_BANNER). Never raises."""
    normalized = raw_text.strip().upper()
    if normalized in CATEGORIES:
        return normalized
    return "UNKNOWN"


def classify_screen_state(
    frame_result: FrameResult,
    persistent_loss_cycles: int,
    llm_call: Callable[[str, str], str],
) -> str:
    """Orchestrates the cheap pre-filter, then (only if inconclusive) the
    injected LLM call. Never raises - a broken/unreachable llm_call (e.g.
    the board-side RKLLM Runtime call failing) degrades to "UNKNOWN", same
    as a malformed model response."""
    prefiltered = cheap_prefilter(frame_result)
    if prefiltered is not None:
        return prefiltered

    summary = build_summary(frame_result, persistent_loss_cycles)
    user_prompt = build_user_prompt(summary)
    try:
        raw_output = llm_call(SYSTEM_PROMPT, user_prompt)
    except Exception:
        return "UNKNOWN"
    return parse_llm_output(raw_output)
