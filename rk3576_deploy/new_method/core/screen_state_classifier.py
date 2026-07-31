# -*- coding: utf-8 -*-
"""
screen_state_classifier.py
===========================
Faz C (revised): text-based screen-state classification, triggered ONLY when
core/screen_tracker.py's ReferenceLossTracker reports a PERSISTENT reference
loss (default: 3 consecutive verify-quorum failures, ~15s at
verify_interval_sec's default). Replaces the earlier image-based VLM
(Florence-2, core/bootstrap_vlm.py, now removed) - VERIFY already runs a
full classify_frame() every cycle, producing the same words+roles a VLM
would have had to re-derive from pixels, so this is free, monitor-brand-
independent input a small text LLM can classify directly.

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
    "NORMAL_VITALS",
    "MENU_OR_SETTINGS",
    "ALARM_OR_WARNING_BANNER",
    "TREND_GRAPH_VIEW",
    "UNKNOWN",
)

SYSTEM_PROMPT = (
    "Sen bir hasta monitörü ekran durumu sınıflandırıcısısın. Sana ekrandan\n"
    "okunan kelimeler ve rolleri verilecek. SADECE şu 5 kategoriden birini,\n"
    "başka hiçbir metin eklemeden, tek kelime olarak döndür:\n"
    "NORMAL_VITALS, MENU_OR_SETTINGS, ALARM_OR_WARNING_BANNER, TREND_GRAPH_VIEW, UNKNOWN\n"
    "Klinik yorum yapma, tahsis edilen 5 kategori dışında bir şey üretme."
)

# Cheap rule-based pre-filter (checked BEFORE ever calling the LLM) - if
# chrome is dominated by known menu/settings vocabulary and no vital is
# currently reading OK, it's confidently MENU_OR_SETTINGS without spending
# an LLM call on it.
_MENU_CHROME_WORDS = {"trends", "graph", "setup", "alarms"}


def build_summary(frame_result: FrameResult, persistent_loss_cycles: int) -> dict:
    """FrameResult -> the small JSON-able dict the LLM actually sees. No
    absolute pixels, no monitor-specific fields - just words and roles
    (see the design doc's "Girdi Formatı")."""
    return {
        "chrome_words": list(frame_result.chrome),
        "header_words": list(frame_result.header),
        "vitals_status": {name: v["status"] for name, v in frame_result.vitals.items()},
        "unknown_words": [box.text for box in frame_result.unknown],
        "persistent_loss_cycles": persistent_loss_cycles,
    }


def build_user_prompt(summary: dict) -> str:
    return json.dumps(summary, ensure_ascii=False)


def cheap_prefilter(frame_result: FrameResult) -> Optional[str]:
    """Returns "MENU_OR_SETTINGS" if chrome is menu-word-dominated and no
    vital is currently OK; None otherwise (caller must fall through to the
    LLM)."""
    if not frame_result.chrome:
        return None
    menu_word_count = sum(1 for word in frame_result.chrome if word.strip().lower() in _MENU_CHROME_WORDS)
    if menu_word_count == 0 or menu_word_count < len(frame_result.chrome) / 2:
        return None
    any_vital_ok = any(v.get("status") == "OK" for v in frame_result.vitals.values())
    if any_vital_ok:
        return None
    return "MENU_OR_SETTINGS"


def parse_llm_output(raw_text: str) -> str:
    """Exact match (case/whitespace-insensitive) against CATEGORIES, or
    "UNKNOWN" for anything else - extra words, wrong category name, empty
    output. Never raises."""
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
