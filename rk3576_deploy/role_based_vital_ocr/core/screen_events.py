# -*- coding: utf-8 -*-
"""
screen_events.py
================
Faz C: lightweight, monitor-independent screen-level event detection on
top of Faz A (role classifier) + Faz B (screen tracking) - see
docs/superpowers/specs/2026-07-31-phase-c-screen-events-design.md for the
full design. Two pure functions, no I/O, no shared state:

    detect_alarm_banner(frame_result, expected_vitals) -> List[AlarmBanner]
    detect_screen_change(old_layout, new_layout) -> Optional[ScreenChangeEvent]

Deliberately does NOT read numeric alarm-limit thresholds or compare them
against the current value - that is a separate, already-built feature in
pc_pipeline/ (a different, older project), not ported here. See the design
doc's "Out of scope" section.
"""
from typing import List, Optional

from canonical_labels import normalize_label
from role_classifier import FrameResult
from roles import AlarmBanner, ScreenChangeEvent, ScreenLayout


def detect_alarm_banner(frame_result: FrameResult, expected_vitals: dict) -> List[AlarmBanner]:
    """Scans frame_result.unknown for text that normalizes to a real vital
    name. Faz A's own label tie-break logic (role_classifier/__init__.py's
    candidates_by_canonical handling) already leaves a duplicate/banner
    rendering of a vital's name (e.g. "** Tperi") in `unknown` once the
    real label wins the slot - this reads that existing signal, no
    classify_frame changes needed."""
    banners = []
    for box in frame_result.unknown:
        canonical = normalize_label(box.text, expected_vitals)
        if canonical is not None:
            banners.append(AlarmBanner(vital=canonical, banner_text=box.text))
    return banners


_PAUSE_CHROME_WORDS = {"pause", "freeze"}


def is_paused(frame_result: FrameResult) -> bool:
    """"Pause"/"Freeze" present in frame_result.chrome (case-insensitive).
    Internal helper (also used to build a ScreenLayout, not exported as its
    own per-frame alarm signal - see detect_screen_change).

    Known limitation (documented in the design doc, not a defect): OCR only
    sees text, never a button's highlight/color, so this can't distinguish
    a genuinely-active pause state from a statically-present button-bar
    label reading "Pause" every frame. Folding it into detect_screen_change
    (which only reports a `pause_changed` flip, not raw presence) means a
    static label never produces a false event - but if the label really is
    static on a given monitor, pause_changed may simply never fire."""
    return any(word.strip().lower() in _PAUSE_CHROME_WORDS for word in frame_result.chrome)


def detect_screen_change(old: Optional[ScreenLayout], new: ScreenLayout) -> Optional[ScreenChangeEvent]:
    """None if `old` is None (first-ever observation, nothing to compare
    against yet) or if nothing about the layout changed. Otherwise a
    ScreenChangeEvent describing exactly what changed: which vitals were
    lost/gained (plain set difference - vital VALUES are irrelevant here,
    only presence/absence) and whether the paused flag flipped."""
    if old is None:
        return None
    lost = old.vitals - new.vitals
    gained = new.vitals - old.vitals
    pause_changed = old.paused != new.paused
    if not lost and not gained and not pause_changed:
        return None
    return ScreenChangeEvent(
        lost_vitals=lost, gained_vitals=gained,
        pause_changed=pause_changed, now_paused=new.paused,
    )
