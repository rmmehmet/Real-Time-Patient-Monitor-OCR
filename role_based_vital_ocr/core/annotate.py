# -*- coding: utf-8 -*-
"""
annotate.py
===========
Draws a simple vitals overlay panel for `--display` mode. FrameResult
doesn't carry per-vital bboxes (Faz A's role_classifier never needed them
past classification), so this draws a text panel in the corner rather than
boxes on the actual on-screen digits.
"""
from typing import Dict, Optional

import cv2

_STATUS_COLOR = {
    "OK": (0, 220, 0),
    "NO_SIGNAL": (0, 165, 255),
    "NO_CUFF": (0, 165, 255),
    "NO_VALUE": (0, 215, 255),  # yellow - classifier declined to guess, distinct from red UNKNOWN
    "UNKNOWN": (0, 0, 255),
}
_FONT = cv2.FONT_HERSHEY_SIMPLEX
_FONT_SCALE = 0.6
_FONT_THICKNESS = 2
_LINE_HEIGHT = 26
_PANEL_MARGIN = 10


def _draw_backed_lines(frame, lines, top_left) -> None:
    """Draws a solid black backing rectangle sized to fit `lines`
    (a list of (text, color) tuples) then the text on top - guarantees
    legibility regardless of what's behind it in the video (plain
    cv2.putText with no backing is invisible against light/busy footage,
    which is what made the FPS line unreadable before this)."""
    if not lines:
        return
    x0, y0 = top_left
    text_widths = [cv2.getTextSize(text, _FONT, _FONT_SCALE, _FONT_THICKNESS)[0][0] for text, _color in lines]
    panel_width = max(text_widths) + _PANEL_MARGIN * 2
    panel_height = _LINE_HEIGHT * len(lines) + _PANEL_MARGIN
    cv2.rectangle(frame, (x0, y0), (x0 + panel_width, y0 + panel_height), (0, 0, 0), -1)

    y = y0 + _PANEL_MARGIN + 16
    for text, color in lines:
        cv2.putText(frame, text, (x0 + _PANEL_MARGIN, y), _FONT, _FONT_SCALE, color, _FONT_THICKNESS)
        y += _LINE_HEIGHT


def draw_vitals_panel(frame, vitals: Dict[str, dict]) -> None:
    """Draws one line per vital ("label: value unit [status]") in a backed
    panel starting at the frame's top-left corner, color-coded by
    VitalStatus. Mutates `frame` in place."""
    lines = []
    for label in sorted(vitals):
        info = vitals[label]
        value = info.get("value")
        unit = info.get("unit")
        status = info.get("status", "UNKNOWN")
        text = f"{label}: {value if value is not None else '-'}"
        if unit:
            text += f" {unit}"
        if status != "OK":
            text += f" [{status}]"
        lines.append((text, _STATUS_COLOR.get(status, (255, 255, 255))))
    _draw_backed_lines(frame, lines, top_left=(0, 0))


def draw_alarm_and_llm_panel(frame, vitals: Dict[str, dict], screen_mode_hint: Optional[str]) -> None:
    """Backed two-line panel in the top-right corner (the one corner left
    free by draw_vitals_panel's top-left and draw_status_line's
    bottom-left): active alarms (from detect_alarm_severity, surfaced here
    as a standalone summary - it's otherwise buried inline in each vital's
    own [ALARM_HIGH]/[ALARM_LOW] tag in the vitals panel) and Faz C's LLM
    screen_mode_hint (otherwise never shown in the GUI, only in main.py's
    console line). Mutates `frame` in place."""
    alarms = [
        f"{label} {info['status'].split('_', 1)[1]}"
        for label, info in sorted(vitals.items())
        if info.get("status") in ("ALARM_HIGH", "ALARM_LOW")
    ]
    alarms_text = "ALARMS: " + (", ".join(alarms) if alarms else "none")
    alarms_color = _STATUS_COLOR["UNKNOWN"] if alarms else _STATUS_COLOR["OK"]
    mode_text = f"SCREEN MODE: {screen_mode_hint if screen_mode_hint is not None else '-'}"
    lines = [(alarms_text, alarms_color), (mode_text, (255, 255, 255))]

    text_widths = [cv2.getTextSize(text, _FONT, _FONT_SCALE, _FONT_THICKNESS)[0][0] for text, _color in lines]
    panel_width = max(text_widths) + _PANEL_MARGIN * 2
    frame_width = frame.shape[1]
    _draw_backed_lines(frame, lines, top_left=(frame_width - panel_width, 0))


def draw_status_line(frame, text: str) -> None:
    """Single backed status line (e.g. FPS/pause) at the bottom-left
    corner."""
    h = frame.shape[0]
    _draw_backed_lines(frame, [(text, (255, 255, 255))], top_left=(0, h - _LINE_HEIGHT - _PANEL_MARGIN))
