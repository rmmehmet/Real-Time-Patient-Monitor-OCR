# -*- coding: utf-8 -*-
"""
roles.py
========
Role taxonomy + the plain-data box types every role_classifier/ module
passes around. No geometry math here (see geometry.py) - just shapes.
"""
from dataclasses import dataclass
from enum import Enum
from typing import NamedTuple, Optional, Tuple

BBox = Tuple[float, float, float, float]  # (x1, y1, x2, y2), absolute px


class Role(str, Enum):
    CHROME = "CHROME"
    HEADER = "HEADER"
    VITAL_LABEL = "VITAL_LABEL"
    VITAL_VALUE = "VITAL_VALUE"
    ALARM_LIMIT = "ALARM_LIMIT"
    NBP_COMPONENT = "NBP_COMPONENT"  # Sys/Sys./Dia/Dia. keyword or a
    # ratio/mean box already consumed into a composite BP reading
    UNKNOWN = "UNKNOWN"


@dataclass(frozen=True)
class RawOCRBox:
    text: str
    confidence: float
    bbox: BBox


@dataclass
class ClassifiedBox:
    box: RawOCRBox
    role: Role
    canonical_label: Optional[str] = None


# Faz C (screen_events.py) plain-data types. Defined here, not in
# screen_events.py itself, to avoid a circular import: FrameResult
# (role_classifier/__init__.py) needs to type-annotate against these, and
# screen_events.py needs FrameResult as input - roles.py has zero
# dependencies on either, so both can import from it one-directionally.
class AlarmBanner(NamedTuple):
    vital: str
    banner_text: str


class ScreenLayout(NamedTuple):
    vitals: "frozenset"
    paused: bool


class ScreenChangeEvent(NamedTuple):
    lost_vitals: "frozenset"
    gained_vitals: "frozenset"
    pause_changed: bool
    now_paused: bool
