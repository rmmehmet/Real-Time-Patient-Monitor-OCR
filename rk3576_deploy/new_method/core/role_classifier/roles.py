# -*- coding: utf-8 -*-
"""
roles.py
========
Role taxonomy + the plain-data box types every role_classifier/ module
passes around. No geometry math here (see geometry.py) - just shapes.
"""
from dataclasses import dataclass
from enum import Enum
from typing import Optional, Tuple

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
