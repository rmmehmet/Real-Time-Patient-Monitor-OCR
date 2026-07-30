# -*- coding: utf-8 -*-
"""
units_status.py
================
VitalStatus is the single place every "this vital isn't a plain OK numeric
reading right now" case funnels through - a monitor showing 'X' where a
number should be, or "No Cuff" instead of an NBP reading, are not OCR
failures, they're the monitor's own status. See the plan's project brief
Aşama 1.7 for why this must be one enum, not scattered if/else branches.
"""
from enum import Enum
from typing import List, Optional

from geometry import box_center, distance
from roles import RawOCRBox

_NO_SIGNAL_TOKENS = {"x"}
_UNIT_TOKENS = {"kpa", "mmhg", "%"}


class VitalStatus(str, Enum):
    OK = "OK"
    NO_SIGNAL = "NO_SIGNAL"
    NO_CUFF = "NO_CUFF"
    UNKNOWN = "UNKNOWN"


def is_no_signal_token(text: str) -> bool:
    return text.strip().lower() in _NO_SIGNAL_TOKENS


def is_unit_token(text: str) -> bool:
    return text.strip().lower() in _UNIT_TOKENS


def attach_unit(value_box: Optional[RawOCRBox], nearby_boxes: List[RawOCRBox], cluster_distance: float) -> Optional[str]:
    if value_box is None:
        return None
    vc = box_center(value_box.bbox)
    best_text, best_d = None, float("inf")
    for box in nearby_boxes:
        if not is_unit_token(box.text):
            continue
        d = distance(vc, box_center(box.bbox))
        if d <= cluster_distance and d < best_d:
            best_text, best_d = box.text.strip(), d
    return best_text


def resolve_status(value_box: Optional[RawOCRBox], cluster_boxes: List[RawOCRBox], no_cuff: bool = False) -> VitalStatus:
    if value_box is not None:
        return VitalStatus.OK
    if no_cuff:
        return VitalStatus.NO_CUFF
    if any(is_no_signal_token(b.text) for b in cluster_boxes):
        return VitalStatus.NO_SIGNAL
    return VitalStatus.UNKNOWN
