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
from pattern_filter import is_placeholder_text
from roles import RawOCRBox

_NO_SIGNAL_TOKENS = {"x"}
_UNIT_TOKENS = {"kpa", "mmhg", "%"}


class VitalStatus(str, Enum):
    OK = "OK"
    NO_SIGNAL = "NO_SIGNAL"
    NO_CUFF = "NO_CUFF"
    # The classifier itself chose not to force a value - either the
    # monitor showed an explicit placeholder ("--"/"N/A"), or a cluster had
    # 2+ numeric candidates but none was big enough (relative to its own
    # label) to trust as VITAL_VALUE (see geometry_grouper.classify_cluster).
    # Distinct from NO_SIGNAL, which is the monitor's own report via a
    # token like 'X' - NO_VALUE is this classifier declining to guess.
    NO_VALUE = "NO_VALUE"
    UNKNOWN = "UNKNOWN"
    # Faz C (guncelleme 2): pattern_filter.detect_alarm_severity's
    # deterministic result, overwritten onto an OTHERWISE-already-resolved
    # vital's status (see role_classifier/__init__.py:classify_frame) - the
    # vital's own value reading is UNCHANGED, this is purely an additional
    # severity flag. Never produced by resolve_status() itself.
    ALARM_HIGH = "ALARM_HIGH"
    ALARM_LOW = "ALARM_LOW"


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


def resolve_status(
    value_box: Optional[RawOCRBox],
    cluster_boxes: List[RawOCRBox],
    no_cuff: bool = False,
    rejected_numeric: bool = False,
) -> VitalStatus:
    """`rejected_numeric` is True when classify_cluster saw 2+ numeric
    candidates but none cleared min_value_to_label_ratio - the classifier
    actively declined to force a value, which is NO_VALUE even if one of
    those rejected candidates happens to also look like nothing in
    particular otherwise."""
    if value_box is not None:
        return VitalStatus.OK
    if no_cuff:
        return VitalStatus.NO_CUFF
    if rejected_numeric or any(is_placeholder_text(b.text) for b in cluster_boxes):
        return VitalStatus.NO_VALUE
    if any(is_no_signal_token(b.text) for b in cluster_boxes):
        return VitalStatus.NO_SIGNAL
    return VitalStatus.UNKNOWN
