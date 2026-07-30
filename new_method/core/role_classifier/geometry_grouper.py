# -*- coding: utf-8 -*-
"""
geometry_grouper.py
====================
Proximity clustering (which numeric box "belongs" to which VITAL_LABEL) +
area-jump classification (which of a cluster's numbers is the big current
VITAL_VALUE vs. the small ALARM_LIMITs) - see the plan's fixture-1 HR/SpO2/
etCO2/Pulse/awRR/Tperi walkthrough for why area-jump beats a median-based
threshold (a median silently misclassifies whichever box happens to sit in
the middle of an odd-sized cluster).
"""
import re
from typing import Dict, List, Tuple

from geometry import box_area, label_candidate_distance
from roles import RawOCRBox

_NUMERIC_RE = re.compile(r"^\d+(\.\d+)?$")


def is_numeric_text(text: str) -> bool:
    return bool(_NUMERIC_RE.match(text.strip()))


def cluster_by_label(
    label_boxes: Dict[str, RawOCRBox], candidate_boxes: List[RawOCRBox], cluster_distance: float
) -> Dict[str, List[RawOCRBox]]:
    """Her adayi, geometry.label_candidate_distance'a gore en yakin label'a
    atar (adayin SOL-UST kosesi vs label'in MERKEZI - bilincli asimetri;
    gerekcenin tamami ve olculmus ornekler o helper'in docstring'inde).
    Buyuk bir value kutusu iki vital satiri arasindaki bosluktan daha uzun
    olabildigi icin kendi merkezi bir alt satirin label'ina kayar; fixture 1
    HR "83" bunun kanitidir.
    """
    clusters: Dict[str, List[RawOCRBox]] = {label: [] for label in label_boxes}
    for candidate in candidate_boxes:
        best_label, best_d = None, float("inf")
        for label, lbox in label_boxes.items():
            d = label_candidate_distance(candidate.bbox, lbox.bbox)
            if d < best_d:
                best_label, best_d = label, d
        if best_label is not None and best_d <= cluster_distance:
            clusters[best_label].append(candidate)
    return clusters


def classify_cluster(
    candidates: List[RawOCRBox], value_area_jump_ratio: float, skip_value_split: bool = False
) -> Tuple[List[RawOCRBox], List[RawOCRBox]]:
    numeric = [b for b in candidates if is_numeric_text(b.text)]
    if not numeric:
        return [], []
    if skip_value_split:
        return [], numeric

    by_area_desc = sorted(numeric, key=lambda b: box_area(b.bbox), reverse=True)
    if len(by_area_desc) == 1:
        return [by_area_desc[0]], []

    split_idx = 1  # default: only the single largest is the value
    for i in range(len(by_area_desc) - 1):
        area_a = box_area(by_area_desc[i].bbox)
        area_b = box_area(by_area_desc[i + 1].bbox)
        if area_b <= 0:
            continue
        if area_a / area_b >= value_area_jump_ratio:
            split_idx = i + 1
            break

    return by_area_desc[:split_idx], by_area_desc[split_idx:]
