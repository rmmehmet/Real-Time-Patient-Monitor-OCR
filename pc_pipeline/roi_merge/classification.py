# -*- coding: utf-8 -*-
"""
roi_merge/classification.py
=============================
Rule 2: splits one spatial cluster's boxes into (value_candidates,
label_candidates) by the biggest proportional area jump.
"""

from typing import List, Sequence, Tuple

from .regions import RoiBox

# Minimum proportional jump (bigger_area / smaller_area) required to accept
# a label/value split at all - true splits show 4-6x jumps on real footage,
# vs <2x between two same-role boxes (two labels, or two values).
DEFAULT_VALUE_AREA_RATIO = 3.0


def classify_value_label_rois(
    rois: Sequence[RoiBox], value_area_ratio: float = DEFAULT_VALUE_AREA_RATIO
) -> Tuple[List[RoiBox], List[RoiBox]]:
    """Sorts one cluster's boxes by area and finds the single biggest
    proportional jump between consecutive areas - everything below it is a
    label, everything at/above it is a value (supports several label+value
    pairs per cluster, e.g. SYS/DIA/MAP at once). A fixed ratio against the
    median doesn't work (a longer label string can slip past it), so this
    adapts per cluster instead.

    Returns:
        ([], all_as_labels) if the biggest jump doesn't clear
        `value_area_ratio`, or the cluster has fewer than 2 boxes.
    """
    if len(rois) < 2:
        return [], list(rois)

    ordered = sorted(rois, key=lambda r: r.area)
    best_gap_ratio = 1.0
    best_split = len(ordered)  # no acceptable split -> everything is a label
    for i in range(1, len(ordered)):
        prev_area = ordered[i - 1].area
        if prev_area <= 0:
            continue
        gap_ratio = ordered[i].area / prev_area
        if gap_ratio > best_gap_ratio:
            best_gap_ratio = gap_ratio
            best_split = i

    if best_gap_ratio < value_area_ratio:
        return [], list(ordered)

    labels = ordered[:best_split]
    values = ordered[best_split:]
    return values, labels
