# -*- coding: utf-8 -*-
"""
roi_merge/matching.py
=======================
Rule 3: greedy nearest-neighbor, one-to-one pairing of labels with values.
"""

import math
from typing import List, Optional, Sequence, Tuple

from .regions import RoiBox

# Optional cap (pixels) on label<->value center distance; None = no cap.
DEFAULT_MAX_MATCH_DISTANCE = None


def match_labels_with_values(
    labels: Sequence[RoiBox],
    values: Sequence[RoiBox],
    max_distance: Optional[float] = DEFAULT_MAX_MATCH_DISTANCE,
) -> List[Tuple[RoiBox, RoiBox]]:
    """Pairs each label with its nearest value by center-to-center Euclidean
    distance, closest pair first, greedily - a label or value already used
    is never reused, so two labels can never both claim the same value.
    `max_distance`, if given, rejects a pairing whose nearest candidate is
    still too far to plausibly be the same field's value.
    """
    if not labels or not values:
        return []

    candidates = []
    for li, label in enumerate(labels):
        for vi, value in enumerate(values):
            distance = math.hypot(label.center_x - value.center_x, label.center_y - value.center_y)
            if max_distance is None or distance <= max_distance:
                candidates.append((distance, li, vi))
    candidates.sort(key=lambda c: c[0])

    matched_labels: set = set()
    matched_values: set = set()
    pairs: List[Tuple[RoiBox, RoiBox]] = []
    for _distance, li, vi in candidates:
        if li in matched_labels or vi in matched_values:
            continue
        matched_labels.add(li)
        matched_values.add(vi)
        pairs.append((labels[li], values[vi]))
    return pairs
