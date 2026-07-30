# -*- coding: utf-8 -*-
"""
geometry_grouper.py
====================
Proximity clustering (which numeric box "belongs" to which VITAL_LABEL) +
label-anchored classification (which of a cluster's numbers is the big
current VITAL_VALUE vs. the small ALARM_LIMITs) - see classify_cluster's
own docstring for why this is anchored to the label's area rather than
compared candidate-to-candidate (a cluster-internal jump has no reliable
reference when only alarm limits are present and no real value that frame).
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
    candidates: List[RawOCRBox], label_area: float, min_value_to_label_ratio: float, skip_value_split: bool = False
) -> Tuple[List[RawOCRBox], List[RawOCRBox]]:
    """Splits a cluster's numeric candidates into (value_candidates,
    limit_candidates), anchored to the cluster's own VITAL_LABEL area
    rather than comparing candidates to each other.

    Why label-anchored: the old cluster-internal area-jump silently
    defaulted to "the single biggest box is the value" whenever no jump was
    found - which is exactly what happens when a cluster has ONLY 1-2
    alarm-limit boxes and no real current-value reading that frame (no
    trustworthy internal reference to jump from). Confirmed on real video:
    an NBP cluster left with just its two alarm limits ("160"/"90", area
    ratio only 1.70 - below any reasonable jump threshold) got its bigger
    limit ("160") force-promoted to VITAL_VALUE with status OK. Anchoring to
    the label instead never needs an internal jump - a label is always
    present and its size is stable regardless of how many candidates ended
    up in its cluster.

    Why single-candidate clusters skip the ratio check entirely: some
    monitors render a label in a font nearly as large as its own value
    (measured on fixture 3: MAP's label/value area ratio is only 1.04, RR's
    is 2.10 - both far below any ratio that would also safely reject a bare
    alarm-limit-only cluster elsewhere). The bug this function fixes always
    involves 2+ candidates (you need at least the label's real value AND
    at least one alarm limit "competing" for the single-biggest slot, or -
    the NBP case - 2+ limits with nothing else); a lone candidate has no
    competitor for the role, so it's kept as VITAL_VALUE unconditionally,
    exactly as before this fix.

    When 2+ candidates exist: any candidate whose own area is at least
    `min_value_to_label_ratio` times `label_area` qualifies; the single
    LARGEST qualifying candidate becomes the value (multi-value cases like
    SYS/DIA/MAP are handled entirely through
    pattern_filter.build_bp_composites instead, via `skip_value_split` -
    this generic path only ever picks one). If NO candidate qualifies, no
    value is forced - ALL numeric candidates become limit_candidates, and
    the caller (classify_frame) reports VitalStatus.NO_VALUE instead of a
    silently wrong OK reading.
    """
    numeric = [b for b in candidates if is_numeric_text(b.text)]
    if not numeric:
        return [], []
    if skip_value_split:
        return [], numeric
    if len(numeric) == 1:
        return [numeric[0]], []

    qualified = [
        b for b in numeric
        if label_area > 0 and box_area(b.bbox) / label_area >= min_value_to_label_ratio
    ]
    if not qualified:
        return [], numeric

    best = max(qualified, key=lambda b: box_area(b.bbox))
    limits = [b for b in numeric if id(b) != id(best)]
    return [best], limits
