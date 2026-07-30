# -*- coding: utf-8 -*-
"""
pairing.py
==========
Final label<->value one-to-one assignment, strictly capped at
max_distance (no unbounded fallback - see the plan's Global Constraints
and the project brief's explicit "max_distance ZORUNLU" requirement).
geometry_grouper.py already pre-filtered candidates per label by proximity;
this is the global safety net that (a) enforces the cap even if a caller
passes a looser candidate set, and (b) guarantees no single value box ends
up backing two different labels.
"""
from typing import Dict, List, Tuple

from geometry import label_candidate_distance
from roles import RawOCRBox


def pair_labels_to_values(
    label_boxes: Dict[str, RawOCRBox],
    value_candidates_by_label: Dict[str, List[RawOCRBox]],
    max_distance: float,
) -> Tuple[Dict[str, RawOCRBox], List[str]]:
    scored = []
    for label, candidates in value_candidates_by_label.items():
        label_box = label_boxes[label]
        for candidate in candidates:
            # geometry.label_candidate_distance ile ayni metrik: aday value
            # kutusunun SOL-USTU vs label'in MERKEZI. Clustering ve
            # BP-anchoring ile ayni olcuyu kullanmak zorunlu - aksi halde bu
            # global emniyet agi, upstream clustering'in kabul ettigi bir
            # esleşmeyi farkli bir olcuye gore reddedebilir veya bir
            # cluster'da birden fazla VITAL_VALUE adayi oldugunda yanlis
            # olani secebilir (gerekce: helper'in docstring'i).
            d = label_candidate_distance(candidate.bbox, label_box.bbox)
            if d <= max_distance:
                scored.append((d, label, candidate))
    scored.sort(key=lambda item: item[0])

    result: Dict[str, RawOCRBox] = {}
    used_value_ids = set()
    for _distance_value, label, candidate in scored:
        if label in result:
            continue
        if id(candidate) in used_value_ids:
            continue
        result[label] = candidate
        used_value_ids.add(id(candidate))

    unmatched = [label for label in value_candidates_by_label if label not in result]
    return result, unmatched
