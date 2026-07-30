# -*- coding: utf-8 -*-
"""
config/settings.py
===================
Every numeric threshold the role classifier uses, in one place, as RATIOS
(of frame width) rather than absolute pixels - see the plan's Global
Constraints. Callers multiply by the actual frame's width/height at
classification time (see role_classifier/__init__.py:classify_frame).
"""
import os
from dataclasses import dataclass

import yaml

_HERE = os.path.dirname(os.path.abspath(__file__))


@dataclass(frozen=True)
class Settings:
    # geometry_grouper: how far (relative to frame width) a numeric box can
    # be from a VITAL_LABEL box and still be considered "its" candidate.
    cluster_distance_ratio: float = 0.15
    # pairing.py's final global cap - slightly looser than the cluster
    # radius on purpose (it only tightens/dedups an already-clustered set,
    # never widens it beyond what geometry_grouper already considered).
    # Both sides now measure the SAME quantity (geometry.
    # label_candidate_distance: candidate top-left vs label center), so this
    # is deliberately only ~20% above cluster_distance_ratio instead of the
    # earlier 0.20, which had been picked while pairing.py still used the
    # much larger center-to-center distance. It must stay >=
    # cluster_distance_ratio so the global safety net can never reject a
    # pair that geometry_grouper already accepted. Measured headroom on the
    # fixtures: real label<->value distances are 0.014-0.037 of frame width.
    pairing_max_distance_ratio: float = 0.18
    # geometry_grouper: a cluster's numeric boxes are sorted by area
    # descending; the first area-ratio drop bigger than this splits
    # VITAL_VALUE (above) from ALARM_LIMIT (below).
    value_area_jump_ratio: float = 3.0
    # vocabulary_filter: rapidfuzz.fuzz.ratio threshold for CHROME/HEADER
    # word-list matching.
    vocabulary_fuzzy_threshold: float = 85.0
    # canonical_labels: rapidfuzz threshold below which a label-shaped text
    # is left unnormalized (None) rather than force-matched.
    label_normalize_threshold: float = 78.0
    # vocabulary_filter: threshold for the small bp_component_keywords list
    # (Sys/Sys./Dia/Dia.) - tighter than vocabulary_fuzzy_threshold since a
    # false match here would wrongly anchor an NBP block.
    bp_keyword_fuzzy_threshold: float = 90.0


SETTINGS = Settings()


def load_vocabulary(path: str = None) -> dict:
    path = path or os.path.join(_HERE, "vocabulary.yaml")
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_expected_vitals(path: str = None) -> dict:
    path = path or os.path.join(_HERE, "expected_vitals.yaml")
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return data["vitals"]
