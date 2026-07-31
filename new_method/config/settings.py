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
    # geometry_grouper.classify_cluster: when a cluster has 2+ numeric
    # candidates, a candidate must be at least this many times bigger than
    # its OWN VITAL_LABEL's box area to qualify as VITAL_VALUE - anchored to
    # the label (stable, always present) instead of comparing candidates to
    # each other (fragile: a cluster with only 1-2 alarm-limit boxes and no
    # real value has no reliable internal reference, which is exactly what
    # let a NBP alarm-limit ("160") get silently promoted to VITAL_VALUE
    # before this fix). Calibrated against real value/label and
    # limit/label area ratios measured across all 3 fixtures: real
    # multi-candidate-cluster values range 3.20-20.79x their label; real
    # alarm limits range 0.11-1.28x - 2.5 sits in the wide gap between them.
    # Single-candidate clusters skip this check entirely (see
    # classify_cluster's docstring) - some monitors render a label in a
    # font nearly as large as its own value (fixture 3's MAP: ratio 1.04),
    # so this ratio only discriminates when there's more than one
    # candidate to choose among in the first place.
    min_value_to_label_ratio: float = 2.5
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

    # --- Faz B: core/screen_tracker.py ---
    # How many CONSECUTIVE cold-mode frames must report the exact same set
    # of confidently-read vitals before a reference is locked. An unstable
    # startup (still loading, a frame mid-transition) must never lock a bad
    # reference - see try_build_reference's docstring for why this counts
    # the empirically-observed stable label SET rather than requiring a
    # hardcoded expected-vitals list (this project's alias table spans 3
    # different monitor brands at once; no single list of "the" expected
    # vitals would ever all appear together on one real screen).
    reference_lock_frames: int = 3
    # Once tracking, how often (wall-clock seconds) to spend one frame on a
    # full re-detect + label-only re-recognize to confirm the layout hasn't
    # changed, instead of trusting the locked reference forever.
    verify_interval_sec: float = 5.0
    # verify_reference: fraction of the reference's OWN labels that must
    # still read back correctly (by canonical_labels.normalize_label,
    # tolerant of OCR noise) for the layout to be judged unchanged.
    label_match_quorum_ratio: float = 0.7

    # --- Faz C: core/screen_state_classifier.py ---
    # How many CONSECUTIVE verify-quorum failures (screen_tracker.
    # ReferenceLossTracker.on_verify_failed) before the screen-state LLM
    # classifier is triggered. Expressed as a cycle COUNT, not a fixed
    # second value, so the effective wall-clock threshold
    # (verify_interval_sec * persistent_loss_cycles, ~15s at defaults)
    # automatically stays proportional if verify_interval_sec is ever
    # retuned - a single lost verify is expected noise (a stale label
    # briefly misreading), only a PERSISTENT loss is worth the LLM's cost.
    persistent_loss_cycles: int = 3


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
