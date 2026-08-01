# -*- coding: utf-8 -*-
"""
pattern_filter.py
==================
Regex/semantic-pattern recognition: date-time headers, NBP-style
"Auto/min" header lines, generic mixed-alnum ID codes, and the sys/dia
ratio + parenthesized-mean pattern shared by NBP/ABP/PAP-style composite
readings.
"""
import re
from typing import Dict, List, Optional, Sequence, Set, Tuple

from geometry import box_center, distance, label_candidate_distance
from roles import RawOCRBox
from vocabulary_filter import is_bp_keyword

_NBP_AUTO_RE = re.compile(r"(?i)nbp.*auto.*\d{1,2}:\d{2}\s*(am|pm)?")
_DATETIME_RE = re.compile(r"\d{1,2}/\d{1,2}/\d{2,4}\s+\d{1,2}:\d{2}\s*(am|pm)?", re.I)
_TIME_ONLY_RE = re.compile(r"^\d{1,2}:\d{2}\s*(am|pm)?$", re.I)
_ID_CODE_RE = re.compile(r"^(?=.*[A-Za-z])(?=.*\d)[A-Za-z0-9]{4,8}$")
_NO_CUFF_RE = re.compile(r"(?i)no\s*cuff")
_PLACEHOLDER_RE = re.compile(r"^(?:[\-\.]{2,}|n/?a)$", re.I)

RATIO_RE = re.compile(r"^\d{2,3}\s*/\s*\d{2,3}$")
MEAN_RE = re.compile(r"^\(\s*\d{1,3}\s*\)$")


def classify_header_pattern(text: str) -> bool:
    t = text.strip()
    return bool(_NBP_AUTO_RE.search(t) or _DATETIME_RE.search(t) or _TIME_ONLY_RE.match(t))


def is_placeholder_text(text: str) -> bool:
    """True for a monitor's own "no reading" placeholder ("--", "---",
    "..", "N/A", "NA") - distinct from is_no_signal_token's 'X' (see
    units_status.py's VitalStatus.NO_VALUE vs NO_SIGNAL). Never numeric
    (is_numeric_text's `^\\d+(\\.\\d+)?$` requires at least one digit), so a
    placeholder box always rides along as a non-numeric member of its
    cluster - classify_frame checks for it the same way it checks for a
    no-signal token, just mapped to a different status."""
    return bool(_PLACEHOLDER_RE.match(text.strip()))


def is_id_code(text: str) -> bool:
    return bool(_ID_CODE_RE.match(text.strip()))


def is_ratio_box(text: str) -> bool:
    return bool(RATIO_RE.match(text.strip()))


def is_mean_box(text: str) -> bool:
    return bool(MEAN_RE.match(text.strip()))


def has_no_cuff_indicator(boxes: Sequence[RawOCRBox]) -> bool:
    return any(_NO_CUFF_RE.search(b.text) for b in boxes)


def build_bp_composites(
    boxes: List[RawOCRBox],
    vital_label_boxes: Dict[str, RawOCRBox],
    vocabulary: dict,
    cluster_distance: float,
) -> Tuple[Dict[str, str], Dict[str, Tuple[RawOCRBox, Optional[RawOCRBox]]], Set[int]]:
    """Finds every ratio-box ("122/80") and attaches it to the nearest
    known VITAL_LABEL within cluster_distance; if none is close enough,
    falls back to treating a nearby bp_component_keyword ("Sys"/"Sys.") as
    a synthetic "NBP" anchor - the one monitor block that has no plain
    text label of its own. Each mean-box ("(94)") then attaches to
    whichever ratio-box is geometrically nearest to IT (not to the label
    directly - see the plan's fixture-2 ABP/PAP walkthrough for why this
    ordering matters when two BP blocks sit close together).

    Returns:
      - {canonical_label: "sys/dia (mean)"}
      - {canonical_label: (ratio_box, mean_box_or_None)} - the actual boxes
        that produced each composite's text, needed by
        core/screen_tracker.py to re-crop+recognize exactly these two boxes
        every tracking frame instead of re-running full detection (see the
        Faz B plan's reference-building step).
      - {id(box), ...} of every ratio/mean/bp-keyword box that was consumed
        into a composite - the caller must exclude these from further
        generic numeric clustering.
    """
    ratio_boxes = [b for b in boxes if is_ratio_box(b.text)]
    mean_boxes = [b for b in boxes if is_mean_box(b.text)]
    sys_keyword_boxes = [b for b in boxes if is_bp_keyword(b.text, vocabulary)]

    consumed: Set[int] = set()
    ratio_anchor: Dict[int, str] = {}  # id(ratio_box) -> canonical label

    for ratio in ratio_boxes:
        rc = box_center(ratio.bbox)
        # ratio -> VITAL_LABEL: geometry.label_candidate_distance (ratio
        # kutusunun SOL-USTU vs label'in MERKEZI). Bir BP ratio ("125/84")
        # kendi label'inin ALTINDA/SAGINDA buyuk fontla cizilir, bu yuzden
        # kendi merkezi bir alt satirin label'ina daha yakin dusebilir -
        # fixture-2 "24/10" ve fixture-3 "115/81" bunun olculmus ornekleri
        # (rakamlar helper'in docstring'inde).
        best_label, best_d = None, float("inf")
        for label, lbox in vital_label_boxes.items():
            d = label_candidate_distance(ratio.bbox, lbox.bbox)
            if d < best_d:
                best_label, best_d = label, d
        if best_label is not None and best_d <= cluster_distance:
            ratio_anchor[id(ratio)] = best_label
            consumed.add(id(ratio))
            continue
        # Fallback: nearest bp_component_keyword acts as an "NBP" anchor -
        # NBP has no plain text label of its own on most monitors. This one
        # stays center-to-center: a Sys/Dia keyword sits on the SAME row as
        # the ratio (to its left), not on the row above, so the vertical
        # drag described above does not apply.
        best_kw, best_kwd = None, float("inf")
        for kw in sys_keyword_boxes:
            d = distance(rc, box_center(kw.bbox))
            if d < best_kwd:
                best_kw, best_kwd = kw, d
        if best_kw is not None and best_kwd <= cluster_distance:
            ratio_anchor[id(ratio)] = "NBP"
            consumed.add(id(ratio))
            consumed.add(id(best_kw))

    mean_for_ratio: Dict[int, RawOCRBox] = {}  # id(ratio_box) -> mean box
    for mean in mean_boxes:
        mc = box_center(mean.bbox)
        best_ratio, best_d = None, float("inf")
        for ratio in ratio_boxes:
            if id(ratio) not in ratio_anchor:
                continue
            d = distance(mc, box_center(ratio.bbox))
            if d < best_d:
                best_ratio, best_d = ratio, d
        if best_ratio is not None and best_d <= cluster_distance:
            mean_for_ratio[id(best_ratio)] = mean
            consumed.add(id(mean))

    composites: Dict[str, str] = {}
    composite_boxes: Dict[str, Tuple[RawOCRBox, Optional[RawOCRBox]]] = {}
    for ratio in ratio_boxes:
        label = ratio_anchor.get(id(ratio))
        if label is None:
            continue
        mean = mean_for_ratio.get(id(ratio))
        text = ratio.text.strip()
        if mean is not None:
            text = f"{text} {mean.text.strip()}"
        composites[label] = text
        composite_boxes[label] = (ratio, mean)

    return composites, composite_boxes, consumed


_HIGH_SEVERITY_WORDS = {"high", "hi"}
_LOW_SEVERITY_WORDS = {"low", "lo"}
_DECORATIVE_CHARS_RE = re.compile(r"[^a-z0-9]")


def _strip_decorative_chars(text: str) -> str:
    """Drops anything that isn't a letter/digit - monitors render an alarm
    banner's label with decorative marks glued on (e.g. "** Tperi High"),
    same shape screen_events.py::detect_alarm_banner already tolerates via
    normalize_label's fuzzy matching. Not monitor-specific: any punctuation/
    symbol is treated as noise, not just "*"."""
    return _DECORATIVE_CHARS_RE.sub("", text.strip().lower())


def _is_decorative_token(token: str) -> bool:
    """True for a whitespace-split token with no letters/digits at all
    (e.g. "**", "--") - a real monitor alarm banner wraps BOTH sides
    ("** Tperi High **"), not just the label side, so these have to be
    dropped wherever they land, not just stripped from a label prefix."""
    return not any(ch.isalnum() for ch in token)


def strip_trailing_severity_word(text: str, vocabulary: dict) -> str:
    """If `text` ends with a known alarm_severity_word (e.g. "Tperi High"),
    returns just the label-shaped prefix ("Tperi") - lets
    canonical_labels.normalize_label still recognize the real vital label
    despite OCR having read it combined with its severity word in one box.
    The severity itself is recovered separately, by detect_alarm_severity's
    own combined-string branch (below), which needs this exact label to
    already be a real VITAL_LABEL (label_boxes) to attach to - see
    role_classifier/__init__.py:classify_frame's step 4."""
    severity_words = {w.strip().lower() for w in vocabulary.get("alarm_severity_words", [])}
    tokens = text.strip().split()
    if len(tokens) >= 2 and tokens[-1].strip().lower() in severity_words:
        return " ".join(tokens[:-1])
    return text


def _severity_from_word(word: str) -> Optional[str]:
    lowered = word.strip().lower()
    if lowered in _HIGH_SEVERITY_WORDS:
        return "HIGH"
    if lowered in _LOW_SEVERITY_WORDS:
        return "LOW"
    return None


def detect_alarm_severity(
    boxes: List[RawOCRBox],
    label_boxes: Dict[str, RawOCRBox],
    vocabulary: dict,
    cluster_distance: float,
) -> Dict[str, str]:
    """Finds an alarm-severity word (config/vocabulary.yaml's
    alarm_severity_words - "High"/"Low"/"Hi"/"Lo") and attaches it to the
    vital label it belongs to, returning {canonical_label: "HIGH"|"LOW"}.
    Deterministic, monitor-independent - the actual alarm-severity value
    read directly off-screen, not inferred by an LLM (see Faz C's
    screen_state_classifier.py, which is deliberately NOT asked this
    question anymore).

    Handles both real fixture patterns, same as build_bp_composites'
    ratio/keyword anchoring:
      - a single OCR box reading "<label> <severity>" combined (e.g.
        "Tperi High", or an alarm banner wrapped in decorative marks on
        BOTH sides, "** Tperi High **") - decorative-only tokens (no
        letter/digit at all, wherever they land - leading, trailing, or
        between words) are dropped before matching; the remaining prefix
        must match a known label's own canonical name, case-insensitive and
        ignoring any decorative characters still glued onto individual
        tokens (e.g. "High**").
      - the label and severity word as two separate boxes - matched by
        geometry (label_candidate_distance, same asymmetric candidate-vs-
        label measure the rest of this module uses), not center-to-center.

    No forced matching: a severity word not attached to any label within
    cluster_distance is silently ignored (same principle as pairing.py's
    capped distance - never guess when nothing is close enough)."""
    severity_words = {w.strip().lower() for w in vocabulary.get("alarm_severity_words", [])}
    canonical_by_lower = {canonical.strip().lower(): canonical for canonical in label_boxes}
    canonical_by_stripped = {_strip_decorative_chars(canonical): canonical for canonical in label_boxes}

    result: Dict[str, str] = {}
    for box in boxes:
        text = box.text.strip()
        tokens = [t for t in text.split() if not _is_decorative_token(t)]
        if not tokens:
            continue
        last_stripped = _strip_decorative_chars(tokens[-1])
        if last_stripped not in severity_words:
            continue
        severity = _severity_from_word(last_stripped)
        if severity is None:
            continue

        if len(tokens) >= 2:
            # Combined string: "<label> <severity>" (decorative noise
            # already dropped from `tokens` above).
            prefix = " ".join(tokens[:-1]).strip().lower()
            canonical = canonical_by_lower.get(prefix)
            if canonical is None:
                canonical = canonical_by_stripped.get(_strip_decorative_chars(prefix))
            if canonical is not None:
                result[canonical] = severity
        else:
            # Standalone severity word - attach to the nearest label by geometry.
            best_label, best_d = None, float("inf")
            for canonical, label_box in label_boxes.items():
                d = label_candidate_distance(box.bbox, label_box.bbox)
                if d < best_d:
                    best_label, best_d = canonical, d
            if best_label is not None and best_d <= cluster_distance:
                result[best_label] = severity

    return result
