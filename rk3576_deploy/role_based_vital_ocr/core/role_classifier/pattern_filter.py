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

from canonical_labels import normalize_label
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
# Some detectors merge the "Sys."/"Dia." keyword and the ratio into a
# SINGLE recognized box/text ("sys.122/80") instead of two separate boxes -
# confirmed on the RK3576/RKNN port (rk3576_deploy/new_method/): its
# detector's DB post-processing produces one contour spanning both, where
# PaddleOCR (PC) kept them as two separate boxes. RATIO_RE alone (which
# requires the ENTIRE string to be pure digits/slash) never matches this,
# so the box fell through to `unknown` and NBP never formed - not a
# monitor-specific quirk, any detector could merge these two adjacent,
# same-row pieces of text this way.
_LABELED_RATIO_RE = re.compile(r"(?i)^(?:sys|dia)\.?\s*(\d{2,3}\s*/\s*\d{2,3})$")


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
    t = text.strip()
    return bool(RATIO_RE.match(t) or _LABELED_RATIO_RE.match(t))


def extract_ratio_text(text: str) -> str:
    """Returns just the "sys/dia" digits, stripping a same-box "Sys."/
    "Dia." keyword prefix if the detector merged them (see
    `_LABELED_RATIO_RE`'s own comment) - unchanged when there's no such
    prefix. Only meaningful to call on text `is_ratio_box` already
    accepted."""
    t = text.strip()
    m = _LABELED_RATIO_RE.match(t)
    return m.group(1).strip() if m else t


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
        # The detector merged a "Sys."/"Dia." keyword INTO this same box's
        # text (e.g. "sys.122/80" - see _LABELED_RATIO_RE's own comment) -
        # anchor directly as NBP, no separate nearby keyword box to search
        # for (it isn't a distinct box anymore).
        if _LABELED_RATIO_RE.match(ratio.text.strip()):
            ratio_anchor[id(ratio)] = "NBP"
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
        text = extract_ratio_text(ratio.text)  # strips a merged "sys."/"dia." prefix, if present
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


def _same_banner_row(a: RawOCRBox, b: RawOCRBox) -> bool:
    """True if two boxes sit on the same horizontal alarm-banner strip.
    Deliberately NOT width/distance-based: a real banner row can span
    almost the full screen width (a severity word and a label mention can
    legitimately be 300+ px apart depending on text length/decoration,
    and a wide screen can show two DIFFERENT alarms side by side in the
    same strip) - `cluster_distance` is calibrated for tight label<->value
    pairing and is the wrong test here.

    A plain y-center-distance test (tried first, reverted) turned out too
    loose: real footage has the banner strip sitting directly ABOVE the
    vitals row's own HR label (banner y=12-61, HR label y=55-104 - only
    9px apart), so a height-relative center tolerance happily called them
    "same row" too, and HR's own x-position occasionally out-competed the
    real banner mention on horizontal distance (regression, caught by
    testing against the real screenshot, not a fixture). Real same-row
    banner fragments instead have near-IDENTICAL y-extents (rendered in
    the same banner bar), so this requires the two boxes' y-ranges to
    overlap by at least half of the shorter box's own height - true for
    two fragments of one banner row, false for a banner sitting merely
    adjacent to the row below it."""
    _, ay1, _, ay2 = a.bbox
    _, by1, _, by2 = b.bbox
    overlap = min(ay2, by2) - max(ay1, by1)
    if overlap <= 0:
        return False
    shorter = min(ay2 - ay1, by2 - by1)
    return shorter > 0 and (overlap / shorter) >= 0.5


def _severity_from_word(word: str) -> Optional[str]:
    lowered = word.strip().lower()
    if lowered in _HIGH_SEVERITY_WORDS:
        return "HIGH"
    if lowered in _LOW_SEVERITY_WORDS:
        return "LOW"
    return None


def _match_condition_alarm(joined_text: str, condition_words: Dict[str, Dict[str, List[str]]]) -> Optional[Tuple[str, str]]:
    """Named-condition alarms (e.g. "EXTREME BRADY", "ASYSTOLE", "DESAT")
    never contain the vital's own label OR a plain High/Low severity word -
    the condition NAME itself implies both which vital and which direction.
    config/vocabulary.yaml's alarm_condition_words maps
    {canonical_vital: {"HIGH"|"LOW": [phrase, ...]}}; matched by exact
    (decorative-stripped, case-insensitive) text so a brand's own condition
    vocabulary is a config addition, never a code change - same principle
    as vocabulary_filter's CHROME/HEADER lists."""
    for vital, by_severity in condition_words.items():
        for severity, phrases in by_severity.items():
            for phrase in phrases:
                if _strip_decorative_chars(phrase) == joined_text:
                    return vital, severity.strip().upper()
    return None


_PAREN_VITAL_RE = re.compile(r"\(([^)]+)\)\s*$")


def _condition_severity_only(phrase: str, condition_words: Dict[str, Dict[str, List[str]]]) -> Optional[str]:
    """Same phrase table as _match_condition_alarm, but returns just the
    severity - used when the vital is already known some OTHER way (the
    explicit "(<Vital>)" suffix _match_condition_with_explicit_vital
    parses), so a condition word doesn't need its own vital guessed too."""
    stripped = _strip_decorative_chars(phrase)
    for by_severity in condition_words.values():
        for severity, phrases in by_severity.items():
            for candidate in phrases:
                if _strip_decorative_chars(candidate) == stripped:
                    return severity.strip().upper()
    return None


def _match_condition_with_explicit_vital(
    tokens: List[str],
    condition_words: Dict[str, Dict[str, List[str]]],
    expected_vitals: Optional[Dict[str, List[str]]],
) -> Optional[Tuple[str, str]]:
    """Some monitors name the vital directly in the condition banner
    itself (e.g. "*** BRADY (Pulse)") instead of leaving it implicit
    (plain "EXTREME BRADY" - see _match_condition_alarm). More reliable
    than guessing: the vital comes straight from inside the parentheses
    (canonical_labels.normalize_label, same fuzzy matching every other
    label lookup in this module uses), the severity from the condition
    word preceding it (vital-agnostic lookup - _condition_severity_only).
    Returns None (never raises) if either half doesn't resolve, or if
    expected_vitals wasn't given at all."""
    if expected_vitals is None or not tokens:
        return None
    joined = " ".join(tokens)
    match = _PAREN_VITAL_RE.search(joined)
    if match is None:
        return None
    canonical = normalize_label(match.group(1), expected_vitals)
    if canonical is None:
        return None
    severity = _condition_severity_only(joined[:match.start()], condition_words)
    if severity is None:
        return None
    return canonical, severity


def detect_alarm_severity(
    boxes: List[RawOCRBox],
    label_boxes: Dict[str, RawOCRBox],
    vocabulary: dict,
    cluster_distance: float,
    expected_vitals: Optional[Dict[str, List[str]]] = None,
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
      - a named condition (config/vocabulary.yaml's alarm_condition_words,
        e.g. "EXTREME BRADY" -> HR/LOW) - matched by exact text, no
        geometry needed (the phrase itself already names the vital).
      - a named condition that names its OWN vital explicitly, in
        parentheses (e.g. "*** BRADY (Pulse)") - the vital comes straight
        from inside the parentheses (normalize_label), the severity from
        the condition word before it (vital-agnostic lookup) - even more
        reliable than the previous bullet since nothing is guessed.
      - a standalone severity word (e.g. "Low") whose OWN alarm-banner
        strip also renders a duplicate/abbreviated mention of the vital's
        name right next to it (e.g. "** etCO2" + "Low" as two side-by-side
        boxes) - this is physically FAR from the real vitals-row copy of
        that label (`label_boxes`), so it's matched against any nearby
        box's own text (via `expected_vitals`/canonical_labels.normalize_label)
        before falling back to the `label_boxes`-only geometry search below.
        Skipped entirely if `expected_vitals` isn't given (keeps existing
        callers/tests that only pass `label_boxes` working unchanged).

    No forced matching: a severity word not attached to any label within
    cluster_distance is silently ignored (same principle as pairing.py's
    capped distance - never guess when nothing is close enough)."""
    severity_words = {w.strip().lower() for w in vocabulary.get("alarm_severity_words", [])}
    condition_words = vocabulary.get("alarm_condition_words", {})
    canonical_by_lower = {canonical.strip().lower(): canonical for canonical in label_boxes}
    canonical_by_stripped = {_strip_decorative_chars(canonical): canonical for canonical in label_boxes}

    result: Dict[str, str] = {}
    for box in boxes:
        text = box.text.strip()
        tokens = [t for t in text.split() if not _is_decorative_token(t)]
        if not tokens:
            continue

        if condition_words:
            explicit_hit = _match_condition_with_explicit_vital(tokens, condition_words, expected_vitals)
            if explicit_hit is not None:
                vital, severity = explicit_hit
                result[vital] = severity
                continue

            joined = _strip_decorative_chars(" ".join(tokens))
            condition_hit = _match_condition_alarm(joined, condition_words)
            if condition_hit is not None:
                vital, severity = condition_hit
                result[vital] = severity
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
            row_label, row_d = None, float("inf")

            if expected_vitals is not None:
                # Same-banner-row text match FIRST (see _same_banner_row's
                # docstring) - a severity word sitting next to its own
                # duplicate/abbreviated label mention, both physically far
                # from the real vitals-row label (cluster_distance would
                # reject this pairing; row-alignment is the right test).
                for other in boxes:
                    if other is box or not _same_banner_row(box, other):
                        continue
                    other_tokens = [t for t in other.text.strip().split() if not _is_decorative_token(t)]
                    if not other_tokens:
                        continue
                    canonical = normalize_label(" ".join(other_tokens), expected_vitals)
                    if canonical is None:
                        continue
                    ax1, _, ax2, _ = box.bbox
                    bx1, _, bx2, _ = other.bbox
                    d = abs((ax1 + ax2) / 2.0 - (bx1 + bx2) / 2.0)
                    if d < row_d:
                        row_label, row_d = canonical, d

            if row_label is not None:
                result[row_label] = severity
                continue

            # Fallback: nearest already-classified VITAL_LABEL by geometry
            # (original path - same-banner label+severity pairs sitting
            # right next to the real label itself, or no expected_vitals
            # given at all).
            best_label, best_d = None, float("inf")
            for canonical, label_box in label_boxes.items():
                d = label_candidate_distance(box.bbox, label_box.bbox)
                if d < best_d:
                    best_label, best_d = canonical, d
            if best_label is not None and best_d <= cluster_distance:
                result[best_label] = severity

    return result
