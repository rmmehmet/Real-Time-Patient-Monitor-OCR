# -*- coding: utf-8 -*-
"""
role_classifier/__init__.py
============================
classify_frame() ties every role_classifier/ module together in the order
that matters (see the plan's Task 10 walkthrough for why each step must
run before the next):

    1. vocabulary_filter -> CHROME / HEADER (word-list based, no numbers)
    2. pattern_filter.classify_header_pattern -> HEADER (dates/NBP-Auto/time)
    3. pattern_filter.is_bp_keyword -> pulled aside as NBP-anchor candidates
    4. canonical_labels.normalize_label -> VITAL_LABEL candidates (must run
       BEFORE the generic ID-code header fallback, or short mixed-alnum
       vital names like "SpO2"/"etNO" would be caught by it instead). When
       multiple boxes normalize to the same canonical name (e.g. a real
       label plus an alarm-banner that also reads as that vital's name),
       the one with a numeric neighbor wins, not whichever OCR happened to
       read first - see the inline comment above candidates_by_canonical.
    5. pattern_filter.build_bp_composites -> NBP/ABP/PAP-style composite
       values, using the VITAL_LABEL boxes found in step 4
    6. pattern_filter.is_id_code -> HEADER fallback for whatever's still
       unclassified and looks like a patient-ID-style mixed-alnum code
    7. geometry_grouper -> cluster remaining boxes per label, split into
       VITAL_VALUE / ALARM_LIMIT candidates anchored to the label's own
       area (skipped for a label that already got a composite value in
       step 5) - see classify_cluster's docstring for why label-anchored,
       not cluster-internal, and why single-candidate clusters are exempt
    8. pairing -> final capped one-to-one label<->value assignment
    9. units_status -> attach a unit token and resolve VitalStatus per
       label (OK / NO_SIGNAL / NO_CUFF / NO_VALUE / UNKNOWN)

Everything left over after step 9 is Role.UNKNOWN - logged, never forced
into a vital.
"""
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from canonical_labels import normalize_label
from config.settings import SETTINGS, load_expected_vitals, load_vocabulary
from geometry import box_area, label_candidate_distance
from geometry_grouper import classify_cluster, cluster_by_label, is_numeric_text
from pairing import pair_labels_to_values
from pattern_filter import (
    build_bp_composites, classify_header_pattern, detect_alarm_severity, is_id_code, has_no_cuff_indicator,
    strip_trailing_severity_word,
)
from roles import AlarmBanner, RawOCRBox, Role, ScreenChangeEvent
from units_status import VitalStatus, attach_unit, resolve_status
from vocabulary_filter import classify_vocabulary


@dataclass
class FrameResult:
    vitals: Dict[str, dict] = field(default_factory=dict)
    chrome: List[str] = field(default_factory=list)
    header: List[str] = field(default_factory=list)
    unknown: List[RawOCRBox] = field(default_factory=list)
    # Faz B (screen_tracker.py) fields - which raw box(es) produced each
    # vital's label/value this frame, so a reference can be built without
    # re-deriving positions from scratch. A label only appears here if its
    # status this frame is OK (a real value/composite was read) - a vital
    # with no confident value contributes nothing to track.
    label_boxes: Dict[str, RawOCRBox] = field(default_factory=dict)
    value_source_boxes: Dict[str, List[RawOCRBox]] = field(default_factory=dict)
    # This label's OWN cluster's rejected numeric candidates (alarm limits,
    # or any numeric box that didn't qualify as VITAL_VALUE - see
    # geometry_grouper.classify_cluster's own return). Faz B's screen_tracker
    # uses these to cap how far a locked value box's directional growth
    # margin can extend before it would start swallowing this real
    # neighboring text - see screen_tracker._pad_bbox_directional.
    limit_source_boxes: Dict[str, List[RawOCRBox]] = field(default_factory=dict)
    # Faz C (screen_events.py) fields - populated by pipeline.py, NOT by
    # classify_frame itself (this stays a pure classification function -
    # alarm-banner/screen-change detection is a cross-cutting concern that
    # needs history (ScreenTrackerState) classify_frame doesn't have).
    # Both default to "nothing happened" so every existing caller
    # (benchmark scripts, tests) is unaffected.
    alarm_banners: List[AlarmBanner] = field(default_factory=list)
    screen_change: Optional[ScreenChangeEvent] = None


def classify_frame(
    raw_boxes: List[RawOCRBox],
    frame_width: float,
    frame_height: float,
    vocabulary: dict = None,
    expected_vitals: dict = None,
) -> FrameResult:
    vocabulary = vocabulary if vocabulary is not None else load_vocabulary()
    expected_vitals = expected_vitals if expected_vitals is not None else load_expected_vitals()

    cluster_distance = frame_width * SETTINGS.cluster_distance_ratio
    pairing_max_distance = frame_width * SETTINGS.pairing_max_distance_ratio

    remaining = list(raw_boxes)
    chrome, header = [], []

    def _pop(predicate):
        keep, matched = [], []
        for b in remaining:
            (matched if predicate(b) else keep).append(b)
        remaining[:] = keep
        return matched

    # 1. vocabulary CHROME/HEADER
    for b in _pop(lambda b: classify_vocabulary(b.text, vocabulary) == Role.CHROME):
        chrome.append(b.text)
    for b in _pop(lambda b: classify_vocabulary(b.text, vocabulary) == Role.HEADER):
        header.append(b.text)

    # 2. date/time/NBP-Auto header patterns
    for b in _pop(lambda b: classify_header_pattern(b.text)):
        header.append(b.text)

    # 4. vital label fuzzy match (ratio/mean-shaped text never counts as a
    # label, even if it happens to fuzzy-match something - guards against a
    # pathological alias collision).
    #
    # Collects ALL boxes that normalize to a given canonical name, not just
    # the first - OCR reading order is not the same thing as which box is
    # the REAL label. Confirmed on real video: a top-of-screen alarm banner
    # box also normalizes to "Tperi" (e.g. raw text "** Tperi") and, when it
    # happens to be read before the real Tperi label that frame, used to
    # win this slot outright - stealing it from the real label (which then
    # fell to `unknown`, always reporting value=None for that vital). The
    # tiebreaker below picks whichever candidate has at least one numeric
    # box nearby (a real label always has its value/limits close by; a
    # banner never does) - falling back to first-seen only when NONE of the
    # candidates have a numeric neighbor (matches the old, simpler
    # behavior in that rare case).
    candidates_by_canonical: Dict[str, List[RawOCRBox]] = {}
    for b in remaining:
        stripped = b.text.strip()
        if not stripped or is_numeric_text(stripped):
            continue
        canonical = normalize_label(strip_trailing_severity_word(b.text, vocabulary), expected_vitals)
        if canonical is not None:
            candidates_by_canonical.setdefault(canonical, []).append(b)

    numeric_pool = [b for b in remaining if is_numeric_text(b.text.strip())]

    def _numeric_neighbor_count(label_box: RawOCRBox) -> int:
        return sum(
            1 for cand in numeric_pool
            if label_candidate_distance(cand.bbox, label_box.bbox) <= cluster_distance
        )

    label_boxes: Dict[str, RawOCRBox] = {}
    raw_label_text: Dict[str, str] = {}
    matched_label_boxes = []
    for canonical, boxes in candidates_by_canonical.items():
        best_box = boxes[0]
        best_count = _numeric_neighbor_count(best_box)
        for b in boxes[1:]:
            count = _numeric_neighbor_count(b)
            if count > best_count:
                best_box, best_count = b, count
        label_boxes[canonical] = best_box
        raw_label_text[canonical] = best_box.text
        matched_label_boxes.append(best_box)
    # NOTE: id()-based removal, not list.remove() - RawOCRBox is a frozen
    # dataclass, so two OCR boxes with identical text/confidence/bbox compare
    # equal and remove() would drop the wrong instance.
    _matched_ids = {id(b) for b in matched_label_boxes}
    remaining = [b for b in remaining if id(b) not in _matched_ids]

    # 5. NBP/ABP/PAP-style composite values
    composites, composite_boxes, consumed_ids = build_bp_composites(remaining, label_boxes, vocabulary, cluster_distance)
    remaining = [b for b in remaining if id(b) not in consumed_ids]

    # 6. generic ID-code header fallback (runs AFTER label matching, so
    # short mixed-alnum vital names are never caught here)
    for b in _pop(lambda b: not is_numeric_text(b.text) and is_id_code(b.text)):
        header.append(b.text)

    # 3/7. NBP "No Cuff" status - checked against whatever free text is
    # still around (works whether or not NBP has a label_box).
    nbp_no_cuff = has_no_cuff_indicator(remaining) or has_no_cuff_indicator(raw_boxes)

    # 7. geometry clustering + area-jump split (numeric candidates only;
    # non-numeric leftovers, e.g. a stray "X", ride along in the same
    # cluster bucket for units_status to inspect in step 9)
    clusters = cluster_by_label(label_boxes, remaining, cluster_distance)
    value_candidates: Dict[str, List[RawOCRBox]] = {}
    limit_boxes: Dict[str, List[RawOCRBox]] = {}
    rejected_numeric_labels: set = set()
    for label, cluster_boxes in clusters.items():
        skip_split = label in composites
        label_area = box_area(label_boxes[label].bbox)
        values, limits = classify_cluster(
            cluster_boxes, label_area, SETTINGS.min_value_to_label_ratio, skip_value_split=skip_split
        )
        value_candidates[label] = values
        limit_boxes[label] = limits
        # 2+ numeric candidates existed but none cleared the ratio - the
        # classifier actively declined to force a value (see
        # classify_cluster's docstring); distinct from a cluster that never
        # had a numeric candidate to begin with (still just UNKNOWN).
        if not skip_split and not values and limits:
            rejected_numeric_labels.add(label)

    # 8. final capped pairing
    paired_values, _unmatched = pair_labels_to_values(label_boxes, value_candidates, pairing_max_distance)

    vitals: Dict[str, dict] = {}
    result_label_boxes: Dict[str, RawOCRBox] = {}
    result_value_source_boxes: Dict[str, List[RawOCRBox]] = {}

    for label, label_box in label_boxes.items():
        cluster_boxes = clusters.get(label, [])
        value_box = paired_values.get(label)
        if label in composites:
            vitals[label] = {
                "value": composites[label], "unit": None,
                "status": VitalStatus.OK.value, "raw_label": raw_label_text[label],
            }
            result_label_boxes[label] = label_box
            ratio_box, mean_box = composite_boxes[label]
            result_value_source_boxes[label] = [ratio_box] + ([mean_box] if mean_box is not None else [])
            continue
        status = resolve_status(
            value_box, cluster_boxes,
            no_cuff=(label == "NBP" and nbp_no_cuff),
            rejected_numeric=label in rejected_numeric_labels,
        )
        unit = attach_unit(value_box, cluster_boxes, cluster_distance)
        vitals[label] = {
            "value": value_box.text.strip() if value_box is not None else None,
            "unit": unit,
            "status": status.value,
            "raw_label": raw_label_text[label],
        }
        if value_box is not None:
            result_label_boxes[label] = label_box
            result_value_source_boxes[label] = [value_box]

    for label, composite_value in composites.items():
        if label not in vitals:
            vitals[label] = {
                "value": composite_value, "unit": None,
                "status": VitalStatus.OK.value, "raw_label": label,
            }
            # No literal label_box for this one (e.g. NBP's Sys-keyword
            # fallback anchor, see build_bp_composites) - nothing to
            # re-verify by label text later, but the value is still
            # trackable via its own ratio/mean boxes.
            ratio_box, mean_box = composite_boxes[label]
            result_value_source_boxes[label] = [ratio_box] + ([mean_box] if mean_box is not None else [])

    if "NBP" not in vitals and nbp_no_cuff:
        vitals["NBP"] = {"value": None, "unit": None, "status": VitalStatus.NO_CUFF.value, "raw_label": "NBP"}

    # everything else: numeric boxes nobody claimed + all non-numeric leftovers
    claimed_numeric_ids = set()
    for boxes in value_candidates.values():
        for b in boxes:
            claimed_numeric_ids.add(id(b))
    for boxes in limit_boxes.values():
        for b in boxes:
            claimed_numeric_ids.add(id(b))

    unknown = [b for b in remaining if id(b) not in claimed_numeric_ids]

    result_limit_source_boxes = {label: boxes for label, boxes in limit_boxes.items() if boxes}

    # Faz C (guncelleme 2): deterministic alarm-severity override - reads
    # "High"/"Low" style text directly off-screen (config/vocabulary.yaml's
    # alarm_severity_words), never inferred by the LLM (see
    # screen_state_classifier.py, which is deliberately never asked this).
    # Does NOT touch value/unit - only overwrites status, on top of
    # whichever status was already resolved above (OK/NO_SIGNAL/etc).
    alarm_severities = detect_alarm_severity(raw_boxes, label_boxes, vocabulary, cluster_distance, expected_vitals)
    for label, severity in alarm_severities.items():
        if label in vitals:
            vitals[label]["status"] = f"ALARM_{severity}"

    return FrameResult(
        vitals=vitals, chrome=chrome, header=header, unknown=unknown,
        label_boxes=result_label_boxes, value_source_boxes=result_value_source_boxes,
        limit_source_boxes=result_limit_source_boxes,
    )
