# -*- coding: utf-8 -*-
"""
roi_merge.py
============
Cuts down how many of PaddleOCR's own detected boxes actually reach the
recognition model, by pairing each parameter's label with its value BEFORE
recognition runs - so a monitor screen that detects ~60 boxes only recognizes
the 5-10 that are genuinely part of a label+value pair.

This runs strictly AFTER detection has produced its boxes and BEFORE those
boxes are cropped for recognition. It does not touch the HSV masks or the
detector/recognizer themselves - it only decides which of the detector's own
boxes are worth recognizing at all.

Pipeline:
    detector boxes -> group_rois_by_color()        (rule 1: color-isolated groups)
                   -> classify_value_label_rois()  (rule 2: biggest area jump -> value vs label)
                   -> match_labels_with_values()    (rule 3: nearest-neighbor pairing)
                   -> prepare_ocr_rois()            (glue: the 3 steps above, per color)

Only boxes that end up in a matched (label, value) pair are sent to
recognition; every unmatched label, unmatched value, or "unknown"-color box
is dropped before recognition ever sees it. build_label_value_output() then
turns the recognized text for those pairs into the final {label: value} dict
- no coordinates, area, color, or confidence in that result.

Backend-agnostic by design: this module only deals with plain (4, 2) box
arrays and the already color-combined BGR image - any OCR backend (PaddleOCR
now, RKNN later) can call prepare_ocr_rois() the same way between its own
detect and recognize steps.
"""

import math
from typing import Dict, List, Mapping, NamedTuple, Optional, Sequence, Tuple

import numpy as np

from color_masks import build_all_masks, classify_channel

# All channels are considered "active" here regardless of what the user has
# toggled on/off: `image` is already the pipeline's color-combined frame, so a
# channel the user disabled contributed no pixels to it in the first place -
# re-checking all ranges against it is harmless and keeps this module from
# needing to know about ACTIVE_CHANNELS_DEFAULT/keyboard toggles at all.
_ALL_CHANNELS_ACTIVE = {"green": True, "yellow": True, "white": True, "red": True}

# Heuristic defaults, not measured constants like the HSV bounds in
# color_masks.py - expect to retune them against real footage if matches look
# wrong for a given monitor layout.
DEFAULT_VALUE_AREA_RATIO = 3.0       # rule 2: minimum area(bigger)/area(smaller) jump required to accept a
                                       # label/value split at all (measured on real footage: true splits show
                                       # 4-6x jumps; two same-role boxes - two labels, or two values - don't)
DEFAULT_MAX_MATCH_DISTANCE = None    # rule 3: optional cap (pixels) on label<->value center distance; None = no cap


class RoiBox(NamedTuple):
    """One detector box reduced to exactly the properties this module needs.
    `index` ties it back to the original box list the caller passed in."""
    index: int
    x: int
    y: int
    width: int
    height: int
    area: int
    center_x: int
    center_y: int


def _to_roi_box(index: int, quad: np.ndarray) -> RoiBox:
    xs = quad[:, 0]
    ys = quad[:, 1]
    x1, y1 = int(xs.min()), int(ys.min())
    x2, y2 = int(xs.max()), int(ys.max())
    width, height = x2 - x1, y2 - y1
    return RoiBox(index, x1, y1, width, height, width * height, (x1 + x2) // 2, (y1 + y2) // 2)


def group_rois_by_color(boxes: Sequence[np.ndarray], image: np.ndarray) -> Dict[str, List[RoiBox]]:
    """Rule 1: computes x/y/width/height/area/center_x/center_y for every
    detector box and groups them by HSV color channel - classify_channel()
    votes over each box's own region (not just its center point), the same
    robust classification annotate.py uses for on-screen box coloring.
    Boxes that don't land in any active color ("unknown") are dropped
    entirely; a box with no known color can't be a label or value candidate.
    """
    rois = [_to_roi_box(i, box) for i, box in enumerate(boxes)]
    if not rois:
        return {}

    masks = build_all_masks(image, _ALL_CHANNELS_ACTIVE)
    groups: Dict[str, List[RoiBox]] = {}
    for roi in rois:
        color = classify_channel(masks, roi.x, roi.y, roi.x + roi.width, roi.y + roi.height)
        if color == "unknown":
            continue
        groups.setdefault(color, []).append(roi)
    return groups


def classify_value_label_rois(
    rois: Sequence[RoiBox], value_area_ratio: float = DEFAULT_VALUE_AREA_RATIO
) -> Tuple[List[RoiBox], List[RoiBox]]:
    """Rule 2: splits ONE color group's boxes into (value_candidates,
    label_candidates) by area.

    A single fixed ratio against the group's median area doesn't work: a
    color group mixes tiny footer buttons, several mid-sized text labels, and
    only 1-2 much bigger value boxes, so the median lands in "small label"
    territory - anything moderately wide (e.g. a longer label string like
    "etCO2", wide only because of its character count, not its font size)
    can then slip past a median-based threshold and get misclassified as a
    value. Confirmed on real footage: exactly this happened.

    Instead, this sorts the group by area and finds the single biggest
    proportional jump between consecutive areas - real monitor layouts show a
    clean, large jump right at the true label/value boundary (measured on
    real footage: 4-6x jumps at that boundary, vs <2x between two labels or
    two values), which adapts per color group instead of assuming one ratio
    works against every group's average. Everything below that jump is a
    label; everything at/above it is a value. This still supports more than
    one label+value pair per color (e.g. white SYS/120, DIA/80, MAP/95 all in
    one group): once split, several boxes can be on the "value" side at once.

    `value_area_ratio` is the MINIMUM proportional jump (bigger_area /
    smaller_area) required to accept a split point at all. If the group's
    biggest jump doesn't clear this bar, there's no confident size
    separation, so every box in the group is returned as a label candidate
    (nothing looks convincingly like "the value").

    Needs at least 2 boxes to make the distinction meaningful - with only one
    box in the group there's nothing to compare it to, so it's returned as a
    label candidate (it will simply fail to find a value match later and get
    dropped, rather than being merged into anything).
    """
    if len(rois) < 2:
        return [], list(rois)

    ordered = sorted(rois, key=lambda r: r.area)
    best_gap_ratio = 1.0
    best_split = len(ordered)  # no acceptable split found yet -> everything is a label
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


def match_labels_with_values(
    labels: Sequence[RoiBox],
    values: Sequence[RoiBox],
    max_distance: Optional[float] = DEFAULT_MAX_MATCH_DISTANCE,
) -> List[Tuple[RoiBox, RoiBox]]:
    """Rule 3: pairs each label with its nearest value by center-to-center
    Euclidean distance, greedily and one-to-one - every (label, value)
    distance is computed once, pairs are resolved closest-first, and a label
    or value already used in a pair is never reused, so two labels can never
    both claim the same value. `max_distance`, if given, rejects a pairing
    when even the nearest candidate is too far away to plausibly be the same
    parameter's value.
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


def prepare_ocr_rois(
    boxes: Sequence[np.ndarray],
    image: np.ndarray,
    value_area_ratio: float = DEFAULT_VALUE_AREA_RATIO,
    max_match_distance: Optional[float] = DEFAULT_MAX_MATCH_DISTANCE,
) -> List[Tuple[int, int]]:
    """Entry point: group_rois_by_color -> classify_value_label_rois ->
    match_labels_with_values, per color group.

    Args:
        boxes: detector output, one (4, 2) quad per detected box (the same
            format PaddleOCR's TextDetector returns).
        image: the color-combined BGR frame detection ran on (used only to
            classify each box's color - not modified).
        value_area_ratio / max_match_distance: see the module-level DEFAULT_*
            constants above.

    Returns:
        A flat list of (label_box_index, value_box_index) - positions into
        the original `boxes` sequence. Only boxes appearing here are worth
        cropping and recognizing; everything else was either the wrong color,
        had no size contrast to classify as label/value, or found no
        plausible partner.
    """
    pairs: List[Tuple[int, int]] = []
    for color_rois in group_rois_by_color(boxes, image).values():
        values, labels = classify_value_label_rois(color_rois, value_area_ratio)
        for label, value in match_labels_with_values(labels, values, max_match_distance):
            pairs.append((label.index, value.index))
    return pairs


def build_label_value_output(pairs: Sequence[Tuple[int, int]], texts: Mapping[int, str]) -> Dict[str, str]:
    """Assembles the final {label_text: value_text} dict from matched
    (label_index, value_index) pairs and the recognized text for each
    original box index - intentionally nothing else (no bbox/area/color/
    confidence) in the result, matching the requested output shape.

    Args:
        pairs: output of prepare_ocr_rois() (or a filtered subset of it).
        texts: recognized text keyed by original box index (i.e. texts[i] is
            the text recognized for boxes[i]) - a plain dict is expected in
            practice, since usually only a subset of the original boxes are
            ever recognized at all.
    """
    return {texts[label_idx]: texts[value_idx] for label_idx, value_idx in pairs}
