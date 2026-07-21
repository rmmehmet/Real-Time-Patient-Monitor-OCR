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
import re
from typing import Dict, Iterable, List, Mapping, NamedTuple, Optional, Sequence, Tuple

import numpy as np

from color_masks import build_all_masks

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
DEFAULT_MIN_FILL_RATIO = 0.08         # rule 1: minimum (matching color pixels / bbox area) to count as real text -
                                       # rejects graph-line false positives (measured on real footage: an ECG trace
                                       # detected as "text" filled only ~3% of its bounding box; every real label/
                                       # value box filled 18-39%)
DEFAULT_CLUSTER_DISTANCE = 220.0      # rule 0 (pre-split): max center-to-center distance (pixels, at capture
                                       # resolution) for two same-color boxes to be considered part of the same
                                       # on-screen field cluster - see classify_value_label_rois' docstring for why
                                       # this has to happen BEFORE the area-based split, not instead of it.

# Monitor-layout-specific static exclusion zones (x1, y1, x2, y2, at capture
# resolution), like the HSV bounds in color_masks.py - not part of the general
# rule 0-3 pipeline, just boxes known in advance to be worth dropping before
# any of it runs. Currently: imCO2's label. Its actual reading renders in a
# desaturated gray this pipeline's active channels don't cover (no "gray"
# channel in color_masks.py), so the label box can never find a same-color
# value to pair with - it only ever passes through recognition as its own
# static text ("imCO2", confirmed unchanged across frames 50/300/600/900 on
# real footage, always at ~(855,440)-(918,471)), which is worse than not
# recognizing it at all: it looks like a genuine (if frozen) reading, and
# being the closest label to awRR's own value risks winning that pairing
# instead of "awRR" in match_labels_with_values' nearest-neighbor match.
EXCLUDED_REGIONS: List[Tuple[int, int, int, int]] = [
    (845, 430, 930, 480),    # imCO2 label - see note above
    (0, 645, 1280, 720),     # bottom button bar (Silence/Pause/Start/Graph/Main/...) - static UI
                             # chrome, not a vital; confirmed on real footage this is ~20 of the
                             # ~30 boxes recognized per frame when left unfiltered
    (0, 185, 80, 240),       # "Pleth" waveform channel label
    (55, 85, 120, 125),      # "1mV" waveform scale label
    (280, 25, 410, 70),      # "** Tperi" alarm-limit header text (appears intermittently)
    (580, 25, 650, 70),      # "High" alarm-limit header text (appears intermittently)
    (260, 455, 500, 575),    # NBP history rows (past auto-BP readings stacked below the current
                             # one) - the current reading's own "NBP Auto 1 min <time>" header
                             # (even when it fuses with extra content - see clean_nbp_text),
                             # "Sys.<x>/<y>", and "(<mean>)" boxes all stay left of x=260 on real
                             # footage (their observed x-max tops out ~245); history rows start
                             # at x~257-271. Only the current reading is a vital; history is a
                             # trend list, not something last_vitals needs. Narrower than this
                             # would also start clipping the header when it fuses wide (up to
                             # x~489, center~244) - a rare leftover timestamp fragment ("07:49 AM"
                             # detected as its own small box around x=180-261) can still slip
                             # through and pair into a stray, harmless extra entry; the real
                             # current reading is unaffected either way.
    (1070, 503, 1170, 532),  # Tperi's own upper alarm-limit number (e.g. "101.0") - normally a
                             # dim/desaturated green too faint to pass color_masks' GREEN_LOW/HIGH
                             # V floor at all, so it's invisible to the pipeline. Once Tperi's
                             # actual reading reaches that limit, the monitor re-renders this
                             # number in full-brightness green as an alarm cue (confirmed on real
                             # footage: sampled BGR (33,96,38) below the limit vs (13,246,0) at/above
                             # it) - indistinguishable from real text at that point, and since
                             # classify_value_label_rois already correctly keeps the big current-
                             # reading box as "value" by area regardless (this box stays label-sized
                             # even lit up), the only failure mode is match_labels_with_values
                             # sometimes preferring this now-visible number over "Tperi" itself as
                             # the nearer label (confirmed on real footage: last_vitals keyed by a
                             # garbled "L01."/"01." instead of "Tperi", with "Tperi" itself dropped
                             # to an unpaired passthrough). Excluding this one static position stops
                             # it from ever being a label candidate, whether dim or lit - Tperi's own
                             # label position (center y~483, see above) and its value's position
                             # (center y>=542) both sit safely outside this range either way.
]


def _is_excluded(roi: "RoiBox", regions: Sequence[Tuple[int, int, int, int]]) -> bool:
    """True if roi's center falls inside any of `regions` (see EXCLUDED_REGIONS)."""
    return any(x1 <= roi.center_x <= x2 and y1 <= roi.center_y <= y2 for x1, y1, x2, y2 in regions)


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


def _classify_with_fill_ratio(masks: Dict[str, np.ndarray], x1: int, y1: int, x2: int, y2: int) -> Tuple[str, float]:
    """Like color_masks.classify_channel, but also returns the winning
    channel's fill ratio (matching pixels / box area). classify_channel alone
    can't tell solid text apart from a thin graph-line trace that happens to
    cross a wide bounding box - a waveform trace detected as "text" fills only
    a few percent of its box, while real text fills a much larger fraction."""
    if not masks:
        return "unknown", 0.0

    h, w = next(iter(masks.values())).shape[:2]
    x1c, y1c = max(0, min(int(x1), w - 1)), max(0, min(int(y1), h - 1))
    x2c, y2c = max(0, min(int(x2), w - 1)), max(0, min(int(y2), h - 1))
    if x2c < x1c or y2c < y1c:
        return "unknown", 0.0

    area = (x2c - x1c + 1) * (y2c - y1c + 1)
    best_name, best_count = "unknown", 0
    for name, mask in masks.items():
        count = int(np.count_nonzero(mask[y1c:y2c + 1, x1c:x2c + 1]))
        if count > best_count:
            best_count, best_name = count, name
    return best_name, (best_count / area if area else 0.0)


def _tight_bbox_for_color(mask: np.ndarray, x1: int, y1: int, x2: int, y2: int) -> Optional[Tuple[int, int, int, int]]:
    """Recomputes a box's extent from just the winning color's own foreground
    pixels inside the detector's box, instead of trusting the detector's own
    box extent as-is.

    The detector's own box regression is occasionally too generous, fusing
    two adjacent same-row fields into one box when they sit close together at
    a large font size - confirmed on real footage: awRR's white "16" value
    box sometimes also swallows Pulse's yellow value right next to it (one
    box spanning both, recognized as a single garbled "104 16" string). Since
    group_rois_by_color already knows which single color a box is being
    filed under, tightening its geometry down to just that color's own
    pixels drops the other field's content before recognition ever sees it -
    confirmed on real footage: the same box, cropped to just its white pixels,
    recognizes cleanly as "16" instead of "104 16". A box that was already
    tight for its own color is unaffected (the tight bbox just reproduces the
    same extent), so this is safe to apply unconditionally, not only to
    boxes suspected of being fused.
    """
    h, w = mask.shape[:2]
    x1c, y1c = max(0, min(int(x1), w - 1)), max(0, min(int(y1), h - 1))
    x2c, y2c = max(0, min(int(x2), w - 1)), max(0, min(int(y2), h - 1))
    if x2c < x1c or y2c < y1c:
        return None

    region = mask[y1c:y2c + 1, x1c:x2c + 1]
    ys, xs = np.nonzero(region)
    if len(xs) == 0:
        return None
    return (x1c + int(xs.min()), y1c + int(ys.min()), x1c + int(xs.max()), y1c + int(ys.max()))


def group_rois_by_color(
    boxes: Sequence[np.ndarray],
    image: np.ndarray,
    min_fill_ratio: float = DEFAULT_MIN_FILL_RATIO,
    masks: Optional[Dict[str, np.ndarray]] = None,
) -> Dict[str, List[RoiBox]]:
    """Rule 1: computes x/y/width/height/area/center_x/center_y for every
    detector box and groups them by HSV color channel - classification votes
    over each box's own region (not just its center point), the same robust
    approach annotate.py uses for on-screen box coloring.

    Boxes that don't land in any active color ("unknown") are dropped
    entirely; a box with no known color can't be a label or value candidate.
    So is a box whose winning color only fills a small fraction of its
    bounding box (below `min_fill_ratio`) - real label/value text fills a
    solid chunk of its box, while a waveform trace (ECG/Pleth/CO2) that gets
    detected as a false-positive "text" box only fills a thin sliver of the
    wide box the detector drew around it. Confirmed on real footage: an ECG
    trace box filled ~3% of its area vs 18-39% for every real text box.

    A box centered inside EXCLUDED_REGIONS is dropped the same way, before
    color classification even runs - see that constant's docstring.

    Every surviving box also has its geometry tightened to its winning
    color's own pixels (see _tight_bbox_for_color) - and `boxes[roi.index]`
    is overwritten in place with that tightened quad, so the caller's later
    recognition crop (which re-indexes the same `boxes` sequence by index)
    picks up the correction too, not just this function's own grouping.

    Args:
        masks: optional pre-computed {channel: mask} for `image`, from a
            caller that already built them for something else this frame
            (e.g. pipeline.py builds them once for annotate.py, then passes
            the same dict here instead of paying for cv2.cvtColor + 4x
            cv2.inRange a second time). Recomputed internally (previous
            behavior, unchanged) if not given. Passing the wrong image's
            masks in is the caller's mistake to avoid - this function has no
            way to detect that; see prepare_ocr_rois's docstring for why
            reusing pipeline.py's own masks here is always exactly equivalent
            to recomputing them, never merely "close enough".
    """
    rois = [_to_roi_box(i, box) for i, box in enumerate(boxes)]
    if not rois:
        return {}

    if masks is None:
        masks = build_all_masks(image, _ALL_CHANNELS_ACTIVE)
    groups: Dict[str, List[RoiBox]] = {}
    for roi in rois:
        if _is_excluded(roi, EXCLUDED_REGIONS):
            continue
        color, fill_ratio = _classify_with_fill_ratio(masks, roi.x, roi.y, roi.x + roi.width, roi.y + roi.height)
        if color == "unknown" or fill_ratio < min_fill_ratio:
            continue

        tight = _tight_bbox_for_color(masks[color], roi.x, roi.y, roi.x + roi.width, roi.y + roi.height)
        if tight is not None:
            tx1, ty1, tx2, ty2 = tight
            boxes[roi.index][:] = np.array(
                [[tx1, ty1], [tx2, ty1], [tx2, ty2], [tx1, ty2]], dtype=boxes[roi.index].dtype
            )
            roi = RoiBox(
                roi.index, tx1, ty1, tx2 - tx1, ty2 - ty1,
                (tx2 - tx1) * (ty2 - ty1), (tx1 + tx2) // 2, (ty1 + ty2) // 2,
            )
        groups.setdefault(color, []).append(roi)
    return groups


def _cluster_by_proximity(rois: Sequence[RoiBox], max_distance: float) -> List[List[RoiBox]]:
    """Rule 0 (runs BEFORE the area-based split): splits one color group into
    spatially-separate clusters, connecting any two boxes whose center-to-
    center distance is within `max_distance` (transitively - if A is close to
    B and B is close to C, all three end up in one cluster even if A and C
    themselves are far apart).

    Why this has to happen first: a single color can cover several unrelated
    on-screen fields at once (e.g. white covers `Tperi`'s label, `etCO2`'s
    label+value, `awRR`'s label+value, `imCO2`, the CO2 waveform's axis
    numbers, and footer button captions, all simultaneously). Confirmed on
    real footage: classify_value_label_rois()'s single group-wide area split
    picks ONE proportional jump for the *entire* color group - when that
    color has several independent fields, the biggest jump can land almost
    anywhere (e.g. isolating one tiny stray box as "the only label" and
    lumping every other field's label AND value together as "values"),
    silently dropping every field caught on the wrong side. Splitting by
    proximity first means classify_value_label_rois() only ever has to find
    the boundary within ONE field's own local cluster of boxes, where the
    label(s)/value(s) size gap is actually clean.
    """
    if not rois:
        return []

    n = len(rois)
    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i: int, j: int) -> None:
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[ri] = rj

    for i in range(n):
        for j in range(i + 1, n):
            distance = math.hypot(rois[i].center_x - rois[j].center_x, rois[i].center_y - rois[j].center_y)
            if distance <= max_distance:
                union(i, j)

    clusters: Dict[int, List[RoiBox]] = {}
    for i, roi in enumerate(rois):
        clusters.setdefault(find(i), []).append(roi)
    return list(clusters.values())


def classify_value_label_rois(
    rois: Sequence[RoiBox], value_area_ratio: float = DEFAULT_VALUE_AREA_RATIO
) -> Tuple[List[RoiBox], List[RoiBox]]:
    """Rule 2: splits ONE color group's boxes into (value_candidates,
    label_candidates) by area. Expected to be called per spatial cluster
    (see _cluster_by_proximity) rather than on a whole color group directly -
    see that function's docstring for why mixing unrelated fields' boxes into
    one area-sorted list breaks this split.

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
    cluster_distance: float = DEFAULT_CLUSTER_DISTANCE,
    masks: Optional[Dict[str, np.ndarray]] = None,
) -> Tuple[List[Tuple[int, int]], List[int], Dict[int, str]]:
    """Entry point: group_rois_by_color -> _cluster_by_proximity ->
    classify_value_label_rois -> match_labels_with_values, per color group,
    per spatial cluster within that color group.

    Args:
        boxes: detector output, one (4, 2) quad per detected box (the same
            format PaddleOCR's TextDetector returns).
        image: the color-combined BGR frame detection ran on (used only to
            classify each box's color - not modified).
        value_area_ratio / max_match_distance / cluster_distance: see the
            module-level DEFAULT_* constants above.
        masks: optional pre-computed {channel: mask} for `image`, forwarded
            to group_rois_by_color to skip its internal cv2.cvtColor + 4x
            cv2.inRange recomputation. Safe to reuse pipeline.py's own masks
            here (built for annotate.py from the *raw* frame, not `image` -
            see color_masks.build_combined_mask's docstring for why the two
            are pixel-identical anyway): `image` is `frame` AND-ed with the
            OR of all active per-channel masks, so at every pixel `image`
            kept, its color is unchanged from `frame`, and at every pixel
            `image` zeroed out, no active channel's inRange could have
            matched there in the first place (that's exactly why it got
            zeroed) - re-testing inRange against a zeroed (0,0,0) pixel and
            against `frame`'s original pixel there both only ever say "no
            match", so the two mask sets can never disagree.

    Returns:
        (pairs, passthrough, channel_by_index) where:
          - pairs: a flat list of (label_box_index, value_box_index) -
            positions into the original `boxes` sequence.
          - passthrough: box indices that never made it into a matched pair -
            either their whole cluster found no confident value/label split
            at all (e.g. the detector fused a label and its value into ONE
            box itself - confirmed on real footage: NIBP readings like
            "Sys.122/80" are detected as a single box, so there's no second
            box to pair with), or their cluster DID find a split but this
            particular box didn't end up in any pair (an unmatched label, or
            a value with no label close enough). Either way it's still real,
            confidently-colored text - worth recognizing on its own rather
            than silently dropped. Confirmed on real footage: a single
            spuriously-split tiny fragment box (e.g. the detector
            occasionally carving a trailing word like "min" off a longer
            string into its own box) is enough to skew classify_value_label_
            rois' one-shot, whole-cluster area-jump split for that frame only
            - which used to silently drop every other value in the cluster
            (e.g. the actual "Sys.122/80"/"(94)" NIBP reading) on any frame
            where that stray fragment happened to appear, flickering them in
            and out of the output despite the real reading never changing.

    Only boxes appearing in `pairs` or `passthrough` are worth cropping and
    recognizing; everything else was the wrong color (or too thin a fill
    ratio to be real text - see group_rois_by_color).

    `channel_by_index` is exactly what group_rois_by_color already computed
    internally to do the pairing above - exposing it here lets a caller (see
    ocr_backend/paddle_backend.py) attach each recognized box's channel to
    its OCRResult directly, instead of annotate.py re-deriving the same
    classification a second time via color_masks.classify_channel.
    """
    pairs: List[Tuple[int, int]] = []
    passthrough: List[int] = []
    channel_by_index: Dict[int, str] = {}
    for color, color_rois in group_rois_by_color(boxes, image, masks=masks).items():
        for roi in color_rois:
            channel_by_index[roi.index] = color
        for cluster_rois in _cluster_by_proximity(color_rois, cluster_distance):
            values, labels = classify_value_label_rois(cluster_rois, value_area_ratio)
            if not values:
                passthrough.extend(r.index for r in cluster_rois)
                continue
            matched = match_labels_with_values(labels, values, max_match_distance)
            pairs.extend((label.index, value.index) for label, value in matched)
            matched_indices = {label.index for label, _ in matched} | {value.index for _, value in matched}
            passthrough.extend(r.index for r in cluster_rois if r.index not in matched_indices)
    return pairs, passthrough, channel_by_index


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
    return {
        _normalize_label_text(texts[label_idx]): _normalize_value_text(texts[value_idx])
        for label_idx, value_idx in pairs
    }


_LEADING_NOISE_RE = re.compile(r"^[^A-Za-z0-9]+")


def _normalize_label_text(text: str) -> str:
    """Strips a stray leading punctuation character recognition sometimes
    prepends to a label (confirmed on real footage: etCO2's label reads as
    "-etCO"/"-etCO2" and awRR's as '"awRR' just as often as the clean "etCO2"/
    "awRR" - a tiny stray pixel just left of the label occasionally falls
    inside the box after _tight_bbox_for_color/unclip padding and gets read as
    a leading "-"/'"'/space). Only ever touches the label side of a pair - the
    value side is left untouched since a leading "(" is meaningful there (the
    NBP mean reading) - see _normalize_value_text for the value-side
    equivalent, which preserves that one character instead of stripping it."""
    return _LEADING_NOISE_RE.sub("", text)


_VALUE_LEADING_NOISE_RE = re.compile(r"^[^A-Za-z0-9(]+")


def _normalize_value_text(text: str) -> str:
    """Strips the same kind of stray leading noise as _normalize_label_text,
    but from the value side of a pair - confirmed on real footage this
    happens there too (e.g. Tperi's value reading as " 98.8"/": 101.0"/
    "* 101.7" instead of the clean "98.8"/"101.0"/"101.7", accounting for the
    large majority of Tperi's benchmark "Wrong" results: same number,
    just not an exact string match against ground truth). A leading "(" is
    excluded from the strip set (unlike the label-side version) since it's
    meaningful on the value side - NBP's mean reading, e.g. "(104)"."""
    return _VALUE_LEADING_NOISE_RE.sub("", text).strip()


_NBP_KEYWORD_RE = re.compile(r"nbp", re.IGNORECASE)
_SYS_DIA_RE = re.compile(r"\d{2,3}\s*/\s*\d{2,3}")
_MEAN_RE = re.compile(r"\(\s*\d{1,3}\s*\)")


def clean_nbp_text(text: str) -> str:
    """Strips everything except the "NBP" keyword and the two value patterns
    (systolic/diastolic "x/y", mean "(z)") out of the NBP block's current-
    reading header box.

    That header box is a single fused string containing "NBP", "Auto 1 min",
    a timestamp, and - on frames where the detector's box regression merges
    adjacent lines (the same kind of box instability behind the "HR"
    mis-reads and the awRR/Pulse fusion elsewhere in this pipeline) -
    sometimes a second timestamp and the reading itself too. None of the
    "Auto 1 min"/timestamp noise is a vital reading; only "NBP" plus whichever
    "x/y" and "(z)" patterns happen to be present are.

    A no-op for any text without the "NBP" keyword (e.g. the already-clean
    "Sys.141/85" or "(104)" boxes elsewhere in the same block) - only this
    one specific header format needs cleaning.
    """
    if not _NBP_KEYWORD_RE.search(text):
        return text

    parts = ["NBP"]
    sys_dia = _SYS_DIA_RE.search(text)
    if sys_dia:
        parts.append(sys_dia.group())
    mean = _MEAN_RE.search(text)
    if mean:
        parts.append(mean.group())
    return " ".join(parts)


_SYS_KEYWORD_RE = re.compile(r"sys", re.IGNORECASE)


def extract_nbp_reading(texts: Iterable[str]) -> Optional[str]:
    """Builds the "141/85 (104)" reading string for a synthetic "NBP" entry
    in last_vitals.

    Unlike every other vital here, NBP's current reading can never become a
    geometric label:value pair: "Sys.141/85" renders as one unbroken string
    with no gap between the "Sys." keyword and the numbers (confirmed on real
    footage - stable across frames), so there's no second box for
    classify_value_label_rois/match_labels_with_values to split it into in
    the first place. The "(104)" mean reading is a genuinely separate box
    though, so this pulls the "x/y" out of whichever recognized text has the
    "sys" keyword and the "(z)" out of whichever text matches that pattern,
    and glues them into the one string a caller would expect from a normal
    pair's value side.

    Returns None if no "sys"-keyword text with a "x/y" value was found in
    `texts` at all (nothing worth reporting as an NBP reading this frame).
    """
    sys_value = None
    mean_value = None
    for text in texts:
        if sys_value is None and _SYS_KEYWORD_RE.search(text):
            match = _SYS_DIA_RE.search(text)
            if match:
                sys_value = match.group()
        if mean_value is None:
            match = _MEAN_RE.search(text)
            if match:
                mean_value = match.group()
        if sys_value is not None and mean_value is not None:
            break

    if sys_value is None:
        return None
    return f"{sys_value} {mean_value}" if mean_value else sys_value
