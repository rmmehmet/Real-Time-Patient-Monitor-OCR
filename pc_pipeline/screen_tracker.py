# -*- coding: utf-8 -*-
"""
screen_tracker.py
==================
OCR-based screen change detection: instead of running full detection every
frame, locks a "reference" (per-label ROI positions) once all expected
vitals are read cleanly, then reads only the known value ROIs each frame and
re-verifies the label layout every
config.screen_change_check_interval_sec seconds using OCR label identity +
position - not pixel/frame diffing (unreliable on monitor footage full of
waveforms/animations). See
docs/superpowers/specs/2026-07-27-screen-change-detection-design.md.

Deliberately dependency-free (stdlib only, no rapidfuzz) and does not import
from color_masks.py/roi_merge/pipeline.py - it only consumes plain data
(dicts/tuples/lists) that PaddleOCRBackend exposes via
self.last_confident_boxes/self.last_confident_pairs and two new backend
methods (recognize_value_rois/recognize_pending_labels_only), added
alongside its existing, unmodified detect_and_crop()/recognize_and_merge().
"""

import re
import threading
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

BBox = List[List[float]]  # quad, same shape as ocr_backend.base.BBox


def _levenshtein(a: str, b: str) -> int:
    """Classic O(len(a)*len(b)) edit distance between two strings."""
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        curr = [i] + [0] * len(b)
        for j, cb in enumerate(b, start=1):
            cost = 0 if ca == cb else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[-1]


def similarity_ratio(a: str, b: str) -> float:
    """1.0 = identical, 0.0 = completely different (case-insensitive)."""
    a, b = a.lower(), b.lower()
    longest = max(len(a), len(b))
    if longest == 0:
        return 1.0
    return 1.0 - (_levenshtein(a, b) / longest)


def match_label_to_expected(
    text: str, expected_labels: Sequence[str], threshold: float
) -> Optional[str]:
    """Returns whichever expected_labels entry `text` is most similar to, if
    that similarity clears `threshold` - tolerant of OCR misreads like
    SpO2->SP02/SpO7, etCO2->etCO. Returns None if nothing clears threshold.
    """
    best_label = None
    best_ratio = 0.0
    for expected in expected_labels:
        ratio = similarity_ratio(text, expected)
        if ratio > best_ratio:
            best_ratio = ratio
            best_label = expected
    if best_ratio >= threshold:
        return best_label
    return None


@dataclass
class LabelEntry:
    """One tracked vital's stored geometry: where its label sat (used by
    verify_reference()'s position-tolerance check) and where its value sat
    (re-cropped every tracking frame by read_tracking_frame()). high_limit/
    low_limit are the monitor's own alarm thresholds for this vital - read
    ONCE from the small dim numbers between the label and the value at
    reference-build time (see _find_limits_between()) and treated as fixed
    for the rest of the session (operators rarely change them mid-monitoring,
    and re-reading every frame would cost a detector+recognizer call for no
    real benefit)."""
    label_box: BBox
    value_box: BBox
    high_limit: Optional[float] = None
    low_limit: Optional[float] = None


@dataclass
class NbpEntry:
    """NBP never forms a geometric label:value pair (its reading is
    regex-extracted from up to two unpaired boxes) - tracked separately
    from `ScreenReference.labels`. high_limit/low_limit are NBP's own alarm
    thresholds (systolic), read once from the region to the LEFT of the
    "Sys." box - a different geometric rule than every other vital's
    between-label-and-value layout (see _find_nbp_limits())."""
    sys_box: Optional[BBox] = None
    mean_box: Optional[BBox] = None
    high_limit: Optional[float] = None
    low_limit: Optional[float] = None


@dataclass
class ScreenReference:
    labels: Dict[str, LabelEntry] = field(default_factory=dict)
    nbp: NbpEntry = field(default_factory=NbpEntry)
    created_at: float = 0.0


class ScreenTrackerState:
    """Shared between app.py's producer and consumer threads, guarded by
    `lock` - same pattern as app.py's existing active_channels_lock."""

    def __init__(self):
        self.lock = threading.Lock()
        self.mode = "cold"  # "cold" | "tracking"
        self.reference: Optional[ScreenReference] = None
        self.last_check_time = 0.0

    def snapshot(self) -> Tuple[str, Optional[ScreenReference], float]:
        """Returns (mode, reference, seconds_since_last_check) under lock -
        what the producer thread needs to decide this frame's action."""
        with self.lock:
            return self.mode, self.reference, time.time() - self.last_check_time

    def set_tracking(self, reference: ScreenReference) -> None:
        with self.lock:
            self.mode = "tracking"
            self.reference = reference
            self.last_check_time = time.time()

    def reset_check_timer(self) -> None:
        with self.lock:
            self.last_check_time = time.time()

    def set_cold(self) -> None:
        with self.lock:
            self.mode = "cold"
            self.reference = None


_SYS_KEYWORD_RE = re.compile(r"sys", re.IGNORECASE)
_SYS_DIA_RE = re.compile(r"\d{2,3}\s*/\s*\d{2,3}")
_MEAN_RE = re.compile(r"\(\s*\d{1,3}\s*\)")
# Duplicated from roi_merge/text_cleanup.py's own (private, non-exported)
# regexes rather than importing them - keeps roi_merge/ completely untouched
# and unreferenced by this module, per the design's explicit constraint.

_VALUE_LEADING_NOISE_RE = re.compile(r"^[^A-Za-z0-9(]+")
# Same rule as roi_merge/text_cleanup.py's own _normalize_value_text() - strip
# a stray leading non-alphanumeric char recognition sometimes prepends
# (e.g. " 78"/"-78"), but keep a leading "(" (NBP's mean reading, e.g.
# "(104)"). Duplicated locally rather than imported, same reasoning as the
# NBP regexes above: this file stays independent of roi_merge/. Without this,
# the same reading formats differently depending on whether it came from the
# full-detect path (which normalizes) or this tracking fast path (which
# didn't).


def _normalize_value_text(text: str) -> str:
    return _VALUE_LEADING_NOISE_RE.sub("", text).strip()


def _box_center(box: BBox) -> Tuple[float, float]:
    xs = [p[0] for p in box]
    ys = [p[1] for p in box]
    return sum(xs) / len(xs), sum(ys) / len(ys)


def _center_distance(a: BBox, b: BBox) -> float:
    ax, ay = _box_center(a)
    bx, by = _box_center(b)
    return ((ax - bx) ** 2 + (ay - by) ** 2) ** 0.5


# A tracked value's displayed width can grow frame-to-frame ("98" -> "102",
# "98.7" -> "100.2") while the fast path always re-crops the SAME quad
# fitted to the glyphs present when the reference was built - an unpadded
# quad risks silently clipping a wider reading later (and periodic
# verification never re-checks values, so a clipped value has no path to
# self-correct short of an unrelated full layout change). A fixed pixel
# margin doesn't scale across footage/resolutions/font sizes, so padding is
# proportional to the box's OWN width instead: a value gaining one more
# digit typically grows by roughly 1/(digit count) of its current width
# (e.g. "99"->"100" is +50%), so padding at a healthy fraction of the box's
# width comfortably absorbs one extra character. A floor covers short
# values (e.g. "16") whose width alone would round to a tiny, useless pad.
# Horizontal-only since digits grow wider, not taller.
_VALUE_BOX_PADDING_RATIO = 0.5
_VALUE_BOX_MIN_PADDING_PX = 15.0


def _pad_box_horizontally(box: BBox) -> BBox:
    """Pushes each corner outward (away from the box's own center) along x
    by a margin proportional to the box's own width (floored at
    _VALUE_BOX_MIN_PADDING_PX), leaving y untouched. Works for the
    axis-aligned-ish quads PaddleOCR's detector produces here without
    needing true edge normals."""
    cx, _cy = _box_center(box)
    xs = [x for x, _y in box]
    width = max(xs) - min(xs)
    padding_px = max(_VALUE_BOX_MIN_PADDING_PX, width * _VALUE_BOX_PADDING_RATIO)
    padded = []
    for x, y in box:
        if x >= cx:
            padded.append([x + padding_px, y])
        else:
            padded.append([x - padding_px, y])
    return padded


def _bbox_extent(box: BBox) -> Tuple[float, float, float, float]:
    """(x1, y1, x2, y2) axis-aligned bounding rect of a quad."""
    xs = [p[0] for p in box]
    ys = [p[1] for p in box]
    return min(xs), min(ys), max(xs), max(ys)


def _parse_limit_number(text: str) -> Optional[float]:
    """Alarm-limit text is a BARE number (int or one-decimal float, e.g.
    "130", "101.0") - requires the whole (whitespace-trimmed) string to be
    just digits and an optional single decimal point, rather than
    stripping non-digit characters out of a longer string. A label like
    "SpO2"/"etCO2" contains a real digit itself - stripping letters out of
    it would misparse it as the number "2", which previously corrupted
    results (confirmed on real footage: SpO2's limits came back as
    high=2.0 instead of high=100.0). Returns None for anything that isn't
    purely numeric.
    """
    stripped = text.strip()
    if not re.fullmatch(r"\d+(\.\d+)?", stripped):
        return None
    try:
        return float(stripped)
    except ValueError:
        return None


def _filter_small_number_results(results, reference_height: float):
    """Keeps only recognized numbers whose OWN box is clearly smaller than
    `reference_height` (the big value's box height) - a small alarm-limit
    number is comparable in size to the label's font, nowhere near as tall
    as the big current-value digits. Without this, a search window that
    overlaps into the value's own (padded) box can re-detect the big value
    itself and misparse it as a "limit". Also requires high confidence
    (>=0.85) - confirmed on real footage that a wide-enough search window
    can catch a low-confidence partial misread (e.g. a stray "4" at 0.51
    confidence from the footer button row) that still happens to parse as
    a clean number; alarm limits are safety-relevant, so a borderline read
    should be dropped rather than risk a false alarm. Returns a list of
    (parsed_float, box) tuples, in the same top-to-bottom order
    read_text_in_region already provides - the box is kept (not just the
    parsed number) so the caller can also learn WHERE the limit digits sit,
    to keep the tracked value_box from overlapping them (see
    _find_limits_between).
    """
    kept = []
    for box, text, conf in results:
        if conf < 0.85:
            continue
        parsed = _parse_limit_number(text)
        if parsed is None:
            continue
        box_height = max(p[1] for p in box) - min(p[1] for p in box)
        if reference_height > 0 and box_height > reference_height * 0.6:
            continue
        kept.append((parsed, box))
    return kept


def _max_right_x(kept: List[Tuple[float, BBox]]) -> Optional[float]:
    """Rightmost x-coordinate among a set of (parsed_float, box) results, or
    None if empty - used to learn how far right a vital's alarm-limit
    digits extend, so the tracked value_box can be clipped to start after
    them (see _find_limits_between/_find_nbp_limits)."""
    if not kept:
        return None
    return max(max(p[0] for p in box) for _parsed, box in kept)


def _high_low_from_numbers(numbers: List[float]) -> Tuple[Optional[float], Optional[float]]:
    """Only trusts a (high, low) pair if BOTH were found - a single number
    on its own could be either the high or the low limit (there's no way
    to tell which one is missing), so guessing would risk silently
    assigning it to the wrong side. Confirmed on real footage: NBP's
    search sometimes only finds one of its two limits, and guessing it was
    "high" produced a false HIGH alarm once the real (much larger) high
    limit was compared against instead. Returns (None, None) unless at
    least two numbers were found, in which case the first two (already
    top-to-bottom ordered by the caller) are (high, low)."""
    if len(numbers) < 2:
        return None, None
    return numbers[0], numbers[1]


_LIMIT_TO_VALUE_MARGIN_PX = 6.0
# Confirmed on real footage (awRR, "MH Vitals.mp4"): the value_box built for
# a vital can end up wide enough to ALSO cover its own small alarm-limit
# numbers sitting immediately to its left (e.g. "30"/"8" bleeding into the
# same crop as the big "16") - since that same value_box is re-cropped and
# recognized as a single line EVERY tracking frame (read_tracking_frame),
# the limit digits and the real value get fed to the recognizer together,
# producing a garbled merge (observed: "16" -> "416") that then trips a
# false alarm. This margin is the small gap kept between the limit digits'
# own right edge and the clipped value_box's new left edge - just enough to
# not immediately re-touch them, not a generous safety zone.


def _clip_box_left(box: BBox, min_x: float) -> BBox:
    """Pushes any corner whose x sits left of `min_x` rightward to `min_x`,
    leaving y and any corner already at/right of `min_x` untouched - trims
    a value/sys box away from a neighboring alarm-limit number's own
    footprint once that footprint's right edge is known (see
    _LIMIT_TO_VALUE_MARGIN_PX)."""
    return [[max(x, min_x), y] for x, y in box]


def _find_limits_between(
    backend, frame, label_box: BBox, value_box: BBox
) -> Tuple[Optional[float], Optional[float], Optional[float]]:
    """Reads the two small alarm-limit numbers that sit near a vital's label
    and its value (e.g. HR: "HR" label, then "130"/"50", then the big
    "123"). Searches generously - from the label's own TOP down through
    half the value's height - rather than trusting an exact gap between
    label_box.y2 and value_box.y1: `det_db_unclip_ratio` (see
    paddle_backend.py, deliberately large to stabilize thin label glyphs)
    pads BOTH boxes generously, so that gap can shrink to nothing or even
    invert (confirmed on real footage: value_box's own padded top can sit
    ABOVE label_box's padded bottom). Runs the backend's own
    detector+recognizer on just that window (see
    PaddleOCRBackend.read_text_in_region) - never a VLM. Filters out
    anything whose box is nearly as tall as the value itself (see
    _filter_small_number_results) so overlapping into the value's box
    doesn't misparse the current reading as a limit. Returns (high_limit,
    low_limit, limit_right_edge) - read_text_in_region orders top-to-bottom,
    matching how this monitor always renders the higher threshold above the
    lower one; high_limit/low_limit are None if nothing parseable survived
    filtering. limit_right_edge is the rightmost x any surviving limit digit
    reached (None if none survived) - the caller uses it to clip
    entry.value_box away from this same footprint, since that box is
    reused as-is for every tracking-frame read afterwards and confirmed on
    real footage to otherwise sometimes recognize the limit digits merged
    into the value (e.g. awRR's "16" misread as "416").
    """
    lx1, ly1, lx2, ly2 = _bbox_extent(label_box)
    vx1, vy1, vx2, vy2 = _bbox_extent(value_box)
    value_height = vy2 - vy1
    # X-range: the label's OWN extent only (not unioned with value_box,
    # which _pad_box_horizontally already stretched wide) - confirmed on
    # real footage that the wider union window bleeds into a neighboring
    # vital's text when two fields sit close together (e.g. awRR's window
    # picking up "Tperi"/"101.0" from the adjacent field).
    label_width = lx2 - lx1
    margin = label_width * 0.3
    win_x1, win_x2 = lx1 - margin, lx2 + margin
    win_y1 = ly1
    win_y2 = vy1 + value_height * 0.65
    if win_y2 <= win_y1:
        win_y2 = win_y1 + max(value_height * 0.5, (ly2 - ly1) * 3, 20.0)
    print(
        f"[alarm-limits][debug] label_box=({lx1:.0f},{ly1:.0f},{lx2:.0f},{ly2:.0f}) "
        f"value_box=({vx1:.0f},{vy1:.0f},{vx2:.0f},{vy2:.0f}) "
        f"search_window=({win_x1:.0f},{win_y1:.0f},{win_x2:.0f},{win_y2:.0f})"
    )
    results = backend.read_text_in_region(frame, win_x1, win_y1, win_x2, win_y2)
    print(f"[alarm-limits][debug] raw OCR results in window: {[(text, round(conf, 2)) for _box, text, conf in results]}")
    kept = _filter_small_number_results(results, value_height)
    high, low = _high_low_from_numbers([parsed for parsed, _box in kept])
    return high, low, _max_right_x(kept)


def _find_nbp_limits(
    backend, frame, sys_box: BBox
) -> Tuple[Optional[float], Optional[float], Optional[float]]:
    """NBP's alarm limits (e.g. 160/90) - unlike every other vital, NBP has
    no separate geometric label box (see NbpEntry/_build_nbp_reading: its
    reading is regex-extracted from the "Sys.138/83" text itself), so there
    is no "between label and value" gap to search. `sys_box` here is the
    UNPADDED box straight from confident_boxes (try_build_reference passes
    the raw box, not the already horizontally-padded nbp.sys_box).

    Confirmed on a real close-up screenshot: "160" sits immediately to the
    LEFT of "138/83", vertically WITHIN sys_box's own row (not above or
    below it) - and "90" sits one row further down, immediately left of the
    separate "(101)" mean reading (i.e. below sys_box, in the same band
    _find_nbp_limits used to search alone). Earlier attempts searching
    "to the left of the padded box" or "one box-width to the left of the
    unpadded box" both undershot because sys_box's own left edge already
    sits near the frame's left edge - there wasn't room for a margin-based
    search. This instead searches ONE region spanning from the frame's own
    left edge (x=0) through sys_box's right edge, covering sys_box's own
    row AND a band below it for the second line - wide enough to contain
    both "160" and "90" (and "Sys."/"138/83"/"(101)" too, but those are
    harmless here: _parse_limit_number's strict bare-digit match already
    rejects "138/83" (has a "/") and "(101)" (has parens), so widening the
    window to include them doesn't risk misparsing them as limits).
    Returns (high_limit, low_limit, limit_right_edge), same top-to-bottom
    ordering and same clipping use as _find_limits_between() - the caller
    clips nbp.sys_box away from this footprint too, same reasoning.
    """
    x1, y1, x2, y2 = _bbox_extent(sys_box)
    height = y2 - y1
    win_x1, win_y1 = 0.0, y1
    win_y2 = y2 + height * 2.0
    print(
        f"[alarm-limits][debug] NBP sys_box=({x1:.0f},{y1:.0f},{x2:.0f},{y2:.0f}) "
        f"search_window=({win_x1:.0f},{win_y1:.0f},{x2:.0f},{win_y2:.0f})"
    )
    results = backend.read_text_in_region(frame, win_x1, win_y1, x2, win_y2)
    print(f"[alarm-limits][debug] raw OCR results in NBP window: {[(text, round(conf, 2)) for _box, text, conf in results]}")
    kept = _filter_small_number_results(results, height)
    high, low = _high_low_from_numbers([parsed for parsed, _box in kept])
    return high, low, _max_right_x(kept)


def try_build_reference(
    confident_boxes: Dict[int, Tuple[BBox, str, float]],
    confident_pairs: Sequence[Tuple[int, int]],
    expected_labels: Sequence[str],
    similarity_threshold: float,
    backend=None,
    frame=None,
) -> Optional[ScreenReference]:
    """Called after a full recognize() while state.mode == "cold". Builds a
    ScreenReference the first time every entry in expected_labels is
    accounted for in this single frame - non-NBP labels via a confident
    geometric pair, NBP via its sys/mean passthrough boxes. Returns None if
    incomplete this frame (deliberately not "close enough" - see design's
    reference-creation gate: an unstable startup must never lock in a bad
    reference).

    `backend`/`frame` are optional (existing callers/tests that don't pass
    them keep working unchanged, just without alarm limits): when both are
    given and the reference is about to succeed, each label's high_limit/
    low_limit is read ONCE here (see _find_limits_between/_find_nbp_limits)
    and cached on the built ScreenReference for the rest of the session -
    never re-read every tracking frame, since alarm thresholds don't change
    on their own.
    """
    labels: Dict[str, LabelEntry] = {}
    for label_idx, value_idx in confident_pairs:
        if label_idx not in confident_boxes or value_idx not in confident_boxes:
            continue
        label_box, label_text, _label_conf = confident_boxes[label_idx]
        value_box, _value_text, _value_conf = confident_boxes[value_idx]
        matched = match_label_to_expected(label_text, expected_labels, similarity_threshold)
        if matched is not None and matched != "NBP" and matched not in labels:
            padded_value_box = _pad_box_horizontally(value_box)
            labels[matched] = LabelEntry(label_box=label_box, value_box=padded_value_box)

    nbp = NbpEntry()
    raw_sys_box = None  # unpadded - see _find_nbp_limits' own note on why padding breaks its search window
    if "NBP" in expected_labels:
        for _box_idx, (box, text, _conf) in confident_boxes.items():
            if nbp.sys_box is None and _SYS_KEYWORD_RE.search(text) and _SYS_DIA_RE.search(text):
                raw_sys_box = box
                nbp.sys_box = _pad_box_horizontally(box)
            if nbp.mean_box is None and _MEAN_RE.search(text):
                nbp.mean_box = _pad_box_horizontally(box)
            if nbp.sys_box is not None and nbp.mean_box is not None:
                break

    required = set(expected_labels) - {"NBP"}
    if not required.issubset(labels.keys()):
        return None
    if "NBP" in expected_labels and nbp.sys_box is None:
        return None

    if backend is not None and frame is not None:
        for label, entry in labels.items():
            try:
                entry.high_limit, entry.low_limit, limit_right_edge = _find_limits_between(
                    backend, frame, entry.label_box, entry.value_box
                )
                print(f"[alarm-limits] {label}: high={entry.high_limit} low={entry.low_limit}")
                if limit_right_edge is not None:
                    clip_x = limit_right_edge + _LIMIT_TO_VALUE_MARGIN_PX
                    box_right = max(p[0] for p in entry.value_box)
                    if clip_x < box_right:
                        entry.value_box = _clip_box_left(entry.value_box, clip_x)
            except Exception as exc:
                print(f"[alarm-limits] {label} okuma basarisiz, bu vital icin alarm devre disi: {exc}")
        if raw_sys_box is not None:
            try:
                nbp.high_limit, nbp.low_limit, limit_right_edge = _find_nbp_limits(backend, frame, raw_sys_box)
                print(f"[alarm-limits] NBP: high={nbp.high_limit} low={nbp.low_limit}")
                if limit_right_edge is not None:
                    clip_x = limit_right_edge + _LIMIT_TO_VALUE_MARGIN_PX
                    box_right = max(p[0] for p in nbp.sys_box)
                    if clip_x < box_right:
                        nbp.sys_box = _clip_box_left(nbp.sys_box, clip_x)
            except Exception as exc:
                print(f"[alarm-limits] NBP okuma basarisiz, NBP alarm devre disi: {exc}")

    return ScreenReference(labels=labels, nbp=nbp, created_at=time.time())


def check_alarms(reference: ScreenReference, vitals: Dict[str, str]) -> Dict[str, str]:
    """Simple threshold comparison - for each tracked vital with both a
    parseable current value (from `vitals`, e.g. backend.last_vitals) and a
    known high_limit/low_limit, returns {label: "HIGH"|"LOW"} for whichever
    are out of range. A vital missing from `vitals`, or whose limits were
    never successfully read (see try_build_reference), is silently skipped -
    not an error. NBP is special-cased: its vitals string looks like
    "138/83 (104)" - the alarm-relevant reading is the systolic number
    before the "/".
    """
    alarms: Dict[str, str] = {}
    for label, entry in reference.labels.items():
        if label not in vitals:
            continue
        value = _parse_limit_number(vitals[label])
        if value is None:
            continue
        if entry.high_limit is not None and value > entry.high_limit:
            alarms[label] = "HIGH"
        elif entry.low_limit is not None and value < entry.low_limit:
            alarms[label] = "LOW"

    if "NBP" in vitals and (reference.nbp.high_limit is not None or reference.nbp.low_limit is not None):
        match = _SYS_DIA_RE.search(vitals["NBP"])
        if match:
            sys_value = _parse_limit_number(match.group(0).split("/")[0])
            if sys_value is not None:
                if reference.nbp.high_limit is not None and sys_value > reference.nbp.high_limit:
                    alarms["NBP"] = "HIGH"
                elif reference.nbp.low_limit is not None and sys_value < reference.nbp.low_limit:
                    alarms["NBP"] = "LOW"

    return alarms


def verify_reference(
    reference: ScreenReference,
    pending,
    label_texts: Dict[int, Tuple[str, float]],
    similarity_threshold: float,
    position_tolerance_px: float,
    quorum_ratio: float,
) -> bool:
    """Periodic re-check: True if the screen is judged unchanged (reference
    still valid), False if changed. Never looks at value text - only the
    label identity/position `label_texts` (from
    PaddleOCRBackend.recognize_pending_labels_only()) carries.
    """
    if not reference.labels:
        return False

    dt_boxes = pending.dt_boxes
    label_indices = {label_idx for label_idx, _value_idx in pending.pairs}
    matched_count = 0
    for canonical_label, entry in reference.labels.items():
        found = False
        for idx in label_indices:
            if idx not in label_texts:
                continue
            text, _confidence = label_texts[idx]
            if match_label_to_expected(text, [canonical_label], similarity_threshold) is None:
                continue
            box = dt_boxes[idx]
            box = box.tolist() if hasattr(box, "tolist") else box
            if _center_distance(box, entry.label_box) <= position_tolerance_px:
                found = True
                break
        if found:
            matched_count += 1

    return (matched_count / len(reference.labels)) >= quorum_ratio


_NBP_SYS_KEY = "__nbp_sys__"
_NBP_MEAN_KEY = "__nbp_mean__"


def _build_nbp_reading(sys_text: Optional[str], mean_text: Optional[str]) -> Optional[str]:
    """Mirrors roi_merge/text_cleanup.py's extract_nbp_reading(), adapted
    for two already-known, separately-read texts instead of scanning many
    candidate texts - same two regexes, same output shape."""
    sys_value = None
    if sys_text:
        match = _SYS_DIA_RE.search(sys_text)
        if match:
            sys_value = match.group()
    mean_value = None
    if mean_text:
        match = _MEAN_RE.search(mean_text)
        if match:
            mean_value = match.group()
    if sys_value is None:
        return None
    return f"{sys_value} {mean_value}" if mean_value else sys_value


def read_tracking_frame(
    backend, frame, reference: ScreenReference
) -> Tuple[Dict[str, str], List[Tuple[BBox, str, float, str]]]:
    """Steady-state fast path: recognizes only the reference's known value
    ROIs (+ NBP's sys/mean boxes, if tracked) directly from `frame` - no
    detection call at all. Returns (vitals, ocr_results); ocr_results is
    OCRResult-shaped ((bbox, text, confidence, channel)) for
    annotate.annotate_frame().
    """
    quads: Dict[str, BBox] = {label: entry.value_box for label, entry in reference.labels.items()}
    if reference.nbp.sys_box is not None:
        quads[_NBP_SYS_KEY] = reference.nbp.sys_box
    if reference.nbp.mean_box is not None:
        quads[_NBP_MEAN_KEY] = reference.nbp.mean_box

    if not quads:
        return {}, []

    read = backend.recognize_value_rois(frame, quads)

    vitals: Dict[str, str] = {}
    ocr_results: List[Tuple[BBox, str, float, str]] = []
    for label, entry in reference.labels.items():
        if label in read:
            text, confidence = read[label]
            text = _normalize_value_text(text)
            vitals[label] = text
            ocr_results.append((entry.value_box, text, confidence, "tracking"))

    sys_text, sys_confidence = read.get(_NBP_SYS_KEY, (None, None))
    mean_text, mean_confidence = read.get(_NBP_MEAN_KEY, (None, None))
    nbp_reading = _build_nbp_reading(sys_text, mean_text)
    if nbp_reading is not None:
        vitals["NBP"] = _normalize_value_text(nbp_reading)
        if sys_text is not None:
            ocr_results.append((reference.nbp.sys_box, sys_text, sys_confidence, "tracking"))
        if mean_text is not None:
            ocr_results.append((reference.nbp.mean_box, mean_text, mean_confidence, "tracking"))

    return vitals, ocr_results
