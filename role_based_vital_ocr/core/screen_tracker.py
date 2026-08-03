# -*- coding: utf-8 -*-
"""
screen_tracker.py
==================
Faz B performance layer: once classify_frame() has read the SAME set of
vitals confidently for `reference_lock_frames` consecutive cold frames, lock
a ScreenReference (each vital's known label/value box position) and switch
to a fast steady-state path that re-crops+recognizes ONLY those known boxes
every frame (OCREngine.recognize_rois - no detector call at all) instead of
re-running full detect+classify. A periodic "verify" frame (every
verify_interval_sec) spends one full detect + label-only re-recognize to
confirm the layout hasn't changed; if too few labels still read back
correctly, the reference is dropped and the next frame returns to COLD mode.

Deliberately does NOT take a hardcoded "expected vitals" list the way
pc_pipeline/'s screen_tracker did - this project's alias table spans 3
different monitor brands at once, and no single fixed list would ever all
appear together on one real screen. Instead, try_build_reference() locks
onto whatever label SET classify_frame empirically reports as stable across
consecutive frames - the reference adapts to whichever monitor is actually
connected, keeping the "no monitor-specific hardcoding" principle intact
into the performance layer too.

`on_reference_lost` itself only logs - the actual screen-change/alarm-banner
event detection (Faz C, core/screen_events.py) and persistent-loss-triggered
screen-state classification (core/screen_state_classifier.py) both live in
the orchestration layer (core/pipeline.py), keeping this module's own state
machine unchanged. `ReferenceLossTracker` (below) is the one Faz C addition
that lives here instead - it's pure counting logic with no dependency on
either of those modules, and `ScreenTrackerState` needs to own an instance
of it so `set_tracking()` can reset it on every successful (re)lock.
"""
import threading
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from config.settings import SETTINGS
from roles import BBox, RawOCRBox, ScreenLayout
from units_status import VitalStatus

_DIGIT_GROWTH_PAD_RATIO = 0.5
# History of this constant (previously a SYMMETRIC _VALUE_BOX_PADDING_RATIO/
# _VALUE_BOX_MIN_PADDING_PX pair, both padding sides equally):
#
#   1. pc_pipeline's own screen_tracker padded 0.5 ratio / 15px floor on
#      BOTH sides - SpO2's value box ("100", 249x152px) grew ~125px on EACH
#      side, far enough to swallow its own label, alarm limits, AND the
#      next vital's label into the SAME crop ("A*100"/"U=99" instead of
#      "100"/"99").
#   2. Reduced to 0.08 ratio / 6px floor (both sides) - fixed SpO2, but
#      Tperi (whose label/limit column sits only ~13px from its value box)
#      still intermittently bled a stray "#" from it.
#   3. Reduced to 0 ratio / 0px floor (both sides) - full-video
#      value_benchmark.py --tracking: 91.5% OVERALL (vs. Faz A's
#      always-full-detect 91.7% - essentially matching it), but SpO2's OWN
#      accuracy told a different story once measured in isolation: 99.7%
#      baseline -> 80.8% tracking, 125/125 Wrong all on ground_truth="100"
#      (see benchmark/diagnose_spo2.py). SpO2 in this video oscillates
#      99<->100 faster than verify_interval_sec (5s default); the box
#      locked/refreshed while showing "99" keeps that width until the next
#      periodic VERIFY, so every frame in between crops "100"'s third
#      digit off the box's far-from-label edge and reads "101" (confirmed
#      via diagnose_spo2.py: box x2 stuck at "99"'s ~1087 instead of
#      "100"'s ~1157, x1/label-side edge unchanged both times).
#   4. Tried a small FIXED 3px floor on BOTH sides specifically to give
#      "100" a hair more edge margin - full re-run: OVERALL dropped to
#      84.9%, WORSE on nearly every vital (NBP 82.2%->48.3%, Tperi
#      98.0%->89.0%, HR 93.7%->88.0%), and didn't even fully fix SpO2
#      (84.1%, barely better than step 3's 79.9%). Reverted - on this
#      monitor's tight spacing, ANY symmetric padding reaches far enough
#      toward the label/limit side to reintroduce bleed on more vitals
#      than it was meant to help.
#   5. Tried padding ONLY the side facing AWAY from the value's own label
#      (comparing label/value center-x to guess a "growth direction"), by a
#      flat 0.5x-height ratio, reasoning that the label-facing side is
#      exactly where every prior step's bleed came from (steps 1/2/4 all
#      padded symmetrically) so the far side should be free to use. Full
#      re-run: fixed SpO2 completely (99.7%, 0 Wrong) but badly regressed
#      Pulse (94.9%->52.7%) and awRR (95.8%->66.7%) - confirmed via
#      value_report_tracking.csv: predicted text gained a stray "*"/"1"
#      appended to an otherwise-correct reading ("122"->"122*", "16"->
#      "16*", awRR 100% of its 195 new Wrong rows).
#   6. Added a real-measured-gap cap on top of step 5's direction guess
#      (this label's own rejected alarm-limit candidates - see
#      role_classifier.FrameResult.limit_source_boxes - plus every OTHER
#      already-known vital's label/value box), scaled down further for
#      safety margin: fixed Pulse/awRR (both gained real gaps far below the
#      flat pad - awRR ~12px, Pulse ~45px - so capping fixed the bleed) and
#      pushed OVERALL 90.7%->94.0%, but Tperi got WORSE each iteration
#      (98.5%->97.4%->96.2%). Diagnosed via a fixture-geometry check:
#      Tperi's label sits ABOVE its value box (no horizontal relationship
#      at all - the label/value center-x comparison step 5 used is
#      essentially noise for a vertically-stacked pair), and its value
#      grows in the OPPOSITE direction from what the label-position guess
#      predicted ("100.1"->"10.1" clipping on the guessed-safe side, "$"
#      bleeding in on the guessed-label side - direction was backwards).
#   7. Tried dropping the direction guess entirely - pad BOTH sides
#      independently, each capped by its own measured gap (including this
#      label's own label box as a neighbor, since a label only genuinely
#      constrains a side if it vertically overlaps the value - which
#      self-excludes a "stacked above" layout like HR/Tperi's). Reasoning:
#      since most of this monitor's labels sit ABOVE their value (no
#      vertical overlap - confirmed on HR too, not just Tperi), the label
#      essentially never acts as a real constraint on EITHER side, so both
#      sides commonly fell back to the FULL uncapped flat ratio pad at
#      once - roughly doubling the total unconstrained width per box versus
#      step 6 (which only ever let ONE side reach the uncapped flat pad).
#      Full re-run: catastrophic, OVERALL 94.0%->71.9% (NBP collapsed to
#      0.5%, HR to 69.7%, Pulse to 73.0%) - reverted immediately, this is
#      exactly the "each fix reveals a new, WORSE problem" signal to stop
#      tweaking the formula rather than try a 4th variant (see
#      superpowers:systematic-debugging's Phase 4.5).
#
# Reverted to step 6 (label-position-guessed direction + real-gap cap) as
# the best net result actually measured: SpO2 fixed (99.7%), awRR/HR
# IMPROVED over the pre-Faz-B-fix baseline, Pulse partially recovered
# (94.9%->90.0%, a real but small regression), and Tperi has one accepted
# residual regression (98.5%->96.2%) - the monitor genuinely has only
# ~9-12px of real space between Tperi's value and its own alarm-limit
# column, less than a full digit's width can safely use without touching
# real neighboring text; this is the same class of accepted trade-off as
# SpO2's own pre-existing "100"/"101" edge-crop quirk noted in step 3.
_NEIGHBOR_GAP_SAFETY_RATIO = 0.5  # never use more than half the real measured gap


def _growth_direction(value_bbox: BBox, label_bbox: Optional[BBox]) -> Optional[str]:
    """Which side of `value_bbox` faces AWAY from its paired label -
    "left"/"right", or None if there's no label to compare against (in
    which case no padding is applied at all). A value string is expected to
    grow toward this side if it gains an extra digit; the label-facing
    side keeps zero padding, since that's exactly where bleed into
    neighboring label/limit text came from historically (see this module's
    padding-history comment above). Known limitation, accepted (see step 7
    above): this is only a real signal when the label sits BESIDE the value
    (shares its vertical band) - for a "stacked above" layout it's a coin
    flip, which is exactly Tperi's one remaining accepted regression."""
    if label_bbox is None:
        return None
    lx1, _ly1, lx2, _ly2 = label_bbox
    vx1, _vy1, vx2, _vy2 = value_bbox
    label_center = (lx1 + lx2) / 2
    value_center = (vx1 + vx2) / 2
    return "right" if label_center <= value_center else "left"


def _nearest_gap(value_bbox: BBox, direction: str, neighbor_bboxes: List[BBox]) -> Optional[float]:
    """Smallest real horizontal gap from `value_bbox`'s `direction` edge to
    any of `neighbor_bboxes` that vertically overlaps it - None if no
    neighbor overlaps (open space, no measured constraint)."""
    vx1, vy1, vx2, vy2 = value_bbox
    best_gap = None
    for nx1, ny1, nx2, ny2 in neighbor_bboxes:
        if ny2 < vy1 or ny1 > vy2:
            continue  # no vertical overlap - not actually beside this box
        if direction == "right" and nx1 >= vx2:
            gap = nx1 - vx2
        elif direction == "left" and nx2 <= vx1:
            gap = vx1 - nx2
        else:
            continue
        if best_gap is None or gap < best_gap:
            best_gap = gap
    return best_gap


def _pad_bbox_directional(
    bbox: BBox, label_bbox: Optional[BBox], neighbor_bboxes: Optional[List[BBox]] = None,
) -> BBox:
    """Grows `bbox` ONLY on the side facing away from its label (see
    _growth_direction), capped by the real measured gap to the nearest
    vertically-overlapping neighbor on that side (or the flat ratio if
    nothing constrains it - open space)."""
    x1, y1, x2, y2 = bbox
    direction = _growth_direction(bbox, label_bbox)
    if direction is None:
        return (x1, y1, x2, y2)

    pad = (y2 - y1) * _DIGIT_GROWTH_PAD_RATIO
    gap = _nearest_gap(bbox, direction, neighbor_bboxes or [])
    if gap is not None:
        pad = min(pad, gap * _NEIGHBOR_GAP_SAFETY_RATIO)
    pad = max(pad, 0.0)

    if direction == "right":
        return (x1, y1, x2 + pad, y2)
    return (x1 - pad, y1, x2, y2)


def _collect_neighbor_bboxes(
    label: str,
    limit_source_boxes: Dict[str, List[RawOCRBox]],
    label_boxes: Dict[str, RawOCRBox],
    value_source_boxes: Dict[str, List[RawOCRBox]],
) -> List[BBox]:
    """Every real, currently-known box that a directional pad must not grow
    into: this label's OWN rejected alarm-limit candidates (the tightest
    constraint in practice - see this module's padding-history comment),
    this label's OWN label box (only actually constrains a side if it
    vertically overlaps the value box - see _nearest_gap - which is exactly
    the "beside" layouts like HR/SpO2, and naturally excludes itself for a
    "stacked above" layout like Tperi's), plus every OTHER vital's label
    and value box already known this frame/lock-window. Deliberately does
    NOT need the full raw OCR box list - all of this is already exposed on
    FrameResult, nothing new to plumb through classify_frame's callers."""
    neighbors: List[BBox] = [b.bbox for b in limit_source_boxes.get(label, [])]
    own_label_box = label_boxes.get(label)
    if own_label_box is not None:
        neighbors.append(own_label_box.bbox)
    for other_label, box in label_boxes.items():
        if other_label != label:
            neighbors.append(box.bbox)
    for other_label, boxes in value_source_boxes.items():
        if other_label != label:
            neighbors.extend(b.bbox for b in boxes)
    return neighbors


def _union_bboxes(*bbox_lists: List[BBox]) -> List[BBox]:
    """Dedup-merges any number of bbox lists - used to accumulate a label's
    neighbor set across multiple frames/verifies without unbounded growth
    from re-adding the same, still-stationary neighbor box every time."""
    seen: Dict[BBox, None] = {}
    for bboxes in bbox_lists:
        for bbox in bboxes:
            seen.setdefault(bbox, None)
    return list(seen.keys())


@dataclass
class ScreenReference:
    label_boxes: Dict[str, BBox] = field(default_factory=dict)
    # canonical label -> ordered quad-name list (1 entry for a simple
    # vital's value box, 1-2 for a composite's ratio[+mean] boxes)
    value_quads_by_label: Dict[str, List[str]] = field(default_factory=dict)
    # flat quad-name -> bbox pool, fed straight to OCREngine.recognize_rois
    quads: Dict[str, BBox] = field(default_factory=dict)
    # unit read once at lock time (see Aşama 1.7) - units don't change
    # frame to frame, no need to re-detect them every tracking frame
    units: Dict[str, Optional[str]] = field(default_factory=dict)
    # Every real neighboring box ever seen near each label's value box,
    # ACCUMULATED (union, never forgotten) across the lock window and every
    # subsequent verify - used to cap _pad_bbox_directional's growth margin.
    # Deliberately a running union rather than "whatever this one verify
    # frame detected": a single verify frame occasionally misses detecting a
    # real nearby alarm-limit/indicator glyph (OCR noise), which would
    # otherwise silently remove the safety cap for that one verify's
    # refreshed box and let padding bleed straight into it - confirmed on
    # real video (benchmark/diagnose_pulse.py): Pulse's box widened by a
    # full uncapped pad on exactly the verify frames where its neighboring
    # "*" wasn't detected that frame, then self-corrected on the next verify
    # where it was. Once a neighbor is seen ONCE, it's remembered for the
    # rest of the reference's life - the same "one frame's miss shouldn't
    # erase accumulated evidence" principle try_build_reference already
    # uses for the vital set itself.
    neighbor_bboxes: Dict[str, List[BBox]] = field(default_factory=dict)
    created_at: float = 0.0


class ReferenceLossTracker:
    """Counts CONSECUTIVE verify-quorum failures and reports when a
    persistent (not just transient) loss threshold is crossed - the trigger
    for core/screen_state_classifier.py's LLM-based screen classification
    (Faz C revision). A single lost verify is expected noise; only a run of
    `persistent_loss_cycles` in a row is worth the LLM's cost."""

    def __init__(self, persistent_loss_cycles: int = None):
        self._consecutive_lost_cycles = 0
        self.persistent_loss_cycles = (
            persistent_loss_cycles if persistent_loss_cycles is not None else SETTINGS.persistent_loss_cycles
        )

    def on_verify_failed(self) -> bool:
        """Returns True if the persistent-loss threshold is crossed (or
        already was) this call."""
        self._consecutive_lost_cycles += 1
        return self._consecutive_lost_cycles >= self.persistent_loss_cycles

    def on_reference_rebuilt(self) -> None:
        self._consecutive_lost_cycles = 0


class ScreenTrackerState:
    """Shared between a producer thread (decides frame kind) and a consumer
    thread (does the actual detect/recognize/classify work) - guarded by
    `lock`, same pattern pc_pipeline's own screen_tracker used."""

    def __init__(
        self,
        reference_lock_frames: int = None,
        verify_interval_sec: float = None,
        quorum_ratio: float = None,
        persistent_loss_cycles: int = None,
    ):
        self.lock = threading.Lock()
        self.mode = "cold"  # "cold" | "tracking"
        self.reference: Optional[ScreenReference] = None
        self.last_check_time = 0.0
        self.reference_lock_frames = reference_lock_frames or SETTINGS.reference_lock_frames
        self.verify_interval_sec = (
            verify_interval_sec if verify_interval_sec is not None else SETTINGS.verify_interval_sec
        )
        self.quorum_ratio = quorum_ratio if quorum_ratio is not None else SETTINGS.label_match_quorum_ratio
        # Consumer-thread-only bookkeeping for the lock gate - never read by
        # the producer thread, so it doesn't need `lock`. See
        # try_build_reference's docstring: this accumulates a UNION across
        # the lock window rather than requiring the exact same set on every
        # single frame, so one vital's transient OCR miss doesn't throw away
        # every OTHER vital's already-accumulated evidence.
        self.consecutive_stable_frames = 0
        self.last_label_set: Optional[frozenset] = None
        self.pending_value_source_boxes: dict = {}
        self.pending_label_boxes: dict = {}
        self.pending_limit_source_boxes: dict = {}
        self.pending_units: dict = {}
        # Faz C (screen_events.py) - the layout (vital set + paused flag)
        # observed the last time a reference locked or verify-extended.
        # Deliberately NOT touched by _reset_pending()/set_cold() - it must
        # survive the COLD gap between an old reference dropping and a new
        # one locking, so pipeline.py's next successful lock has something
        # to compare the new layout against (see detect_screen_change).
        self.last_known_layout: Optional[ScreenLayout] = None
        # Faz C (screen_state_classifier.py) - reset whenever a reference
        # (re)locks (see set_tracking), so only a PERSISTENT run of losses
        # (not one that ends in a successful re-lock) ever reaches the
        # LLM-trigger threshold.
        self.reference_loss_tracker = ReferenceLossTracker(persistent_loss_cycles)

    def _reset_pending(self) -> None:
        self.consecutive_stable_frames = 0
        self.last_label_set = None
        self.pending_value_source_boxes = {}
        self.pending_label_boxes = {}
        self.pending_limit_source_boxes = {}
        self.pending_units = {}

    def snapshot(self) -> Tuple[str, Optional[ScreenReference], float]:
        """(mode, reference, seconds_since_last_check) - what the producer
        thread needs to decide this frame's kind."""
        with self.lock:
            return self.mode, self.reference, time.time() - self.last_check_time

    def set_tracking(self, reference: ScreenReference) -> None:
        with self.lock:
            self.mode = "tracking"
            self.reference = reference
            self.last_check_time = time.time()
        self._reset_pending()
        self.reference_loss_tracker.on_reference_rebuilt()

    def reset_check_timer(self) -> None:
        with self.lock:
            self.last_check_time = time.time()

    def set_cold(self) -> None:
        with self.lock:
            self.mode = "cold"
            self.reference = None
            # Faz C: also marks the start of this cold period, so a caller
            # stuck in COLD (never relocking - e.g. a genuine menu screen
            # with no readable vitals) can still tick
            # reference_loss_tracker roughly every verify_interval_sec
            # instead of it being stuck at 1 forever (see pipeline.py's
            # _maybe_lock_reference - a real TRACKING->VERIFY failure isn't
            # the only way to reach a persistent loss).
            self.last_check_time = time.time()
        self._reset_pending()


def try_build_reference(frame_result, state: ScreenTrackerState) -> Optional[ScreenReference]:
    """Called after a full classify_frame() while state.mode == "cold".

    Accumulates a UNION of confidently-read vitals ACROSS the lock window,
    rather than requiring the exact same full set on every single frame.
    Locks once that union has stopped growing (no NEW vital joined) for
    `state.reference_lock_frames` consecutive frames.

    An earlier version of this function compared frame_result's set
    directly against the previous frame's set, resetting the counter to 0
    on any mismatch (including "vital X was momentarily unreadable this one
    frame"). Confirmed on real video: with 7 real vitals each carrying
    nonzero per-frame OCR noise, that design almost never saw all 7 agree
    on the same exact frame, so it only ever locked the 2 "easiest" vitals
    (Tperi/SpO2) - and because a TRACKING-mode frame skips full
    classification entirely, every vital left OUT of that small reference
    then vanished from the output for the rest of the tracking window, a
    severe accuracy regression relative to Faz A's always-full-detect
    behavior. Accumulating a union instead means one vital's transient miss
    costs nothing - already-seen vitals stay in `state.pending_*` regardless
    of whether they happen to reappear in this exact frame - so the
    reference converges toward the monitor's full real vital set instead of
    whichever subset happened to align on N consecutive frames by chance.
    """
    current_labels = frozenset(frame_result.value_source_boxes.keys())

    state.pending_value_source_boxes.update(frame_result.value_source_boxes)
    state.pending_label_boxes.update(frame_result.label_boxes)
    state.pending_limit_source_boxes.update(frame_result.limit_source_boxes)
    for label in current_labels:
        state.pending_units[label] = frame_result.vitals[label].get("unit")

    union_labels = frozenset(state.pending_value_source_boxes.keys())
    if not union_labels:
        state.consecutive_stable_frames = 0
        state.last_label_set = None
        return None

    if union_labels == state.last_label_set:
        state.consecutive_stable_frames += 1
    else:
        state.last_label_set = union_labels
        state.consecutive_stable_frames = 1

    if state.consecutive_stable_frames < state.reference_lock_frames:
        return None

    quads: Dict[str, BBox] = {}
    value_quads_by_label: Dict[str, List[str]] = {}
    neighbor_bboxes_by_label: Dict[str, List[BBox]] = {}

    for label, boxes in state.pending_value_source_boxes.items():
        label_box = state.pending_label_boxes.get(label)
        label_bbox = label_box.bbox if label_box is not None else None
        neighbor_bboxes = _collect_neighbor_bboxes(
            label, state.pending_limit_source_boxes, state.pending_label_boxes, state.pending_value_source_boxes,
        )
        neighbor_bboxes_by_label[label] = neighbor_bboxes
        names = []
        for i, box in enumerate(boxes):
            name = f"{label}#{i}"
            quads[name] = _pad_bbox_directional(box.bbox, label_bbox, neighbor_bboxes)
            names.append(name)
        value_quads_by_label[label] = names

    label_boxes = {label: box.bbox for label, box in state.pending_label_boxes.items()}

    return ScreenReference(
        label_boxes=label_boxes, value_quads_by_label=value_quads_by_label,
        quads=quads, units=dict(state.pending_units), neighbor_bboxes=neighbor_bboxes_by_label,
        created_at=time.time(),
    )


def read_tracking_frame(engine, frame, reference: ScreenReference) -> Dict[str, dict]:
    """Steady-state fast path: recognizes ONLY the reference's known quads
    directly from `frame` - no detector call at all (see
    OCREngine.recognize_rois). A composite vital (2 quads: ratio + mean)
    is reassembled the same "ratio mean" text shape
    pattern_filter.build_bp_composites originally produced."""
    if not reference.quads:
        return {}

    read = engine.recognize_rois(frame, reference.quads)

    vitals: Dict[str, dict] = {}
    for label, quad_names in reference.value_quads_by_label.items():
        texts = [read[name][0].strip() for name in quad_names if name in read and read[name][0].strip()]
        if not texts:
            continue
        vitals[label] = {
            "value": " ".join(texts),
            "unit": reference.units.get(label),
            "status": VitalStatus.OK.value,
            "raw_label": label,
        }
    return vitals


def extend_or_verify_reference(
    reference: ScreenReference, frame_result, quorum_ratio: float,
) -> Tuple[Optional[ScreenReference], bool]:
    """Periodic re-check, called on a "verify" frame AFTER a full
    classify_frame() (unlike a plain label-only re-recognize, a full
    classify also discovers labels that have appeared SINCE the reference
    locked - see below for why that matters).

    Returns (new_reference_or_None, layout_unchanged):
      - layout_unchanged=False means too few of the reference's ALREADY-
        TRACKED labels still read as OK this frame - the caller should
        drop to COLD. new_reference is None in this case.
      - layout_unchanged=True means the reference is still valid. If this
        fresh full result found any label NOT already in the reference,
        the returned reference EXTENDS the original with them (their
        boxes as read just now); labels already tracked keep their
        ORIGINAL locked quad unchanged (stability over freshness - see
        read_tracking_frame, which is what actually re-reads them every
        tracking frame, not this).

    Why extend rather than only verify: confirmed on real video, a
    reference locked early (as soon as ANY subset stabilizes - see
    try_build_reference) can lock in while the monitor is still
    initializing and most vitals are still blank placeholders. A plain
    "did the tracked labels survive" check would confirm Tperi/SpO2
    forever and never notice that HR/Pulse/awRR/etCO2/NBP have since
    started displaying real values - this project's whole point is
    reading ALL of a monitor's vitals, not whichever few happened to
    render first. Extending here means the reference converges onto the
    monitor's full vital set within one verify_interval_sec of it actually
    appearing, instead of never.
    """
    tracked_labels = set(reference.value_quads_by_label.keys())
    if not tracked_labels:
        return None, False

    still_ok = sum(1 for label in tracked_labels if frame_result.vitals.get(label, {}).get("status") == "OK")
    if still_ok / len(tracked_labels) < quorum_ratio:
        return None, False

    quads = dict(reference.quads)
    value_quads_by_label = dict(reference.value_quads_by_label)
    label_boxes = dict(reference.label_boxes)
    units = dict(reference.units)

    # REFRESH every label this fresh frame found - not just new ones. A
    # value's digit count can grow between lock time and now ("83" -> "100"),
    # and even with _pad_bbox_directional's growth-side margin (sized for
    # roughly one extra digit - see this module's padding-history comment)
    # a box fitted to the OLD width can still clip a reading that grew by
    # MORE than one digit, since a "tracking" frame never re-measures
    # anything itself. Confirmed on real video: HR's locked box (fitted to
    # a 2-digit reading) clipped every subsequent 3-digit reading
    # ("101" -> "10") for the rest of the run once HR climbed past 99 -
    # refreshing on every verify (every verify_interval_sec) bounds how long
    # that clipping can persist instead of leaving it permanent.
    neighbor_bboxes_by_label: Dict[str, List[BBox]] = dict(reference.neighbor_bboxes)
    for label, boxes in frame_result.value_source_boxes.items():
        label_box = frame_result.label_boxes.get(label)
        label_bbox = label_box.bbox if label_box is not None else None
        # Union this verify's freshly-detected neighbors with every neighbor
        # ever seen for this label before - see ScreenReference.neighbor_bboxes'
        # own docstring for why a single verify frame's detection miss must
        # not erase previously-accumulated evidence.
        fresh_neighbors = _collect_neighbor_bboxes(
            label, frame_result.limit_source_boxes, frame_result.label_boxes, frame_result.value_source_boxes,
        )
        neighbor_bboxes = _union_bboxes(reference.neighbor_bboxes.get(label, []), fresh_neighbors)
        neighbor_bboxes_by_label[label] = neighbor_bboxes
        names = []
        for i, box in enumerate(boxes):
            name = f"{label}#{i}"
            quads[name] = _pad_bbox_directional(box.bbox, label_bbox, neighbor_bboxes)
            names.append(name)
        value_quads_by_label[label] = names
        units[label] = frame_result.vitals[label].get("unit")
        if label in frame_result.label_boxes:
            label_boxes[label] = frame_result.label_boxes[label].bbox

    extended = ScreenReference(
        label_boxes=label_boxes, value_quads_by_label=value_quads_by_label,
        quads=quads, units=units, neighbor_bboxes=neighbor_bboxes_by_label, created_at=reference.created_at,
    )
    return extended, True


def on_reference_lost(reason: str, matched_ratio: Optional[float], timestamp: float) -> None:
    """Stub: the ONLY thing this project's Faz B does when tracking fails a
    verify check is log it and let the caller fall back to COLD mode next
    frame. No alarm/notification/event logic here by design - see this
    module's own docstring. A future project hooks its own logic in by
    replacing this function (or subscribing to whatever calls it).
    `matched_ratio` is None when the caller doesn't have an exact figure to
    report (e.g. extend_or_verify_reference's own bool-only "unchanged" half)."""
    ratio_text = f"{matched_ratio:.2f}" if matched_ratio is not None else "n/a"
    print(f"[screen_tracker] reference lost: {reason} (matched_ratio={ratio_text}) at {timestamp:.1f}")
