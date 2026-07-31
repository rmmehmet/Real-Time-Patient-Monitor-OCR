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

Screen-CHANGE detection (an event you'd act on - alarm, notification, log)
is explicitly out of scope, per the project brief: `on_reference_lost` is a
stub that only logs. A future Faz C event-handling project would hook in
here without needing to change anything above this line.
"""
import threading
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from config.settings import SETTINGS
from roles import BBox
from units_status import VitalStatus

_VALUE_BOX_PADDING_RATIO = 0.0
_VALUE_BOX_MIN_PADDING_PX = 0.0
# Deliberately ZERO - confirmed on the same real video that ANY nonzero
# margin, even a small fixed one, costs more accuracy than it buys back.
# History of this constant:
#
#   1. pc_pipeline's own screen_tracker padded 0.5 ratio / 15px floor -
#      SpO2's value box ("100", 249x152px) grew ~125px on EACH side, far
#      enough to swallow its own label, alarm limits, AND the next vital's
#      label into the SAME crop ("A*100"/"U=99" instead of "100"/"99").
#   2. Reduced to 0.08 ratio / 6px floor - fixed SpO2, but Tperi (whose
#      label/limit column sits only ~13px from its value box) still
#      intermittently bled a stray "#" from it.
#   3. Reduced to 0 ratio / 0px floor - full-video value_benchmark.py
#      --tracking: 91.5% OVERALL (vs. Faz A's always-full-detect 91.7% -
#      essentially matching it), with one residual quirk: SpO2 occasionally
#      reads "100" as "101" (a genuinely tight glyph-edge crop, not a
#      neighbor bleed - both are 3 chars, nothing is clipped).
#   4. Tried a small FIXED 3px floor specifically to give "100" a hair more
#      edge margin - full re-run: OVERALL dropped to 84.9%, WORSE on nearly
#      every vital (NBP 82.2%->48.3%, Tperi 98.0%->89.0%, HR 93.7%->88.0%),
#      and didn't even fully fix SpO2 (84.1%, barely better than step 3's
#      79.9%). Reverted - on this monitor's tight spacing, 3px reaches far
#      enough to reintroduce bleed on more vitals than it was meant to help.
#
# SpO2's residual "100"/"101" ambiguity is accepted as-is (see the module's
# own results/README write-up) - it costs less accuracy than any padding
# tried so far to fix it.


def _pad_bbox_horizontally(bbox: BBox) -> BBox:
    x1, y1, x2, y2 = bbox
    width = x2 - x1
    pad = max(_VALUE_BOX_MIN_PADDING_PX, width * _VALUE_BOX_PADDING_RATIO)
    return (x1 - pad, y1, x2 + pad, y2)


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
    created_at: float = 0.0


class ScreenTrackerState:
    """Shared between a producer thread (decides frame kind) and a consumer
    thread (does the actual detect/recognize/classify work) - guarded by
    `lock`, same pattern pc_pipeline's own screen_tracker used."""

    def __init__(
        self,
        reference_lock_frames: int = None,
        verify_interval_sec: float = None,
        quorum_ratio: float = None,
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
        self.pending_units: dict = {}

    def _reset_pending(self) -> None:
        self.consecutive_stable_frames = 0
        self.last_label_set = None
        self.pending_value_source_boxes = {}
        self.pending_label_boxes = {}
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

    def reset_check_timer(self) -> None:
        with self.lock:
            self.last_check_time = time.time()

    def set_cold(self) -> None:
        with self.lock:
            self.mode = "cold"
            self.reference = None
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

    for label, boxes in state.pending_value_source_boxes.items():
        names = []
        for i, box in enumerate(boxes):
            name = f"{label}#{i}"
            quads[name] = _pad_bbox_horizontally(box.bbox)
            names.append(name)
        value_quads_by_label[label] = names

    label_boxes = {label: box.bbox for label, box in state.pending_label_boxes.items()}

    return ScreenReference(
        label_boxes=label_boxes, value_quads_by_label=value_quads_by_label,
        quads=quads, units=dict(state.pending_units), created_at=time.time(),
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
    # and with zero horizontal padding (see _pad_bbox_horizontally's own
    # docstring for why it's zero) a box fitted to the OLD width silently
    # clips the new, wider reading forever, since a "tracking" frame never
    # re-measures anything. Confirmed on real video: HR's locked box (fitted
    # to a 2-digit reading) clipped every subsequent 3-digit reading
    # ("101" -> "10") for the rest of the run once HR climbed past 99 -
    # refreshing on every verify (every verify_interval_sec) bounds how long
    # that clipping can persist instead of leaving it permanent.
    for label, boxes in frame_result.value_source_boxes.items():
        names = []
        for i, box in enumerate(boxes):
            name = f"{label}#{i}"
            quads[name] = _pad_bbox_horizontally(box.bbox)
            names.append(name)
        value_quads_by_label[label] = names
        units[label] = frame_result.vitals[label].get("unit")
        if label in frame_result.label_boxes:
            label_boxes[label] = frame_result.label_boxes[label].bbox

    extended = ScreenReference(
        label_boxes=label_boxes, value_quads_by_label=value_quads_by_label,
        quads=quads, units=units, created_at=reference.created_at,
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
