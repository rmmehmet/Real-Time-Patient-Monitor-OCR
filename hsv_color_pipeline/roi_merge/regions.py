# -*- coding: utf-8 -*-
"""
roi_merge/regions.py
=====================
Rule 1: reduces each detector box to (x, y, width, height, area, center),
groups boxes by HSV color channel, drops boxes that aren't confidently real
text, and tightens surviving boxes to their own color's pixels.
"""

from typing import Dict, List, NamedTuple, Optional, Sequence, Tuple

import numpy as np

from color_masks import build_all_masks

# `image` here is always the pipeline's already color-combined frame, so a
# channel the user toggled off contributed no pixels to it anyway - checking
# all 4 ranges is harmless and keeps this module ignorant of ACTIVE_CHANNELS_DEFAULT.
_ALL_CHANNELS_ACTIVE = {"green": True, "yellow": True, "white": True, "red": True}

# Heuristic default - rejects waveform-trace false positives (an ECG trace
# box fills ~3% of its bbox; real text fills 18-39%, measured on real footage).
DEFAULT_MIN_FILL_RATIO = 0.08

# Monitor-layout-specific static exclusion zones (x1, y1, x2, y2, capture
# resolution), added after specific real-footage failures.
EXCLUDED_REGIONS: List[Tuple[int, int, int, int]] = [
    (845, 430, 930, 480),    # imCO2's static label - desaturated gray, no channel covers it.
    (0, 645, 1280, 720),     # bottom button bar (Silence/Pause/Start/...) - static UI chrome.
    (0, 185, 80, 240),       # "Pleth" waveform channel label
    (55, 85, 120, 125),      # "1mV" waveform scale label
    (280, 25, 410, 70),      # "** Tperi" alarm-limit header (appears intermittently)
    (580, 25, 650, 70),      # "High" alarm-limit header (appears intermittently)
    (260, 455, 500, 575),    # NBP history rows below the current reading - not a vital, a trend list.
    (1070, 503, 1170, 532),  # Tperi's own alarm-limit number - lights up full-brightness green at
                             # the limit, can out-compete "Tperi" as the nearest label match.
]


def _is_excluded(roi: "RoiBox", regions: Sequence[Tuple[int, int, int, int]]) -> bool:
    """True if roi's center falls inside any of `regions`."""
    return any(x1 <= roi.center_x <= x2 and y1 <= roi.center_y <= y2 for x1, y1, x2, y2 in regions)


class RoiBox(NamedTuple):
    """One detector box reduced to exactly what this package needs.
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
    channel's fill ratio (matching pixels / box area) - tells solid text
    apart from a thin graph-line trace crossing a wide bounding box."""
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
    """Recomputes a box's extent from just the winning color's own pixels,
    instead of trusting the detector's box as-is. The detector occasionally
    fuses two adjacent same-row fields into one box (confirmed on real
    footage: awRR's "16" swallowing Pulse's value, read as "104 16"). No-op
    for a box that's already tight, so safe to apply unconditionally.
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
    """Rule 1: computes geometry for every detector box, drops boxes with no
    confident color match, tightens survivors to their winning color's own
    pixels (mutating `boxes[roi.index]` in place), and groups the rest by
    color channel.

    Args:
        masks: optional pre-computed {channel: mask} for `image`; recomputed
            internally if not given.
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
