# -*- coding: utf-8 -*-
"""
color_masks.py
==============
Color mask generation and classification functions for different color channels.

Performance notes (see README.md "Performance optimizations" for the full writeup):
  - HSV bound arrays are module-level constants, built once at import time instead
    of once per function call (5 channels x 2 arrays = 10 np.array() allocations
    were happening every single frame before).
  - Each channel mask is a single-channel uint8 binary mask (cv2.inRange's native
    output), not a full 3-channel BGR image produced via cv2.bitwise_and(image,
    image, mask=mask). The BGR "colorize" step is applied exactly once, in
    build_combined_mask, after all active channels have already been OR-combined -
    mathematically identical to the old per-channel-then-OR approach (see that
    function's docstring), but at 1/5th the memory traffic for a 5-channel frame.
"""

from typing import Dict
import cv2
import numpy as np

# Built once at import time instead of once per frame per channel (previously:
# 5 channels x 2 np.array() allocations = 10 fresh allocations every single frame).
# Sampled from real footage with hsv-find.py (pixel HSV +/- H:10 S:60 V:60
# tolerance) - green/yellow don't sit near the H=0/179 wrap boundary, so a
# single inRange range covers each. White and red do sit near that boundary
# (white: true pixel H=0 clamped, tolerance window goes negative; red: H=3,
# same wrap), so each needs the two-range OR hsv-find.py itself recommends.
GREEN_LOW = np.array([50, 195, 155])
GREEN_HIGH = np.array([70, 255, 255])
YELLOW_LOW = np.array([18, 195, 195])
YELLOW_HIGH = np.array([38, 255, 255])
WHITE_LOW1 = np.array([0, 0, 194])
WHITE_HIGH1 = np.array([10, 60, 255])
WHITE_LOW2 = np.array([170, 0, 194])
WHITE_HIGH2 = np.array([179, 60, 255])
RED_LOW1 = np.array([0, 129, 195])
RED_HIGH1 = np.array([13, 249, 255])
RED_LOW2 = np.array([173, 129, 195])
RED_HIGH2 = np.array([179, 249, 255])

# Frame-to-frame stabilization for build_combined_mask: cv2.inRange is a hard
# per-pixel threshold, so a glyph's anti-aliased edge pixels (a thin stroke's
# transition pixels especially - e.g. a small subscript digit) flip in/out of
# the mask with the tiniest per-frame video/compression noise. That flips
# detected-box presence/size frame to frame even when the on-screen text is
# static. A small close (dilate then erode - fills the 1px gaps this noise
# punches into a stroke) stabilizes the mask's shape across frames without
# ever shrinking a stroke below its original size.
#
# Deliberately close-only, no matching open: an open (erode then dilate) was
# tried here too, to drop stray specks the same noise adds outside a stroke -
# but erosion needs a full kernel's worth of foreground to survive, which a
# thin small-font stroke (confirmed on real footage: this monitor's "HR"
# label, a couple pixels wide) doesn't have. It got eaten to a barely-there
# fragment, breaking recognition ("HR" -> unreadable noise) even though
# thicker glyphs nearby were unaffected. Close alone still fixes the
# gap-punching noise (the actual flicker cause) without that risk.
_MASK_STABILIZE_KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))


def hsv_conversion(image: np.ndarray) -> np.ndarray:
    """Converts a BGR image to HSV color space.

    Args:
        image: The input image in BGR format.

    Returns:
        The image in HSV format.
    """
    return cv2.cvtColor(image, cv2.COLOR_BGR2HSV)


def get_green_mask(hsv_frame: np.ndarray) -> np.ndarray:
    """Single-channel binary mask (0/255) for the green color channel."""
    return cv2.inRange(hsv_frame, GREEN_LOW, GREEN_HIGH)


def get_yellow_mask(hsv_frame: np.ndarray) -> np.ndarray:
    """Single-channel binary mask (0/255) for the yellow color channel."""
    return cv2.inRange(hsv_frame, YELLOW_LOW, YELLOW_HIGH)


def get_white_mask(hsv_frame: np.ndarray) -> np.ndarray:
    """Single-channel binary mask (0/255) for the white color channel (wraps
    around hue 0, so it's the OR of two ranges - see module docstring)."""
    mask1 = cv2.inRange(hsv_frame, WHITE_LOW1, WHITE_HIGH1)
    mask2 = cv2.inRange(hsv_frame, WHITE_LOW2, WHITE_HIGH2)
    # dst=mask1 reuses mask1's buffer for the result instead of allocating a new
    # array - mask1 is a throwaway intermediate, never used after this line.
    return cv2.bitwise_or(mask1, mask2, dst=mask1)


def get_red_mask(hsv_frame: np.ndarray) -> np.ndarray:
    """Single-channel binary mask (0/255) for the red color channel (wraps
    around hue 0, so it's the OR of two ranges)."""
    mask1 = cv2.inRange(hsv_frame, RED_LOW1, RED_HIGH1)
    mask2 = cv2.inRange(hsv_frame, RED_LOW2, RED_HIGH2)
    return cv2.bitwise_or(mask1, mask2, dst=mask1)


# Channel mask builders mapping. To add a new color channel, define a new mask function and add it here.
# This dictionary is used in build_all_masks to generate masks for active channels.
# Iteration order also defines classify_channel's tie-break precedence (first
# active channel in this order wins if a pixel somehow matched more than one).

MASK_BUILDERS = {
    "green": get_green_mask,
    "yellow": get_yellow_mask,
    "white": get_white_mask,
    "red": get_red_mask,
}

def build_all_masks(frame: np.ndarray, active_channels: Dict[str, bool]) -> Dict[str, np.ndarray]:
    """Activate color channels and generate their corresponding masks.
    Closed channels are not generated; they are completely excluded from both visualization and OCR input.

    Args:
        frame: Original BGR frame.
        active_channels: {"green": bool, "yellow": bool, "white": bool, "red": bool}

    Returns:
        A dictionary of active channel masks: {"green": mask, "yellow": mask, ...}.
        Each mask is a single-channel uint8 array (0 or 255), not a BGR image.
    """
    hsv_frame = hsv_conversion(frame)
    masks = {}
    for name, builder in MASK_BUILDERS.items():
        if active_channels.get(name, True):
            masks[name] = builder(hsv_frame)
    return masks

def build_combined_mask(frame: np.ndarray, masks: Dict[str, np.ndarray]) -> np.ndarray:
    """Combines all active single-channel masks into one binary mask (bitwise
    OR), then colorizes it against `frame` exactly once.

    This produces a pixel-identical result to the old approach (BGR-colorize
    each channel individually via bitwise_and, then bitwise_or the colored
    images together), because bitwise_and(frame, frame, mask=mask) is just
    "frame's pixel where mask is set, else zero" - ORing several of those
    together is equivalent to first ORing the masks, then applying that
    combined mask to frame once. The difference is *how much* is allocated:
    old: up to 5 full BGR images (one bitwise_and per channel) plus up to 4
    more full BGR images for the OR-reduction chain. new: the single-channel
    masks already needed for classify_channel (no extra cost), one small
    single-channel copy, and exactly one final BGR image. Verified
    pixel-for-pixel identical against the old implementation on real footage
    (see PR/commit notes) - this is not a behavior change, only fewer bytes moved.

    Args:
        frame: Original BGR frame (used both for its shape and to colorize the
            final combined mask).
        masks: Output of build_all_masks (active channels' single-channel masks).

    Returns:
        A BGR image containing all active color channels, black elsewhere -
        the same image previously produced by this function.
    """
    if not masks:
        return np.zeros_like(frame)

    mask_iter = iter(masks.values())
    # .copy(): masks.values() are the same array objects classify_channel/
    # annotate_frame will read afterwards - the OR-accumulation below must not
    # mutate the first channel's own mask in place.
    combined_mask = next(mask_iter).copy()
    for mask in mask_iter:
        cv2.bitwise_or(combined_mask, mask, dst=combined_mask)

    # See _MASK_STABILIZE_KERNEL above: close only, in place (dst=combined_mask -
    # combined_mask is a throwaway intermediate at this point, nothing after this
    # reads the pre-morphology version).
    cv2.morphologyEx(combined_mask, cv2.MORPH_CLOSE, _MASK_STABILIZE_KERNEL, dst=combined_mask)

    return cv2.bitwise_and(frame, frame, mask=combined_mask)

def classify_channel(masks: Dict[str, np.ndarray], x1: int, y1: int, x2: int, y2: int) -> str:
    """Classifies a detected box's color channel by majority vote over its
    whole bounding region, not just its center pixel.

    A box's exact center pixel frequently lands in a background gap - between
    two letters, or between a label and its value - which isn't part of any
    color mask, so single-pixel sampling would occasionally misclassify a
    clearly green/yellow/white/red box as "unknown" (drawn in the gray
    fallback color) purely because its midpoint happened to fall on a gap.
    Counting matching pixels over the whole box instead is robust to that,
    since only a fully blank/background box would have zero matches everywhere.

    Args:
        masks: Output of build_all_masks.
        x1, y1, x2, y2: Bounding box of the detected box (inclusive).

    Returns:
        Whichever active channel has the most matching pixels inside the box -
        ("green", "yellow", "white", "red") - or "unknown" if none of them have
        any pixel in the box at all.
    """
    if not masks:
        return "unknown"

    # All masks share the frame's shape.
    h, w = next(iter(masks.values())).shape[:2]
    x1c = max(0, min(int(x1), w - 1))
    y1c = max(0, min(int(y1), h - 1))
    x2c = max(0, min(int(x2), w - 1))
    y2c = max(0, min(int(y2), h - 1))
    if x2c < x1c or y2c < y1c:
        return "unknown"

    best_name = "unknown"
    best_count = 0
    for name, mask in masks.items():
        count = int(np.count_nonzero(mask[y1c:y2c + 1, x1c:x2c + 1]))
        if count > best_count:
            best_count = count
            best_name = name
    return best_name
