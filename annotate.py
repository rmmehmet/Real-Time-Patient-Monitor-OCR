# -*- coding: utf-8 -*-
"""
annotate.py
===========
OCR result and color mask information are drawn on the output image. The color of the bounding box
is determined by the color channel to which the box belongs (green/yellow/red/white/gray/unknown).
"""

from typing import Dict, List

import cv2
import numpy as np

from color_masks import classify_channel
from ocr_backend.base import OCRResult
from config import CHANNEL_DRAW_COLOR


def annotate_frame(output: np.ndarray, results: List[OCRResult], masks: Dict[str, np.ndarray]) -> None:
    """Annotates the output image with OCR results and color mask information.

    Args:
        output: The image to annotate (BGR format).
        results: List of OCR results, each containing a bounding box, text, and confidence score.
        masks: Dictionary of color masks for different channels (green, yellow, red, white, gray).

    Returns:
        None. The output image is modified in place.
    """
    for bbox, text, confidence in results:
        points = np.array(bbox, dtype=np.int32)
        # bbox is a quad (4 corner points, per OCRResult's documented format) in
        # every case this project currently produces, so the center can be a
        # plain integer sum/divide instead of np.mean() spinning up numpy's
        # reduction machinery (dtype promotion to float64, ufunc dispatch) to
        # average just 4 numbers - verified bit-for-bit identical to
        # int(np.mean(...)) against 100k+ random boxes, including negative
        # coordinates. Falls back to np.mean for any other point count, so a
        # future backend that ever returns non-quad polygons still works.
        if points.shape[0] == 4:
            cx = int((int(points[0, 0]) + int(points[1, 0]) + int(points[2, 0]) + int(points[3, 0])) / 4)
            cy = int((int(points[0, 1]) + int(points[1, 1]) + int(points[2, 1]) + int(points[3, 1])) / 4)
        else:
            cx, cy = int(np.mean(points[:, 0])), int(np.mean(points[:, 1]))
        channel = classify_channel(masks, cx, cy)
        color = CHANNEL_DRAW_COLOR.get(channel, CHANNEL_DRAW_COLOR["unknown"])

        cv2.polylines(output, [points], isClosed=True, color=color, thickness=2)

        top_left = tuple(points[0])
        label = f"[{channel}] {text} ({confidence:.2f})"
        text_y = max(top_left[1] - 6, 12)
        cv2.putText(
            output, label, (top_left[0], text_y),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA,
        )


def draw_status_overlay(output: np.ndarray, status_text: str, active_channels: Dict[str, bool]) -> None:
    """Draws a status overlay on the output image with FPS, pause status, and active channel information.
    
    Args:
        output: The image to annotate (BGR format).
        status_text: Text to display for FPS or pause status.
        active_channels: Dictionary indicating which color channels are active.
        
    Returns:
        None. The output image is modified in place.
    """
    cv2.putText(output, status_text, (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2, cv2.LINE_AA)
    active_str = " ".join(f"{k}:{'ON' if v else 'off'}" for k, v in active_channels.items())
    cv2.putText(output, active_str, (10, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)