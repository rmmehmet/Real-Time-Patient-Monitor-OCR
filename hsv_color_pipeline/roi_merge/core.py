# -*- coding: utf-8 -*-
"""
roi_merge/core.py
===================
prepare_ocr_rois(): the single entry point tying regions -> clustering ->
classification -> matching together, per color group.
"""

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .classification import DEFAULT_VALUE_AREA_RATIO, classify_value_label_rois
from .clustering import DEFAULT_CLUSTER_DISTANCE, _cluster_by_proximity
from .matching import DEFAULT_MAX_MATCH_DISTANCE, match_labels_with_values
from .regions import group_rois_by_color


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
    per spatial cluster within that group.

    Args:
        boxes: detector output, one (4, 2) quad per detected box.
        image: color-combined BGR frame detection ran on (classification only, not modified).
        masks: optional pre-computed {channel: mask} for `image`; skips
            recomputation in group_rois_by_color if given.

    Returns:
        (pairs, passthrough, channel_by_index):
          - pairs: flat list of (label_box_index, value_box_index).
          - passthrough: box indices never matched (no confident split, or
            unpaired) - still real text, worth recognizing standalone.
          - channel_by_index: the color each box's index was grouped under,
            so a caller can attach it to each OCRResult without re-deriving it.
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
