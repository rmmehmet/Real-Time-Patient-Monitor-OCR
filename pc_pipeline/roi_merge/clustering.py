# -*- coding: utf-8 -*-
"""
roi_merge/clustering.py
========================
Rule 0 - runs BEFORE the area-based label/value split: splits one color
group into spatially-separate clusters (union-find over center-to-center
distance), so classify_value_label_rois only ever compares boxes belonging
to the same on-screen field.
"""

import math
from typing import Dict, List, Sequence

from .regions import RoiBox

# Max center-to-center distance (pixels, capture resolution) for two same-
# color boxes to count as one on-screen field cluster.
DEFAULT_CLUSTER_DISTANCE = 220.0


def _cluster_by_proximity(rois: Sequence[RoiBox], max_distance: float) -> List[List[RoiBox]]:
    """Groups `rois` transitively by proximity (A-B close and B-C close puts
    all three in one cluster even if A-C are far apart). Necessary because a
    single color can cover several unrelated on-screen fields at once (e.g.
    white covers Tperi's label, etCO2, awRR, footer captions) - without
    clustering first, the area-jump split picks one boundary for the whole
    color and can silently drop fields caught on the wrong side.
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
