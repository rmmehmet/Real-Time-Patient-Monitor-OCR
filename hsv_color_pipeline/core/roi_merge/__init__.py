# -*- coding: utf-8 -*-
"""
roi_merge/__init__.py
=======================
Public API of the roi_merge package - re-exported here unchanged so
existing importers (e.g. ocr_backend/paddle_backend.py's
`from roi_merge import (...)`) keep working without modification.

Package layout:
    regions.py        - rule 1: color grouping + box geometry (RoiBox)
    clustering.py      - rule 0: spatial clustering (_cluster_by_proximity)
    classification.py  - rule 2: value/label split by area jump
    matching.py         - rule 3: nearest-neighbor label<->value pairing
    core.py             - prepare_ocr_rois(): glues the 4 rules together
    text_cleanup.py      - recognized-text normalization + output assembly
"""

from .classification import DEFAULT_VALUE_AREA_RATIO
from .clustering import DEFAULT_CLUSTER_DISTANCE
from .core import prepare_ocr_rois
from .matching import DEFAULT_MAX_MATCH_DISTANCE
from .regions import DEFAULT_MIN_FILL_RATIO, EXCLUDED_REGIONS, RoiBox, group_rois_by_color
from .text_cleanup import build_label_value_output, clean_nbp_text, extract_nbp_reading

__all__ = [
    "prepare_ocr_rois",
    "build_label_value_output",
    "clean_nbp_text",
    "extract_nbp_reading",
    "RoiBox",
    "group_rois_by_color",
    "DEFAULT_VALUE_AREA_RATIO",
    "DEFAULT_MAX_MATCH_DISTANCE",
    "DEFAULT_MIN_FILL_RATIO",
    "DEFAULT_CLUSTER_DISTANCE",
    "EXCLUDED_REGIONS",
]
