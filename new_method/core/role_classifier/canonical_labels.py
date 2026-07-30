# -*- coding: utf-8 -*-
"""
canonical_labels.py
====================
Normalizes a raw recognized label string (which may be OCR-garbled, e.g.
"etCO7"/"Sp02"/"imc02") down to one of config/expected_vitals.yaml's
canonical vital names, or None if it doesn't resemble any of them closely
enough. Runs BEFORE pairing - pairing.py always works with canonical
names, never raw OCR text (see role_classifier/__init__.py:classify_frame).
"""
from typing import Dict, List, Optional

from rapidfuzz import fuzz

from config.settings import SETTINGS


def normalize_label(raw_text: str, expected_vitals: Dict[str, List[str]], threshold: float = None) -> Optional[str]:
    threshold = threshold if threshold is not None else SETTINGS.label_normalize_threshold
    text_lower = raw_text.strip().lower().replace(" ", "")

    # Exact/alias hit first - cheap and avoids a close-but-wrong fuzzy pick
    # when the text is already a known alias verbatim.
    for canonical, aliases in expected_vitals.items():
        if text_lower == canonical.lower().replace(" ", ""):
            return canonical
        if text_lower in (a.lower().replace(" ", "") for a in aliases):
            return canonical

    best_canonical, best_score = None, 0.0
    for canonical, aliases in expected_vitals.items():
        for candidate in [canonical] + list(aliases):
            score = fuzz.ratio(text_lower, candidate.lower().replace(" ", ""))
            if score > best_score:
                best_canonical, best_score = canonical, score

    if best_score >= threshold:
        return best_canonical
    return None
