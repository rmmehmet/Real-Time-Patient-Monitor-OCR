# -*- coding: utf-8 -*-
"""
vocabulary_filter.py
=====================
Position-free CHROME/HEADER classification by fuzzy string match against
config/vocabulary.yaml's word lists. Never looks at bbox/confidence - a
button is a button regardless of where it is on screen (that's the whole
point of this project, see the plan's project brief).
"""
from typing import Optional

from rapidfuzz import fuzz

from config.settings import SETTINGS
from roles import Role


def _best_ratio(text: str, candidates) -> float:
    text_lower = text.strip().lower()
    if not candidates:
        return 0.0
    return max(fuzz.ratio(text_lower, c.lower()) for c in candidates)


def classify_vocabulary(text: str, vocabulary: dict, threshold: float = None) -> Optional[Role]:
    threshold = threshold if threshold is not None else SETTINGS.vocabulary_fuzzy_threshold
    chrome_words = vocabulary.get("chrome_buttons", []) + vocabulary.get("waveform_channel_labels", [])
    header_words = vocabulary.get("patient_info_words", [])

    if _best_ratio(text, chrome_words) >= threshold:
        return Role.CHROME
    if _best_ratio(text, header_words) >= threshold:
        return Role.HEADER
    return None


def is_bp_keyword(text: str, vocabulary: dict, threshold: float = None) -> bool:
    threshold = threshold if threshold is not None else SETTINGS.bp_keyword_fuzzy_threshold
    keywords = vocabulary.get("bp_component_keywords", [])
    return _best_ratio(text, keywords) >= threshold
