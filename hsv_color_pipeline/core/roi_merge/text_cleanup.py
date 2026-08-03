# -*- coding: utf-8 -*-
"""
roi_merge/text_cleanup.py
===========================
Cleans up recognized text for the label/value pairs prepare_ocr_rois()
produces, and assembles the final {label: value} vitals dict.
"""

import re
from typing import Dict, Iterable, Mapping, Optional, Sequence, Tuple


def build_label_value_output(pairs: Sequence[Tuple[int, int]], texts: Mapping[int, str]) -> Dict[str, str]:
    """Assembles the final {label_text: value_text} dict from matched
    (label_index, value_index) pairs and text recognized per original box
    index - intentionally nothing else (no bbox/area/color/confidence).
    """
    return {
        _normalize_label_text(texts[label_idx]): _normalize_value_text(texts[value_idx])
        for label_idx, value_idx in pairs
    }


_LEADING_NOISE_RE = re.compile(r"^[^A-Za-z0-9]+")


def _normalize_label_text(text: str) -> str:
    """Strips a stray leading punctuation char recognition sometimes
    prepends to a label (e.g. etCO2 reads as "-etCO2"). Label side only - a
    leading "(" is meaningful on the value side (NBP's mean reading).
    """
    return _LEADING_NOISE_RE.sub("", text)


_VALUE_LEADING_NOISE_RE = re.compile(r"^[^A-Za-z0-9(]+")


def _normalize_value_text(text: str) -> str:
    """Same stray-leading-noise strip as the label side, but keeps a
    leading "(" (NBP's mean reading, e.g. "(104)").
    """
    return _VALUE_LEADING_NOISE_RE.sub("", text).strip()


_NBP_KEYWORD_RE = re.compile(r"nbp", re.IGNORECASE)
_SYS_DIA_RE = re.compile(r"\d{2,3}\s*/\s*\d{2,3}")
_MEAN_RE = re.compile(r"\(\s*\d{1,3}\s*\)")


def clean_nbp_text(text: str) -> str:
    """Strips everything except the "NBP" keyword and the sys/dia ("x/y")
    and mean ("(z)") patterns out of the NBP header box, which fuses "NBP",
    "Auto 1 min", a timestamp, and sometimes the reading itself into one
    string. No-op for text without the "NBP" keyword.
    """
    if not _NBP_KEYWORD_RE.search(text):
        return text

    parts = ["NBP"]
    sys_dia = _SYS_DIA_RE.search(text)
    if sys_dia:
        parts.append(sys_dia.group())
    mean = _MEAN_RE.search(text)
    if mean:
        parts.append(mean.group())
    return " ".join(parts)


_SYS_KEYWORD_RE = re.compile(r"sys", re.IGNORECASE)


def extract_nbp_reading(texts: Iterable[str]) -> Optional[str]:
    """Builds the "141/85 (104)" string for a synthetic "NBP" vitals entry.
    NBP's reading never forms a geometric label:value pair - "Sys.141/85"
    renders as one unbroken string - so this pulls "x/y" from whichever text
    has the "sys" keyword and "(z)" from whichever matches the mean pattern.

    Returns:
        The glued reading string, or None if no "sys"-keyword text with an
        "x/y" was found.
    """
    sys_value = None
    mean_value = None
    for text in texts:
        if sys_value is None and _SYS_KEYWORD_RE.search(text):
            match = _SYS_DIA_RE.search(text)
            if match:
                sys_value = match.group()
        if mean_value is None:
            match = _MEAN_RE.search(text)
            if match:
                mean_value = match.group()
        if sys_value is not None and mean_value is not None:
            break

    if sys_value is None:
        return None
    return f"{sys_value} {mean_value}" if mean_value else sys_value
