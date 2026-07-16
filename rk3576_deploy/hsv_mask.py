# -*- coding: utf-8 -*-
"""
hsv_mask.py
=============
Ana projedeki (real-time-ocr/color_masks.py) HSV renk maskeleme mantigi ile
BIREBIR ayni esik degerleri kullanan, tek fonksiyona indirgenmis versiyon.

Neden birlesik tek maske?
    Renk kanallarini (green/yellow/red/white/gray) ayri ayri detection'a
    vermek yerine hepsi TEK bir goruntude birlestirilir (bitwise_or) - boylece
    detection modeli frame basina SADECE BIR KEZ calisir (ana projenin
    ana optimizasyonu, bkz. ../color_masks.py::build_combined_mask).
"""
import cv2
import numpy as np


def _mask(hsv: np.ndarray, low: list, high: list) -> np.ndarray:
    return cv2.inRange(hsv, np.array(low), np.array(high))


def build_combined_mask(frame_bgr: np.ndarray, active_channels: dict) -> np.ndarray:
    """../color_masks.py::build_all_masks + build_combined_mask ile ayni mantik,
    tek fonksiyonda birlestirildi (ara maskeleri saklamiyoruz, sadece birlesigi).

    Args:
        frame_bgr: Orijinal BGR kare.
        active_channels: {"green": bool, "yellow": bool, "red": bool, "white": bool, "gray": bool}

    Returns:
        Aktif renk kanallarinin birlesigi disindaki her yerin siyah oldugu BGR goruntu.
    """
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    combined_mask = np.zeros(hsv.shape[:2], dtype=np.uint8)

    if active_channels.get("green", True):
        combined_mask |= _mask(hsv, [50, 25, 25], [70, 255, 255])
    if active_channels.get("yellow", True):
        combined_mask |= _mask(hsv, [25, 80, 80], [40, 255, 255])
    if active_channels.get("red", True):
        combined_mask |= _mask(hsv, [0, 70, 50], [10, 255, 255])
        combined_mask |= _mask(hsv, [170, 70, 50], [180, 255, 255])
    if active_channels.get("white", True):
        combined_mask |= _mask(hsv, [0, 0, 168], [172, 111, 255])
    if active_channels.get("gray", True):
        combined_mask |= _mask(hsv, [0, 0, 115], [180, 25, 135])

    return cv2.bitwise_and(frame_bgr, frame_bgr, mask=combined_mask)
