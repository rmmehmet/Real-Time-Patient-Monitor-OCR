# -*- coding: utf-8 -*-
"""
hsv_mask.py
=============
Ana projedeki (real-time-ocr/color_masks.py) HSV renk maskeleme mantigi ile
BIREBIR ayni esik degerleri kullanan, bu klasore ozel (parent'tan import
etmeyen) versiyon - kart RKNN modelleri disinda hicbir dosyaya bagimli
olmadan calisabilsin diye boyle.

Kanallar: green, yellow, white, red (gray kaldirildi - ana projede de
kaldirildi). white ve red, hue ekseninde 0/179 siniriyla "sarildigi" icin
ikiser araligin OR'uyla olusuyor - degerler hsv-find.py ile gercek monitor
goruntusunden orneklendi (bkz. ../color_masks.py'nin ayni sabitleri).

Neden birlesik tek maske?
    Renk kanallarini ayri ayri detection'a vermek yerine hepsi TEK bir
    goruntude birlestirilir (bitwise_or) - boylece detection modeli frame
    basina SADECE BIR KEZ calisir (ana projenin ana optimizasyonu, bkz.
    ../color_masks.py::build_combined_mask).
"""
import cv2
import numpy as np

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

# ../color_masks.py'nin ayni sabiti (_MASK_STABILIZE_KERNEL) ile birebir ayni:
# cv2.inRange sert bir piksel-basi esik oldugu icin, ince bir karakterin
# (kucuk harf, parantez, NBP'nin "(94)" gibi kutulari) anti-aliasing kenar
# pikselleri kareden kareye ufak video/sikistirma gurultusuyle maskeye girip
# cikiyor - bu da statik ekran metni icin bile tespit edilen kutunun boyutunun
# kareden kareye degismesine yol aciyor. Kucuk bir close (dilate+erode - bu
# gurultunun bir stroke'a actigi 1px'lik bosluklari doldurur) maskenin seklini
# stroke'u kalinlastirmadan stabilize eder.
_MASK_STABILIZE_KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))


def _single_range_mask(hsv, low, high):
    return cv2.inRange(hsv, low, high)


def _wrapped_range_mask(hsv, low1, high1, low2, high2):
    mask1 = cv2.inRange(hsv, low1, high1)
    mask2 = cv2.inRange(hsv, low2, high2)
    return cv2.bitwise_or(mask1, mask2, dst=mask1)


def build_all_masks(frame_bgr: np.ndarray, active_channels: dict) -> dict:
    """../color_masks.py::build_all_masks ile ayni mantik: her aktif kanal
    icin tek-kanalli (0/255) bir binary mask dondurur (BGR degil).

    Args:
        frame_bgr: Orijinal BGR kare.
        active_channels: {"green": bool, "yellow": bool, "white": bool, "red": bool}

    Returns:
        {"green": mask, "yellow": mask, ...} - sadece aktif kanallar icin.
    """
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    masks = {}
    if active_channels.get("green", True):
        masks["green"] = _single_range_mask(hsv, GREEN_LOW, GREEN_HIGH)
    if active_channels.get("yellow", True):
        masks["yellow"] = _single_range_mask(hsv, YELLOW_LOW, YELLOW_HIGH)
    if active_channels.get("white", True):
        masks["white"] = _wrapped_range_mask(hsv, WHITE_LOW1, WHITE_HIGH1, WHITE_LOW2, WHITE_HIGH2)
    if active_channels.get("red", True):
        masks["red"] = _wrapped_range_mask(hsv, RED_LOW1, RED_HIGH1, RED_LOW2, RED_HIGH2)
    return masks


def build_combined_mask(frame_bgr: np.ndarray, active_channels: dict) -> np.ndarray:
    """../color_masks.py::build_all_masks + build_combined_mask ile ayni mantik:
    aktif kanallarin tek-kanalli maskelerini OR'lar, sonucu frame'e TEK sefer
    uygular (renkli metin disi her yer siyah kalan BGR goruntu).
    """
    masks = build_all_masks(frame_bgr, active_channels)
    if not masks:
        return np.zeros_like(frame_bgr)

    mask_iter = iter(masks.values())
    combined_mask = next(mask_iter).copy()
    for mask in mask_iter:
        cv2.bitwise_or(combined_mask, mask, dst=combined_mask)

    # bkz. yukaridaki _MASK_STABILIZE_KERNEL notu - close, yerinde (dst=combined_mask,
    # bu noktadan sonra morfoloji-oncesi hali okuyan kimse yok).
    cv2.morphologyEx(combined_mask, cv2.MORPH_CLOSE, _MASK_STABILIZE_KERNEL, dst=combined_mask)

    return cv2.bitwise_and(frame_bgr, frame_bgr, mask=combined_mask)


def classify_channel(masks: dict, x1: int, y1: int, x2: int, y2: int) -> str:
    """../color_masks.py::classify_channel ile ayni mantik: kutunun TUM
    bolgesi uzerinden coğunluk oyu (her kanalin maskesinde en cok eslesen
    piksel sayisina sahip olan kazanir) - sadece merkez piksele degil, çünkü
    merkez piksel harfler arasi bosluga denk gelebiliyor.
    """
    if not masks:
        return "unknown"

    h, w = next(iter(masks.values())).shape[:2]
    x1c = max(0, min(int(x1), w - 1))
    y1c = max(0, min(int(y1), h - 1))
    x2c = max(0, min(int(x2), w - 1))
    y2c = max(0, min(int(y2), h - 1))
    if x2c < x1c or y2c < y1c:
        return "unknown"

    best_name, best_count = "unknown", 0
    for name, mask in masks.items():
        count = int(np.count_nonzero(mask[y1c:y2c + 1, x1c:x2c + 1]))
        if count > best_count:
            best_count, best_name = count, name
    return best_name


def classify_channel_with_fill_ratio(masks: dict, x1: int, y1: int, x2: int, y2: int):
    """../roi_merge.py::_classify_with_fill_ratio ile ayni mantik: kazanan
    kanal adiyla birlikte, o kutunun ne kadarinin gercekten renkli piksel
    oldugunu (fill_ratio = eslesen piksel / kutu alani) da dondurur - ince bir
    dalga formu cizgisinin (EKG/Pleth/CO2) genis ama neredeyse bos bir kutuyu
    "metin" diye isaretlemesini ayirt etmek icin (gercek metin kutunun
    onemli bir kismini doldurur, ince bir egri neredeyse hicbirini doldurmaz).
    """
    if not masks:
        return "unknown", 0.0

    h, w = next(iter(masks.values())).shape[:2]
    x1c = max(0, min(int(x1), w - 1))
    y1c = max(0, min(int(y1), h - 1))
    x2c = max(0, min(int(x2), w - 1))
    y2c = max(0, min(int(y2), h - 1))
    if x2c < x1c or y2c < y1c:
        return "unknown", 0.0

    area = (x2c - x1c + 1) * (y2c - y1c + 1)
    best_name, best_count = "unknown", 0
    for name, mask in masks.items():
        count = int(np.count_nonzero(mask[y1c:y2c + 1, x1c:x2c + 1]))
        if count > best_count:
            best_count, best_name = count, name
    return best_name, (best_count / area if area else 0.0)
