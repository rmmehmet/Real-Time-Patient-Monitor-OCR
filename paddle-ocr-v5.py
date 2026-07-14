# -*- coding: utf-8 -*-
"""
paddleocr_rec_only_hsv.py
==========================
DET'SIZ PIPELINE DENEMESI: PaddleOCR'in detection (det) modulu
TAMAMEN DEVRE DISI. ROI'ler HSV renk maskeleme + kumeleme (dilate +
contour) ile klasik CV yontemleriyle bulunur; PaddleOCR SADECE
recognition (rec) modeli olarak, her ROI crop'u uzerinde det=False
parametresiyle cagirilir.

Bu, bu proje boyunca konustugumuz nihai mimari: RK3576'nin 6 TOPS'luk
NPU'su dinamik boyutlu, agir bir det modelini calistirmak icin uygun
degil; ama kucuk, sabit boyuta yakin crop'lar uzerinde SADECE rec
modelini calistirmak, NPU'nun gucune uygun bir is yuku profili.

Bu script bir "sonuc gozlemleme" araci: DataFrame/CSV kaydi YOK.

Kurulum (Windows, kendi makinende):
    pip install paddlepaddle paddleocr opencv-python numpy

Calistirma:
    python paddleocr_rec_only_hsv.py

Tuslar:
    q  -> cikis
    1  -> Yesil (Green)  maskesini ac/kapa
    2  -> Sari  (Yellow) maskesini ac/kapa
    3  -> Kirmizi (Red)  maskesini ac/kapa
    4  -> Beyaz (White)  maskesini ac/kapa
    space -> duraklat/devam et

NASIL CALISIR:
    1) HSV renk maskeleme (repo'daki pre_processing.py ile ayni
       araliklar) ile yesil/sari/kirmizi/beyaz kanallari cikarilir.
    2) Kanallar birlestirilip (bitwise OR) dilate edilir, findContours
       ile BIRDEN FAZLA bagimsiz metin kumesi (blob) bulunur -- her
       biri HR, SpO2, RESP gibi bagimsiz bir deger/etiket grubuna
       karsilik gelir (roi_detector projesindeki kumeleme mantiginin
       basitlestirilmis hali).
    3) HER kume icin, orijinal (dilate edilmemis) maskeden kucuk bir
       crop alinir.
    4) Bu crop, PaddleOCR'a det=False, cls=False parametreleriyle
       verilir -- yani PaddleOCR'in det CNN'i HIC CALISMAZ, sadece
       rec modeli crop'un TAMAMINI TEK BIR metin satiri olarak kabul
       edip okur. Kume zaten tek bir deger/etiket icerecek sekilde
       kirpildigi icin bu varsayim gecerlidir.
    5) Sonuc (metin + guven skoru), kumenin zaten bilinen kutu
       koordinatlariyla birlikte frame uzerine cizilir -- det=False
       modunda ayrica bir bbox donmez, kutu zaten crop'un kendisidir.

NOT: PaddleOCR surumleri arasinda det=False modunun donus formati
degisebilir. `parse_rec_only_result` fonksiyonu birkac olasi formati
esnek sekilde ayristirmaya calisir; hata alirsan o fonksiyonu
kendi surumune gore guncelle.

DALGA FORMU (ECG/RESP/Pleth) ELEME:
    Det kaldirilinca, "bu sekil metne benziyor mu" zekasi da kayboldu
    (o zekayi normalde det modelinin kendisi sagliyordu). Bu yuzden
    find_roi_clusters SADECE renk+boyuta bakarak dalga formu
    cizgilerini de birer kume sayabiliyordu. Bunu duzeltmek icin
    filter_waveform_boxes eklendi: her kumenin (orijinal, dilate
    EDILMEMIS piksellerden hesaplanan) aspect_ratio + fill_ratio +
    stroke_width degerlerine bakar. Uzun+ince+seyrek-dolu (yuksek
    aspect, dusuk fill, ince stroke) kumeler dalga formu sayilip elenir;
    rakam/etiket kumeleri (kisa+dolgun) bu kriterlere uymadigi icin
    ETKILENMEZ.
"""

import time

import cv2
import numpy as np
from paddleocr import PaddleOCR


# ---------------------------------------------------------------------------
# Ayarlar
# ---------------------------------------------------------------------------

VIDEO_PATH = r"C:\Users\mehmet\Desktop\real-time-ocr\videos\MH Vitals.mp4"

PROCESS_EVERY_N_FRAMES = 1
REC_BATCH_NUM = 16

# Kumeleme (clustering) icin dilate kernel boyutu (genislik, yukseklik).
CLUSTER_DILATE_KERNEL = (25, 9)
CLUSTER_MIN_WIDTH = 15
CLUSTER_MIN_HEIGHT = 10
CLUSTER_PADDING = 8

# Guven skoru bu esigin altinda olan sonuclar cizilmez (gurultu/bos crop'lari elemek icin).
MIN_CONFIDENCE = 0.30

# Dalga formu (ECG/RESP/Pleth) eleme: uzun+ince+seyrek-dolu kumeler bu
# kriterlere gore filtrelenir. Rakam/etiket kumeleri (kisa, dolgun,
# kalin) bu esiklere uymadigi icin ETKILENMEZ.
WAVEFORM_MIN_ASPECT_RATIO = 3.0    # bu degerin uzerindeki genislik/yukseklik orani "uzun" sayilir
WAVEFORM_MAX_FILL_RATIO = 0.22    # bu degerin altindaki doluluk orani "seyrek" sayilir
WAVEFORM_MAX_STROKE_WIDTH = 4.0   # bu degerin altindaki cizgi kalinligi "ince" sayilir

CHANNEL_DRAW_COLOR = {
    "green": (0, 255, 0),
    "yellow": (0, 255, 255),
    "red": (0, 0, 255),
    "white": (255, 255, 255),
    "unknown": (180, 180, 180),
}


# ---------------------------------------------------------------------------
# HSV renk maskeleme (repo'daki pre_processing.py ile birebir ayni araliklar)
# ---------------------------------------------------------------------------

def hsv_conversion(image: np.ndarray) -> np.ndarray:
    """BGR goruntuyu HSV'ye cevirir."""
    return cv2.cvtColor(image, cv2.COLOR_BGR2HSV)


def get_green_mask(hsv_frame: np.ndarray, image: np.ndarray) -> np.ndarray:
    """Yesil renk araligindaki pikselleri birakir, gerisini siyaha boyar."""
    low_green = np.array([50, 25, 25])
    high_green = np.array([70, 255, 255])
    mask = cv2.inRange(hsv_frame, low_green, high_green)
    return cv2.bitwise_and(image, image, mask=mask)


def get_yellow_mask(hsv_frame: np.ndarray, image: np.ndarray) -> np.ndarray:
    """Sari renk araligindaki pikselleri birakir, gerisini siyaha boyar."""
    low_yellow = np.array([25, 80, 80])
    high_yellow = np.array([40, 255, 255])
    mask = cv2.inRange(hsv_frame, low_yellow, high_yellow)
    return cv2.bitwise_and(image, image, mask=mask)


def get_red_mask(hsv_frame: np.ndarray, image: np.ndarray) -> np.ndarray:
    """
    Kirmizi renk araligindaki pikselleri birakir, gerisini siyaha boyar.
    Kirmizi HSV'de hue eksininin iki ucunda da bulundugu icin iki ayri
    aralik birlestirilir (0-10 ve 170-180).
    """
    low_red1 = np.array([0, 70, 50])
    high_red1 = np.array([10, 255, 255])
    low_red2 = np.array([170, 70, 50])
    high_red2 = np.array([180, 255, 255])

    mask1 = cv2.inRange(hsv_frame, low_red1, high_red1)
    mask2 = cv2.inRange(hsv_frame, low_red2, high_red2)
    mask = mask1 | mask2
    return cv2.bitwise_and(image, image, mask=mask)


def get_white_mask(hsv_frame: np.ndarray, image: np.ndarray) -> np.ndarray:
    """Beyaz/soluk renk araligindaki pikselleri birakir, gerisini siyaha boyar."""
    low_white = np.array([0, 0, 168])
    high_white = np.array([172, 111, 255])
    mask = cv2.inRange(hsv_frame, low_white, high_white)
    return cv2.bitwise_and(image, image, mask=mask)


def build_all_masks(frame: np.ndarray, active_channels: dict) -> dict:
    """
    Bir frame icin, SADECE aktif olan renk kanallarinin maskelerini hesaplar.

    Args:
        frame: Orijinal BGR video karesi.
        active_channels: {"green": bool, "yellow": bool, "red": bool, "white": bool}

    Returns:
        Sadece aktif kanallari iceren {kanal_adi: maskelenmis_goruntu} sozlugu.
    """
    hsv_frame = hsv_conversion(frame)
    builders = {
        "green": get_green_mask,
        "yellow": get_yellow_mask,
        "red": get_red_mask,
        "white": get_white_mask,
    }
    masks = {}
    for name, builder in builders.items():
        if active_channels.get(name, True):
            masks[name] = builder(hsv_frame, frame)
    return masks


def build_combined_mask(masks: dict, frame_shape: tuple) -> np.ndarray:
    """
    Birden fazla renk maskesini TEK bir goruntude birlestirir (bitwise OR).
    Sadece kumeleme kaynagi olarak kullanilir, dogrudan OCR'a verilmez.

    Args:
        masks: build_all_masks ciktisi.
        frame_shape: Orijinal frame'in (h, w, 3) boyutu.

    Returns:
        Tum aktif renklerin birlesimini iceren tek bir BGR goruntu.
    """
    if not masks:
        return np.zeros(frame_shape, dtype=np.uint8)

    combined = None
    for masked_image in masks.values():
        combined = masked_image if combined is None else cv2.bitwise_or(combined, masked_image)
    return combined


def classify_channel(masks: dict, cx: int, cy: int) -> str:
    """
    Bir ROI kutusunun merkez noktasinin, orijinal renk maskelerinden
    hangisinde "dolu" oldugunu bularak hangi renk kanaligina ait
    oldugunu belirler.

    Args:
        masks: build_all_masks ciktisi.
        cx: Kutu merkezinin x koordinati.
        cy: Kutu merkezinin y koordinati.

    Returns:
        Eslesen kanal adi, hicbiri eslesmezse "unknown".
    """
    for name, masked_image in masks.items():
        h, w = masked_image.shape[:2]
        if 0 <= cy < h and 0 <= cx < w and masked_image[cy, cx].any():
            return name
    return "unknown"


# ---------------------------------------------------------------------------
# Kumeleme (find_roi_clusters) -- roi_detector projesindeki mantigin
# basitlestirilmis hali
# ---------------------------------------------------------------------------

def find_roi_clusters(combined_mask: np.ndarray, frame_shape: tuple) -> list:
    """
    Birlesik renk maskesi uzerinde BIRDEN FAZLA bagimsiz metin kumesi bulur.

    Once maske hafifce dilate edilir (SADECE kumeleme icin); OCR'a giden
    piksel verisi bu dilate edilmis hal DEGIL, orijinal keskin maskedir.

    Args:
        combined_mask: build_combined_mask ciktisi (tam frame boyutunda).
        frame_shape: Orijinal frame'in (h, w, 3) boyutu.

    Returns:
        Her biri (x1, y1, x2, y2) formatinda, TAM FRAME koordinatlarinda
        bounding box listesi.
    """
    gray = cv2.cvtColor(combined_mask, cv2.COLOR_BGR2GRAY)

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, CLUSTER_DILATE_KERNEL)
    dilated = cv2.dilate(gray, kernel, iterations=1)

    contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    frame_h, frame_w = frame_shape[:2]
    boxes = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        if w < CLUSTER_MIN_WIDTH or h < CLUSTER_MIN_HEIGHT:
            continue

        x1 = max(x - CLUSTER_PADDING, 0)
        y1 = max(y - CLUSTER_PADDING, 0)
        x2 = min(x + w + CLUSTER_PADDING, frame_w)
        y2 = min(y + h + CLUSTER_PADDING, frame_h)
        boxes.append((x1, y1, x2, y2))

    return boxes


def compute_cluster_features(gray_mask: np.ndarray, box: tuple) -> dict:
    """
    Bir kumenin (dilate EDILMEMIS, orijinal keskin piksellerden)
    aspect_ratio, fill_ratio ve stroke_width degerlerini hesaplar.

    Bu degerler dilate edilmis kutu uzerinden degil, kutunun icindeki
    GERCEK piksellerden hesaplanir -- boylece dilate islemi (kumeleme
    icin genisletme) sekil analizini bozmaz.

    Args:
        gray_mask: Birlesik renk maskesinin (dilate EDILMEMIS) gri
            tonlamali hali.
        box: (x1, y1, x2, y2) formatinda kume kutusu.

    Returns:
        {"aspect_ratio": float, "fill_ratio": float, "stroke_width": float}
    """
    x1, y1, x2, y2 = box
    crop = gray_mask[y1:y2, x1:x2]
    w, h = x2 - x1, y2 - y1
    area = float(w * h)

    white_pixels = float(np.count_nonzero(crop))
    fill_ratio = white_pixels / area if area > 0 else 0.0
    aspect_ratio = w / h if h > 0 else 0.0

    stroke_width = 0.0
    contours, _ = cv2.findContours(crop, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        main_contour = max(contours, key=cv2.contourArea)
        contour_area = cv2.contourArea(main_contour)
        perimeter = cv2.arcLength(main_contour, True)
        if perimeter > 0:
            # Yaklasik cizgi kalinligi: alan / (cevre/2). Ince/uzun
            # dalga cizgilerinde kucuk, dolgun rakam/harflerde buyuk cikar.
            stroke_width = (2.0 * contour_area) / perimeter

    return {"aspect_ratio": aspect_ratio, "fill_ratio": fill_ratio, "stroke_width": stroke_width}


def is_waveform_cluster(features: dict) -> bool:
    """
    Bir kumenin ECG/RESP/Pleth gibi bir dalga formu grafigi olup
    olmadigina karar verir.

    Kriter (ucu de saglanmali): uzun (yuksek aspect_ratio) + seyrek
    dolu (dusuk fill_ratio) + ince cizgi (dusuk stroke_width). Rakam/
    etiket kumeleri kisa ve dolgun oldugu icin bu ucune birden
    uymaz, dolayisiyla etkilenmez.

    Args:
        features: compute_cluster_features ciktisi.

    Returns:
        True ise kume dalga formu sayilir ve elenmelidir.
    """
    return (
        features["aspect_ratio"] >= WAVEFORM_MIN_ASPECT_RATIO
        and features["fill_ratio"] <= WAVEFORM_MAX_FILL_RATIO
        and features["stroke_width"] <= WAVEFORM_MAX_STROKE_WIDTH
    )


def filter_waveform_boxes(combined_mask: np.ndarray, boxes: list) -> list:
    """
    Verilen kume listesinden dalga formu (ECG/RESP/Pleth) sayilanlari eler.

    Args:
        combined_mask: build_combined_mask ciktisi (dilate EDILMEMIS, tam frame boyutunda).
        boxes: find_roi_clusters ciktisi.

    Returns:
        Dalga formu olmayan kumelerin listesi (siralama korunur).
    """
    gray = cv2.cvtColor(combined_mask, cv2.COLOR_BGR2GRAY)
    kept = []
    for box in boxes:
        features = compute_cluster_features(gray, box)
        if not is_waveform_cluster(features):
            kept.append(box)
    return kept


# ---------------------------------------------------------------------------
# PaddleOCR olusturma ve DET'SIZ (rec-only) calistirma
# ---------------------------------------------------------------------------

def _create_ocr_engine() -> PaddleOCR:
    """
    PaddleOCR nesnesini olusturur. use_angle_cls=False (aci
    siniflandirma kapali) ve rec_batch_num tercih edilir; farkli
    surumlerde desteklenmeyen parametreler icin kademeli fallback yapilir.

    Returns:
        Kullanima hazir PaddleOCR nesnesi.
    """
    try:
        return PaddleOCR(
            use_angle_cls=False, lang="en", show_log=False,
            rec_batch_num=REC_BATCH_NUM,
        )
    except TypeError:
        pass
    try:
        return PaddleOCR(use_angle_cls=False, lang="en", rec_batch_num=REC_BATCH_NUM)
    except TypeError:
        pass
    try:
        return PaddleOCR(use_angle_cls=False, lang="en")
    except TypeError:
        pass
    return PaddleOCR(lang="en")


def parse_rec_only_result(raw_result):
    """
    ocr(..., det=False) cagrisinin ciktisini (text, confidence) ikilisine
    ayristirir. PaddleOCR surumleri arasinda bu ciktinin sarmalanma
    seviyesi (kac kat liste icinde oldugu) degisebildigi icin, bu
    fonksiyon birkac olasi yapiyi esnek sekilde dener.

    Args:
        raw_result: ocr_engine.ocr(crop, det=False, cls=False) ciktisi.

    Returns:
        (text, confidence) tuple'i, veya sonuc ayristirilamazsa/bossa None.
    """
    if not raw_result:
        return None

    item = raw_result
    # Tek goruntu icin dis sarmalayiciyi (varsa) coz.
    while isinstance(item, list) and len(item) == 1:
        item = item[0]

    if isinstance(item, (list, tuple)) and len(item) == 2 and isinstance(item[0], str):
        text, confidence = item
        try:
            return text, float(confidence)
        except (TypeError, ValueError):
            return None

    return None


def run_rec_only(ocr_engine: PaddleOCR, crop: np.ndarray):
    """
    Det'i tamamen atlayarak, verilen crop uzerinde SADECE recognition
    modelini calistirir (det=False, cls=False).

    Args:
        ocr_engine: Onceden olusturulmus PaddleOCR nesnesi.
        crop: Icinde TEK bir deger/etiket oldugu varsayilan kucuk goruntu.

    Returns:
        (text, confidence) tuple'i, veya taninamazsa/bossa None.
    """
    try:
        raw_result = ocr_engine.ocr(crop, det=False, cls=False)
    except TypeError:
        raw_result = ocr_engine.ocr(crop, det=False)
    return parse_rec_only_result(raw_result)


def annotate_frame(output: np.ndarray, box_results: list) -> None:
    """
    Her ROI kutusunu ve o kutu icin rec-only OCR sonucunu frame uzerine cizer.

    Args:
        output: Uzerine cizim yapilacak goruntu (yerinde degistirilir).
        box_results: Her biri ((x1, y1, x2, y2), channel, text, confidence)
            formatinda liste.
    """
    for (x1, y1, x2, y2), channel, text, confidence in box_results:
        color = CHANNEL_DRAW_COLOR.get(channel, CHANNEL_DRAW_COLOR["unknown"])
        cv2.rectangle(output, (x1, y1), (x2, y2), color, 2)

        label = f"[{channel}] {text} ({confidence:.2f})"
        text_y = max(y1 - 6, 12)
        cv2.putText(
            output, label, (x1, text_y),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA,
        )


# ---------------------------------------------------------------------------
# Ana dongu
# ---------------------------------------------------------------------------

def main() -> None:
    """Video uzerinde DET'SIZ (HSV+kumeleme ROI + sadece rec) PaddleOCR testini calistirir."""
    print("PaddleOCR (rec-only) yukleniyor...")
    ocr_engine = _create_ocr_engine()

    cap = cv2.VideoCapture(VIDEO_PATH)
    if not cap.isOpened():
        raise RuntimeError(f"Video acilamadi: {VIDEO_PATH}")

    active_channels = {"green": True, "yellow": True, "red": True, "white": True}
    key_to_channel = {ord("1"): "green", ord("2"): "yellow", ord("3"): "red", ord("4"): "white"}

    paused = False
    frame_index = 0
    prev_time = time.time()

    cv2.namedWindow("PaddleOCR - DET'SIZ (HSV ROI + Rec-Only)", cv2.WINDOW_NORMAL)

    while True:
        if not paused:
            ok, frame = cap.read()
            if not ok:
                print("Video bitti veya okunamadi.")
                break
            frame_index += 1

        output = frame.copy()
        box_results = []

        if not paused and frame_index % PROCESS_EVERY_N_FRAMES == 0:
            masks = build_all_masks(frame, active_channels)
            combined = build_combined_mask(masks, frame.shape)
            roi_boxes = find_roi_clusters(combined, frame.shape)
            roi_boxes = filter_waveform_boxes(combined, roi_boxes)

            for (x1, y1, x2, y2) in roi_boxes:
                crop = combined[y1:y2, x1:x2]
                result = run_rec_only(ocr_engine, crop)
                if result is None:
                    continue
                text, confidence = result
                if confidence < MIN_CONFIDENCE:
                    continue
                cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
                channel = classify_channel(masks, cx, cy)
                box_results.append(((x1, y1, x2, y2), channel, text, confidence))

            annotate_frame(output, box_results)

        now = time.time()
        fps = 1.0 / max(now - prev_time, 1e-6)
        prev_time = now
        status = "DURAKLATILDI" if paused else f"FPS: {fps:.1f}"
        cv2.putText(output, status, (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2, cv2.LINE_AA)

        active_str = " ".join(f"{k}:{'ON' if v else 'off'}" for k, v in active_channels.items())
        cv2.putText(output, active_str, (10, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)

        cv2.imshow("PaddleOCR - DET'SIZ (HSV ROI + Rec-Only)", output)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord(" "):
            paused = not paused
        elif key in key_to_channel:
            channel = key_to_channel[key]
            active_channels[channel] = not active_channels[channel]

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()