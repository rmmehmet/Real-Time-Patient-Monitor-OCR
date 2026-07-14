# -*- coding: utf-8 -*-
"""
paddleocr_realtime.py
======================
itti0322/Optical-Character-Recognition-using-Patient-Monitor-Screen
reposundaki HSV renk maskeleme mantigini kullanarak, PaddleOCR'in
detection + recognition ciktisini (ocr()) GERCEK ZAMANLI olarak
video uzerinde gostermek icin yazilmis test scripti.

Bu script bir "sonuc gozlemleme" araci: DataFrame/CSV kaydi YOK.

Kurulum (Windows, kendi makinende):
    pip install paddlepaddle paddleocr opencv-python numpy
    (GPU icin paddlepaddle yerine paddlepaddle-gpu kurulabilir)

Calistirma:
    python paddleocr_realtime.py

Tuslar:
    q  -> cikis
    1  -> Yesil (Green)  maskesini ac/kapa
    2  -> Sari  (Yellow) maskesini ac/kapa
    3  -> Kirmizi (Red)  maskesini ac/kapa
    4  -> Beyaz (White)  maskesini ac/kapa
    space -> duraklat/devam et

NOT: PaddleOCR surumleri arasinda init parametreleri ve ocr() cikti
formati zaman zaman degisebilir. Bir hata alirsan `_create_ocr_engine`
ve `run_paddleocr` fonksiyonlarindaki notlara bak.

FPS OPTIMIZASYON GECMISI:
    ADIM 1: Aci siniflandirma (cls) kapatildi (use_angle_cls=False).
    ADIM 2: 4 renk kanali icin 4 ayri ocr() cagrisi yerine, TEK cagriya
            gecildi (asagida ADIM 5 ile bu yaklasim degisti/genisledi).
    ADIM 3: rec_batch_num ile resmi GPU batching parametresi kullanildi.
    ADIM 4: TEK GLOBAL bounding box ile crop denendi -- ANCAK hasta
            monitorlerinde degerler ekranin her yerine YAYILDIGI icin,
            hepsini kapsayan tek kutu neredeyse tum ekrani kapladi ve
            beklenen kazanci saglamadi. Bu yuzden ADIM 5'e gecildi.
    ADIM 5 (BU SURUM - COKLU CROP):
        1) Birlesik renk maskesi hafifce dilate edilir (sadece kumeleme
           amaciyla -- OCR'a giden goruntu bu dilate edilmis hali
           DEGIL, orijinal keskin piksellerdir). Bu, ayni degere ait
           yakin parcalari ("1" + "00" gibi) TEK bir kume haline getirir.
        2) Dilate edilmis maskede findContours ile BIRDEN FAZLA ayri
           kume (blob) bulunur -- her biri HR, SpO2, RESP gibi bagimsiz
           bir deger/etiket grubuna karsilik gelir.
        3) Cok kucuk (gurultu) kumeler elenir, kalanlarin etrafina
           padding eklenir.
        4) Bu kumelerin HER BIRI icin orijinal (dilate edilmemis)
           birlesik maskeden kucuk bir crop alinir.
        5) Bu kucuk crop'lar TEK bir "composite" (birlestirilmis)
           tuvalde alt alta dizilir ve ocr() SADECE BU composite
           uzerinde TEK KEZ cagrilir. Boylece hem "tek cagri" avantaji
           (ADIM 2/3) korunur, hem de gercekten SADECE metin
           barindiran kucuk bolgeler islenir -- aralardaki bos alanlar
           tamamen elenmis olur.
        6) Composite uzerinde bulunan kutu koordinatlari, once composite
           icindeki yerlesimden, sonra o crop'un orijinal frame'deki
           konumundan gecirilerek TAM FRAME koordinatlarina geri tasinir.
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
# Genislik degeri yatayda ayri duran parcalari ("1" ve "00" gibi)
# birlestirmek icin yukseklikten daha buyuk tutulur.
CLUSTER_DILATE_KERNEL = (25, 9)

# Bir kumenin gecerli sayilmasi icin minimum genislik/yukseklik (piksel).
CLUSTER_MIN_WIDTH = 15
CLUSTER_MIN_HEIGHT = 10

# Her kumenin bounding box'ina eklenecek kenar payi (piksel).
CLUSTER_PADDING = 8

# Composite tuvalde crop'lar arasina birakilacak dikey bosluk (piksel).
COMPOSITE_GAP = 6

# Gorsellestirme icin her renk kanalinin kutu rengi (BGR)
CHANNEL_DRAW_COLOR = {
    "green": (0, 255, 0),
    "yellow": (0, 255, 255),
    "red": (0, 0, 255),
    "white": (255, 255, 255),
    "unknown": (180, 180, 180),
}
ROI_BOX_COLOR = (255, 0, 255)  # her kume kutusunu gostermek icin (magenta)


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
    Bu goruntu dogrudan OCR'a verilmez; sadece kumeleme/crop kaynagi olarak
    kullanilir (bkz. find_roi_clusters).

    Args:
        masks: build_all_masks ciktisi (aktif kanallarin maskeleri).
        frame_shape: Orijinal frame'in (h, w, 3) seklinde boyutu.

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
    Bir tespit kutusunun (TAM FRAME koordinatlarindaki) merkez noktasinin,
    orijinal renk maskelerinden hangisinde "dolu" oldugunu bularak o
    kutunun hangi renk kanaligina ait oldugunu belirler.

    Args:
        masks: build_all_masks ciktisi (aktif kanallarin maskeleri, tam frame boyutunda).
        cx: Kutu merkezinin tam-frame x koordinati.
        cy: Kutu merkezinin tam-frame y koordinati.

    Returns:
        Eslesen kanal adi ("green"/"yellow"/"red"/"white"), hicbiri
        eslesmezse "unknown".
    """
    for name, masked_image in masks.items():
        h, w = masked_image.shape[:2]
        if 0 <= cy < h and 0 <= cx < w and masked_image[cy, cx].any():
            return name
    return "unknown"


# ---------------------------------------------------------------------------
# Coklu ROI kumeleme + composite (tek tuvalde birlestirme)
# ---------------------------------------------------------------------------

def find_roi_clusters(combined_mask: np.ndarray, frame_shape: tuple) -> list:
    """
    Birlesik renk maskesi uzerinde BIRDEN FAZLA bagimsiz metin kumesi
    (blob) bulur.

    Once maske hafifce dilate edilir -- bu SADECE hangi piksellerin
    "ayni kumeye ait" sayilacagina karar vermek icindir; OCR'a
    gonderilecek asil piksel verisi bu dilate edilmis hal DEGIL,
    orijinal keskin maskedir (crop asamasinda orijinalden kesilir).

    Args:
        combined_mask: build_combined_mask ciktisi (tam frame boyutunda).
        frame_shape: Orijinal frame'in (h, w, 3) boyutu (sinir kontrolu icin).

    Returns:
        Her biri (x1, y1, x2, y2) formatinda, TAM FRAME koordinatlarinda
        bounding box listesi. Hicbir kume bulunamazsa bos liste doner.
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


def pack_crops_into_composite(combined_mask: np.ndarray, boxes: list):
    """
    Birden fazla kucuk crop'u TEK bir "composite" tuvalde alt alta dizer.

    Bu, OCR'in yine de TEK bir cagriyla calismasini saglarken
    (ADIM 2/3 kazanimlarini korur), sadece gercekten metin barindiran
    kucuk bolgelerin islenmesini garanti eder (ADIM 4'un global crop
    sorununu cozer).

    Args:
        combined_mask: build_combined_mask ciktisi (tam frame boyutunda,
            crop'larin gercek piksel verisinin alindigi kaynak).
        boxes: find_roi_clusters ciktisi, TAM FRAME koordinatlarinda
            (x1, y1, x2, y2) kutu listesi.

    Returns:
        (composite_image, placements) tuple'i.
        composite_image: Tum crop'lari iceren birlesik goruntu, veya
            boxes bossa None.
        placements: Her biri (original_box, place_x, place_y, crop_h)
            formatinda liste -- OCR sonrasi koordinat donusumu icin.
    """
    if not boxes:
        return None, []

    crops = [combined_mask[y1:y2, x1:x2] for (x1, y1, x2, y2) in boxes]
    composite_width = max(crop.shape[1] for crop in crops)
    total_height = sum(crop.shape[0] for crop in crops) + COMPOSITE_GAP * (len(crops) - 1)

    composite = np.zeros((total_height, composite_width, 3), dtype=np.uint8)

    placements = []
    y_cursor = 0
    for box, crop in zip(boxes, crops):
        crop_h, crop_w = crop.shape[:2]
        composite[y_cursor:y_cursor + crop_h, 0:crop_w] = crop
        placements.append((box, 0, y_cursor, crop_h))
        y_cursor += crop_h + COMPOSITE_GAP

    return composite, placements


def map_composite_results_to_frame(results: list, placements: list) -> list:
    """
    Composite tuval uzerinde bulunan OCR sonuclarinin bbox koordinatlarini,
    once composite icindeki yerlesimden, sonra o crop'un TAM FRAME'deki
    orijinal konumundan gecirerek TAM FRAME koordinat sistemine tasir.

    Args:
        results: run_paddleocr ciktisi (composite uzerinde calistirilmis,
            bbox'lar composite-tuval koordinatlarinda).
        placements: pack_crops_into_composite ciktisi.

    Returns:
        bbox'lari TAM FRAME koordinatlarina tasinmis (bbox, text, confidence)
        listesi. Hangi crop'a ait oldugu belirlenemeyen (beklenmedik durum)
        sonuclar sessizce atlanir.
    """
    mapped = []
    for bbox, text, confidence in results:
        points = np.array(bbox, dtype=np.float32)
        center_y = float(np.mean(points[:, 1]))

        target = None
        for box, place_x, place_y, crop_h in placements:
            if place_y - 1 <= center_y <= place_y + crop_h + 1:
                target = (box, place_x, place_y)
                break
        if target is None:
            continue

        (x1, y1, _x2, _y2), place_x, place_y = target
        shifted_bbox = [[float(px) - place_x + x1, float(py) - place_y + y1] for px, py in bbox]
        mapped.append((shifted_bbox, text, confidence))

    return mapped


# ---------------------------------------------------------------------------
# PaddleOCR olusturma ve calistirma
# ---------------------------------------------------------------------------

def _create_ocr_engine() -> PaddleOCR:
    """
    PaddleOCR nesnesini olusturur.

    ONEMLI parametreler:
        use_angle_cls=False -> aci siniflandirma modeli KAPALI.
        rec_batch_num=REC_BATCH_NUM -> recognizer'a kutulari tek seferde
            batch halinde gondermesi icin (GPU batching).

    Farkli PaddleOCR surumlerinde constructor parametreleri degisebilir;
    bu fonksiyon once "zengin" parametre setiyle dener, TypeError alirsa
    daha az parametreye duser.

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


def run_paddleocr(ocr_engine: PaddleOCR, image: np.ndarray) -> list:
    """
    Verilen goruntu (composite tuval) uzerinde PaddleOCR'in ocr()
    fonksiyonunu TEK SEFER calistirir.

    Args:
        ocr_engine: Onceden olusturulmus PaddleOCR nesnesi.
        image: OCR'in calisacagi goruntu (composite tuval uzayinda koordinatlarla).

    Returns:
        Her biri (bbox, text, confidence) formatinda liste; bbox
        koordinatlari VERILEN GORUNTUNUN (composite'in) kendi
        uzayindadir, cagiran taraf map_composite_results_to_frame ile
        tam frame'e tasimalidir. Hicbir metin bulunamazsa bos liste doner.
    """
    try:
        raw_result = ocr_engine.ocr(image, cls=False)
    except TypeError:
        raw_result = ocr_engine.ocr(image)

    if not raw_result or raw_result[0] is None:
        return []

    parsed = []
    for line in raw_result[0]:
        bbox, (text, confidence) = line
        parsed.append((bbox, text, confidence))
    return parsed


def annotate_frame(output: np.ndarray, results: list, masks: dict, roi_boxes: list) -> None:
    """
    PaddleOCR sonuclarini (det kutusu + rec metni, TAM FRAME
    koordinatlarinda) ve islenen HER BIR ROI kumesinin kendisini frame
    uzerine cizer.

    Args:
        output: Uzerine cizim yapilacak goruntu (yerinde degistirilir).
        results: map_composite_results_to_frame ile tam-frame
            koordinatlarina tasinmis liste.
        masks: build_all_masks ciktisi (kutunun hangi kanala ait
            oldugunu belirlemek icin kullanilir).
        roi_boxes: find_roi_clusters ciktisi; OCR'a gonderilen HER
            kume bolgesini gorsel olarak isaretlemek icin kullanilir.
    """
    for (x1, y1, x2, y2) in roi_boxes:
        cv2.rectangle(output, (x1, y1), (x2, y2), ROI_BOX_COLOR, 1)

    for bbox, text, confidence in results:
        points = np.array(bbox, dtype=np.int32)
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


# ---------------------------------------------------------------------------
# Ana dongu
# ---------------------------------------------------------------------------

def main() -> None:
    """Video uzerinde gercek zamanli renk-maskeli + coklu-ROI composite PaddleOCR testini calistirir."""
    print("PaddleOCR yukleniyor (ilk calistirmada model indirilebilir)...")
    ocr_engine = _create_ocr_engine()

    cap = cv2.VideoCapture(VIDEO_PATH)
    if not cap.isOpened():
        raise RuntimeError(f"Video acilamadi: {VIDEO_PATH}")

    active_channels = {"green": True, "yellow": True, "red": True, "white": True}
    key_to_channel = {ord("1"): "green", ord("2"): "yellow", ord("3"): "red", ord("4"): "white"}

    paused = False
    frame_index = 0
    prev_time = time.time()

    cv2.namedWindow("PaddleOCR - Coklu ROI Composite Det+Rec", cv2.WINDOW_NORMAL)

    while True:
        if not paused:
            ok, frame = cap.read()
            if not ok:
                print("Video bitti veya okunamadi.")
                break
            frame_index += 1

        output = frame.copy()
        roi_boxes = []
        results = []

        if not paused and frame_index % PROCESS_EVERY_N_FRAMES == 0:
            masks = build_all_masks(frame, active_channels)
            combined = build_combined_mask(masks, frame.shape)
            roi_boxes = find_roi_clusters(combined, frame.shape)
            composite, placements = pack_crops_into_composite(combined, roi_boxes)

            if composite is not None:
                raw_results = run_paddleocr(ocr_engine, composite)
                results = map_composite_results_to_frame(raw_results, placements)

            annotate_frame(output, results, masks, roi_boxes)

        now = time.time()
        fps = 1.0 / max(now - prev_time, 1e-6)
        prev_time = now
        status = "DURAKLATILDI" if paused else f"FPS: {fps:.1f}"
        cv2.putText(output, status, (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2, cv2.LINE_AA)

        active_str = " ".join(f"{k}:{'ON' if v else 'off'}" for k, v in active_channels.items())
        cv2.putText(output, active_str, (10, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)

        cv2.imshow("PaddleOCR - Coklu ROI Composite Det+Rec", output)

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