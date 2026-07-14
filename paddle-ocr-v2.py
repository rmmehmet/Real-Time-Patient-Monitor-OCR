# -*- coding: utf-8 -*-
"""
paddleocr_realtime.py
======================
itti0322/Optical-Character-Recognition-using-Patient-Monitor-Screen
reposundaki HSV renk maskeleme mantigini kullanarak, PaddleOCR'in
detection + recognition ciktisini (ocr()) GERCEK ZAMANLI olarak
video uzerinde gostermek icin yazilmis test scripti.

Bu script bir "sonuc gozlemleme" araci: DataFrame/CSV kaydi YOK.
Amac, renk bazli on-filtrelemenin PaddleOCR'in det+rec basarisina
etkisini goz ile degerlendirebilmek (EasyOCR versiyonuyla karsilastirmak icin).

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

NOT: PaddleOCR surumleri arasinda init parametreleri (orn. use_angle_cls
vs use_textline_orientation) ve ocr() cikti formati zaman zaman degisebilir.
Bu script yaygin olarak kullanilan 2.x API'sine gore yazilmistir; kendi
kurulu surumunde bir parametre/format hatasi alirsan asagidaki
`_create_ocr_engine` ve `run_paddleocr` fonksiyonlarindaki notlara bak.

FPS OPTIMIZASYONU - ADIM 1 (cls kapatma):
    Aci siniflandirma (cls) modeli KAPATILDI (use_angle_cls=False,
    ocr(..., cls=False)). Monitor ekrani sabit durdugu icin bu modele
    ihtiyac yok; kapatilmasi her tespit edilen metin kutusu basina bir
    ekstra CNN forward pass'ini ortadan kaldirir.

FPS OPTIMIZASYONU - ADIM 2 (tek cagriya birlestirme - "A secenegi"):
    Onceki versiyon 4 renk kanali icin 4 AYRI ocr() cagrisi yapiyordu
    (4 ayri det forward pass'i demekti). Bu versiyonda 4 maske once
    cv2.bitwise_or ile TEK bir goruntude birlestirilir, ocr() SADECE
    BIR KEZ cagrilir. Hangi kutunun hangi renge ait oldugu, kutunun
    merkez pikselinin orijinal (birlestirilmemis) maskelerdeki
    karsiligina bakilarak sonradan belirlenir (classify_channel).
    Bu, det maliyetini ~4 kat azaltir.

FPS OPTIMIZASYONU - ADIM 3 (GPU batching - "B secenegi", kismi):
    PaddleOCR'in dusuk seviye nesnelerine (text_detector/text_recognizer)
    manuel batch tensor vermek yerine -- ki bu sürüme cok bagimli ve
    kirilgan bir yol, ve zaten numpy/imgaug uyumsuzlugunu yasadik --
    kutuphanenin KENDI resmi batching parametresi olan rec_batch_num
    kullanilir. Adim 2 sayesinde artik tek bir ocr() cagrisi icinde
    bulunan TUM metin kutulari (4 rengin toplami) tek seferde bu
    parametreyle GPU'ya batch halinde gonderilir; ayri ayri kucuk
    cagrilar yerine GPU'nun bos kalmasi onlenir.
"""

import time

import cv2
import numpy as np
from paddleocr import PaddleOCR


# ---------------------------------------------------------------------------
# Ayarlar
# ---------------------------------------------------------------------------

VIDEO_PATH = r"C:\Users\mehmet\Desktop\real-time-ocr\videos\MH Vitals.mp4"

# Performans icin: her kacinci frame'de OCR calistirilsin.
PROCESS_EVERY_N_FRAMES = 1

# GPU batching: tek ocr() cagrisi icinde bulunan tum metin kutularinin
# recognizer'a kac tanesinin birlikte (tek batch'te) gonderilecegini
# belirler. Bir frame'de genelde 4-10 arasi deger (HR, SpO2, RESP, NBP
# vb.) bulunur; bu sayiyi olasi maksimum kutu sayisindan biraz yuksek
# tutmak, hepsinin TEK batch'te islenmesini garantiler.
REC_BATCH_NUM = 16

# Gorsellestirme icin her renk kanalinin kutu rengi (BGR)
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

    Bir kanal kapatildiginda (active_channels[...] = False) o kanal icin
    maske dahi hesaplanmaz; bu sayede kapali kanallar hem cizimden hem de
    OCR'in gorecegi birlesik goruntuden tamamen dislanir (performans icin).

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

    Bu, PaddleOCR'in det asamasini 4 kez degil 1 kez calistirmasini
    saglayan ana optimizasyondur (ADIM 2).

    Args:
        masks: build_all_masks ciktisi (aktif kanallarin maskeleri).
        frame_shape: Orijinal frame'in (h, w, 3) seklinde boyutu; hicbir
            kanal aktif degilse bos bir goruntu dondurmek icin kullanilir.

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
    Bir tespit kutusunun merkez noktasinin, orijinal (birlesim ONCESI)
    renk maskelerinden hangisinde "dolu" (siyah olmayan) oldugunu bularak
    o kutunun hangi renk kanaligina ait oldugunu belirler.

    Args:
        masks: build_all_masks ciktisi (aktif kanallarin maskeleri).
        cx: Kutu merkezinin x koordinati.
        cy: Kutu merkezinin y koordinati.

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
# PaddleOCR olusturma ve calistirma
# ---------------------------------------------------------------------------

def _create_ocr_engine() -> PaddleOCR:
    """
    PaddleOCR nesnesini olusturur.

    ONEMLI parametreler:
        use_angle_cls=False -> aci siniflandirma modeli KAPALI (ADIM 1).
        rec_batch_num=REC_BATCH_NUM -> recognizer'a kutulari tek seferde
            batch halinde gondermesi icin (ADIM 3 / GPU batching).

    Farkli PaddleOCR surumlerinde constructor parametreleri degisebilir;
    bu fonksiyon once "zengin" parametre setiyle dener, TypeError alirsa
    daha az parametreye duser. use_angle_cls=False her denemede sabit
    tutulur; rec_batch_num sadece desteklendigi surumlerde uygulanir.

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


def run_paddleocr(ocr_engine: PaddleOCR, combined_image: np.ndarray) -> list:
    """
    Birlesik (4 rengin OR'lanmis hali) goruntu uzerinde PaddleOCR'in
    ocr() fonksiyonunu TEK SEFER calistirir. Bu cagri hem detection
    (bbox) hem de recognition (metin + skor) islemini birlikte yapar;
    recognition asamasinda bulunan tum kutular rec_batch_num sayesinde
    GPU'da batch halinde islenir.

    Args:
        ocr_engine: Onceden olusturulmus PaddleOCR nesnesi.
        combined_image: Aktif renk kanallarinin birlesimini iceren
            (kanal disindaki her seyin siyah oldugu) BGR goruntu.

    Returns:
        Her biri (bbox, text, confidence) formatinda liste. bbox, 4 kose
        noktasindan olusan bir listedir: [[x1,y1],[x2,y2],[x3,y3],[x4,y4]]
        Hicbir metin bulunamazsa bos liste doner.
    """
    try:
        raw_result = ocr_engine.ocr(combined_image, cls=False)
    except TypeError:
        # Bazi surumlerde 'cls' parametresi kaldirilmis olabilir.
        raw_result = ocr_engine.ocr(combined_image)

    if not raw_result or raw_result[0] is None:
        return []

    parsed = []
    for line in raw_result[0]:
        bbox, (text, confidence) = line
        parsed.append((bbox, text, confidence))
    return parsed


def annotate_frame(output: np.ndarray, results: list, masks: dict) -> None:
    """
    PaddleOCR sonuclarini (det kutusu + rec metni), her kutunun ait
    oldugu renk kanaliyla eslesen renkte frame uzerine cizer.

    Args:
        output: Uzerine cizim yapilacak goruntu (yerinde degistirilir).
        results: run_paddleocr ciktisi.
        masks: build_all_masks ciktisi (kutunun hangi kanala ait
            oldugunu belirlemek icin kullanilir).
    """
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
    """Video uzerinde gercek zamanli renk-maskeli PaddleOCR testini calistirir."""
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

    cv2.namedWindow("PaddleOCR - Renk Maskeli Det+Rec", cv2.WINDOW_NORMAL)

    while True:
        if not paused:
            ok, frame = cap.read()
            if not ok:
                print("Video bitti veya okunamadi.")
                break
            frame_index += 1

        output = frame.copy()

        if not paused and frame_index % PROCESS_EVERY_N_FRAMES == 0:
            masks = build_all_masks(frame, active_channels)
            combined = build_combined_mask(masks, frame.shape)
            results = run_paddleocr(ocr_engine, combined)
            annotate_frame(output, results, masks)

        now = time.time()
        fps = 1.0 / max(now - prev_time, 1e-6)
        prev_time = now
        status = "DURAKLATILDI" if paused else f"FPS: {fps:.1f}"
        cv2.putText(output, status, (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2, cv2.LINE_AA)

        active_str = " ".join(f"{k}:{'ON' if v else 'off'}" for k, v in active_channels.items())
        cv2.putText(output, active_str, (10, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)

        cv2.imshow("PaddleOCR - Renk Maskeli Det+Rec", output)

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