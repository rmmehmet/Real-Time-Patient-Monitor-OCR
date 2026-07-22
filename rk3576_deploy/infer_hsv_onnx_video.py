# -*- coding: utf-8 -*-
"""
infer_hsv_onnx_video.py
=========================
Ana projedeki (real-time-ocr) HSV renk maskeleme + ROI Merge (label/value
eslestirme) + detaylı profiling mantigini, bu klasorde donusturulmus PaddleOCR
modelleriyle (varsayilan: det.onnx + rec.onnx; RKNN simulator icin
--engine rknn-sim; RK3576 KARTI icin --engine board) birlestiren giris
scripti. HSV mantigi hsv_mask.py'de, label/value eslestirme roi_merge.py'de,
profiling profiler.py'de, motor siniflari engines.py'de - bu dosya sadece
CLI + video donguyu yonetir.

Akis (ana projenin pipeline.py + color_masks.py + roi_merge.py + profiler.py
mantigiyla BIREBIR ayni):
    1) Frame'den 4 renk kanali (green/yellow/white/red) icin HSV maskesi
       cikar, hepsini TEK bir goruntude birlestir (bitwise_or) - boylece
       detection SADECE BIR KEZ calisir (ana projenin ana optimizasyonu,
       bkz. hsv_mask.py / ../color_masks.py::build_combined_mask).
    2) Bu birlesik (renkli metin disi her sey siyah) goruntuyu det modeline ver.
    3) ROI Merge: detector'in bulduğu kutulari renk+alan+en-yakin-komsu
       mantigiyla label+value ciftlerine indirger (bkz. roi_merge.py) -
       recognition'a SADECE eslesen ciftler (+ detector'in zaten TEK kutuda
       birlestirdigi, eslesecek ikinci kutusu olmayan "passthrough" kutular)
       gonderilir, geri kalan (alarm limitleri, gurultu, vs.) hic
       tanınmadan elenir.
    4) Her secilen kutuyu AYNI birlesik goruntuden kirp (orijinal frame'den
       DEGIL - ana proje de boyle yapiyor).
    5) Secilen kirpmalari REC_BATCH_SIZE (varsayilan 8, model_conversion/'daki
       --rec-batch ile AYNI olmali) buyuklugunde sabit parcalar halinde
       recognition modeline ver (bkz. recognize_batched()) - rec.rknn/rec.onnx
       artik SABIT batch=8 ile export edildigi icin (dinamik batch degil),
       eksik kalan son parca kullanilmayan (dummy) kirpmalarla 8'e
       tamamlanir; sadece gercek ROI'lerin ciktisi kullanilir.
    6) Her ROI'nin cikan satirini AYRI AYRI CTC decode et.
    7) Guven skoru --min-confidence altindaysa kutuyu (ve varsa ciftini)
       ele - dalga formu gibi sahte tespitler zaten dusuk guvenle
       isaretleniyor.
    8) Eslesen ciftlerden {label: value} sozlugunu olustur, her karede yazdir.
    9) Kutu+metni orijinal frame uzerine ciz, goster/kaydet.

Pre/post-processing fonksiyonlarinin SAYISAL mantigi (DET_INPUT_SHAPE,
REC_INPUT_SHAPE, DB_* esikleri, mean/std, letterbox oranlari) bu klasordeki
pp_ocr_pre_post.py'den export/build sirasinda kullanilanla BIREBIR ayni.

ONEMLI - REC_BATCH_SIZE: rec.rknn/rec.onnx artik ../model_conversion/paddle_to_onnx.py
+ onnx_to_rknn.py'nin --rec-batch parametresiyle SABIT bir batch boyutunda export
ediliyor (varsayilan 8) - PaddleOCR'in aksine bu modeller DINAMIK batch desteklemiyor
(RKNN sabit sekil gerektiriyor). Bu yuzden burada da REC_BATCH_SIZE sabiti model
export'uyla BIREBIR ayni olmali; farkli olursa run_rec() shape hatasi verir.

KULLANIM (ONNX ile, Windows'ta da calisir - onnxruntime taşınabilir):
    python infer_hsv_onnx_video.py \
        --video "../model_conversion/media/MH Vitals.mp4" \
        --det-model ./onnx_out/det.onnx --rec-model ./onnx_out/rec.onnx \
        --char-dict ./latin_dict.txt

KULLANIM (RKNN simulator ile - SADECE WSL/Linux, rknn-toolkit2 kurulu ortamda):
    python infer_hsv_onnx_video.py --engine rknn-sim \
        --video "../model_conversion/media/MH Vitals.mp4" \
        --det-model ./onnx_out/det.onnx --rec-model ./onnx_out/rec.onnx \
        --char-dict ./latin_dict.txt
    (NOT: rknn-sim modu --det-model/--rec-model olarak YINE .onnx yollarini
    ister, cunku onceden export edilmis .rknn dosyasini load_rknn ile yeniden
    yuklemek simulator'da CALISMAZ - rknn-toolkit2 bu asamada 'load_xxx + build'
    ile ayni oturumda yeniden derlenmesini zorunlu kilar - bkz. engines.py.)

KULLANIM (GERCEK RK3576 KARTI uzerinde - rknn-toolkit-lite2/rknnlite kurulu ortamda):
    python3 infer_hsv_onnx_video.py --engine board \
        --video 0 --det-model ./det.rknn --rec-model ./rec.rknn \
        --char-dict ./latin_dict.txt --no-display
    (Bu mod dogrudan onceden export edilmis .rknn dosyalarini rknnlite.api.RKNNLite
    ile yukler. Ekran yoksa --no-display kullan, GUI kutuphaneleri kurulu degilse
    opencv-python-headless tercih edilebilir.)

Tuslar (--no-display verilmediginde): q=cikis, space=duraklat/devam,
    1-4=renk kanali ac/kapa (green/yellow/white/red)

--profile verilirse, ana projedeki main.py ile ayni detayda per-frame rapor
(her asama + Recognition'in her ROI icin ayri suresi) ve cikista performans
ozeti yazdirilir. --profile verilmese bile her karede "Vitals: {...}" satiri
yazdirilir (bu, profiling'e bagli degil - ana projedeki main.py'nin davranisiyla
ayni).

PIPELINE PARALLELISM (2026-07-22): main() artik TEK thread'de sirali
calismiyor - Detection (detect_and_crop: HSV+Detection+ROI Merge+Crop) bir
arka plan thread'inde (uretici), Recognition (recognize_and_merge:
Recognition+OCR Result Merge+Visualization) ana thread'de (tuketici, klavye/
ekran/dosya yazma da burada) calisiyor, aralarinda maxsize=1 bir
queue.Queue var. Boylece Kare N+1'in Detection'i, Kare N'in Recognition'iyla
ES ZAMANLI ilerleyebiliyor - HSV/Detection/ROI Merge/Crop/Recognition/OCR
Result Merge algoritmalarinin TEK SATIRI degismedi (bkz. detect_and_crop()/
recognize_and_merge()'in docstring'i), sadece CALISMA ZAMANI (hangi kodun
hangi thread'de, ne zaman calistigi) degisti. Sonuc sirasi ve kare-sonuc
eslesmesi queue.Queue'nun FIFO garantisiyle korunuyor (tek uretici, tek
tuketici). benchmark_board.py bu degisiklikten ETKILENMEDI - process_frame()
hala eskisi gibi TEK THREAD'de, sirayla cagiriyor (bkz. process_frame()'in
docstring'i).

ONEMLI - board'da dogrulanmasi gereken varsayim: engines.py::BoardEngine'de
self.det/self.rec zaten iki AYRI RKNNLite nesnesi (bkz. engines.py) - bu
tasarim, birini HER ZAMAN uretici thread'inden, digerini HER ZAMAN tuketici
thread'inden cagirarak, AYNI nesneye iki thread'den erisimi tamamen
ONLUYOR (kilit gerektirmiyor). Ama rknnlite'in C-uzantisinin, FARKLI iki
model nesnesi icin bile olsa, gercekten es zamanli inference() cagrilarina
guvenli olup olmadigi ne dokumantasyondan ne bu kod tabanindan
dogrulanabildi - bu SADECE kartta (cokme/donma/bozuk sonuc OLMADAN
calismasiyla) dogrulanabilir. Sorun cikarsa: run_det()/run_rec() cagrilarini
tek bir threading.Lock() ile sarmalamak (paralellik faydasini feda edip
pipeline yapisini korur) en basit geri-donus.
"""
import argparse
import queue
import threading
import time
from typing import NamedTuple

import cv2
import numpy as np

from engines import build_engine
from hsv_mask import build_combined_mask
from profiler import FrameProfiler
from roi_merge import build_label_value_output, clean_nbp_text, extract_nbp_reading, prepare_ocr_rois
from pp_ocr_pre_post import (
    det_preprocess, det_postprocess,
    rec_preprocess, ctc_greedy_decode,
    get_rotate_crop_image, REC_INPUT_SHAPE,
)

ACTIVE_CHANNELS_DEFAULT = {"green": True, "yellow": True, "white": True, "red": True}
KEY_TO_CHANNEL = {ord("1"): "green", ord("2"): "yellow", ord("3"): "white", ord("4"): "red"}

# Gercek monitor goruntusunde olculdu: dalga formu (EKG/Pleth/CO2 egrisi)
# kaynakli sahte kutular recognizer'dan hep dusuk guven aliyor (0.11-0.50),
# gercek metinlerin en dusugu bile bu esigin uzerinde kaliyor (bkz. sohbet
# gecmisindeki gercek olcum: '29' 0.627, '1mV' 0.673 - en yakin gercekler).
# ROI Merge zaten waveform-seklindeki (dusuk doluluk oranli) kutulari eliyor
# (bkz. roi_merge.DEFAULT_MIN_FILL_RATIO), bu esik ikinci bir guvenlik agi.
MIN_CONFIDENCE_DEFAULT = 0.6

# Sadece raporu gruplarken bosluk birakmak icin (kozmetik - olcumu etkilemez),
# ana projedeki main.py'nin ayni listesiyle tutarli.
BLANK_LINE_AFTER = (
    "Frame Capture", "HSV Color Mask + Combine", "Detection Postprocess",
    "Crop Text Regions", "Recognition Decode", "OCR Result Merge",
)

# ../model_conversion/paddle_to_onnx.py + onnx_to_rknn.py'nin --rec-batch
# varsayilanIYLA (8) BIREBIR ayni olmali - rec.rknn/rec.onnx artik bu sabit
# batch boyutuyla export ediliyor (dinamik batch YOK, bkz. yukaridaki modul
# docstring'i). 2026-07-22'de performans fazinda batch=1'den 8'e geri alindi -
# recognize_batched() zaten bu mantigi destekliyordu, sadece bu sabit
# degisti (bkz. docs/superpowers/plans/2026-07-22-rk3576-fps-optimization.md).
# Farkli bir rec modeliyle calisiyorsan bu sabiti degistir.
REC_BATCH_SIZE = 8


def recognize_batched(engine, char_dict, crops, profiler):
    """rec.rknn/rec.onnx SABIT REC_BATCH_SIZE (varsayilan 8) giris bekledigi
    icin (dinamik batch desteklenmiyor), secilen kirpmalar REC_BATCH_SIZE'lik
    sabit parcalara bolunur; son parca eksikse (crops sayisi REC_BATCH_SIZE'a
    tam bolunmuyorsa) modelin sabit sekline uymasi icin sifir-dolgu (dummy)
    kirpmalarla tamamlanir - bu dummy satirlarin ciktisi ATILIR, sadece ilk
    len(chunk) gercek ROI'nin sonucu kullanilir.

    crops ile AYNI sirada, her kirpma icin bir (text, confidence) tuple'i
    dondurur - cagiran kod (process_frame) tek tek islerken aldigi sonucun
    BIREBIR aynisini alir.

    Recognition Preprocess: hala her GERCEK ROI icin AYRI AYRI olculur (dummy
    dolgu kirpmalar olculmez - gercek is degiller).
    Recognition Inference: PER-BATCH olculur - REC_BATCH_SIZE'a sigan her
    parca (dolgu dahil, cunku fiziksel olarak TEK bir inference cagrisi) icin
    TEK bir olcum.
    Recognition Decode: hala her GERCEK ROI icin AYRI AYRI olculur (dummy
    satirlar hic decode edilmez).

    2026-07-22 perf pass: eskiden her kirpma kendi (1,H,W,3) array'ine
    onislenip bir listeye ekleniyor, sonra np.concatenate TUM 8 array'i
    TEKRAR (ikinci kez) kopyalayarak tek batch tensorune birlestiriyordu.
    Artik rec_preprocess() sonucunu DOGRUDAN paylasilan batch_input'un kendi
    dilimine yaziyor (out= parametresi) - concatenate'in o ikinci tam-kopyasi
    tamamen eleniyor. batch_input REC_BATCH_SIZE'lik sabit boyutuyla (recognize_
    batched() cagrisi basina) BIR KEZ allocate ediliyor; eksik kalan son
    parcada (chunk REC_BATCH_SIZE'dan kucukse) tum buffer sifirlaniyor ki
    onceki dolu parcadan kalan satirlar dummy-dolgu olarak sizmasin -
    rec_preprocess'in kendi ic tail-temizlemesi (bkz. o fonksiyonun docstring'i)
    ayrica her YAZILAN slot'un kendi icindeki eski genis-kirpma artiklarini da
    temizliyor.
    """
    results = [None] * len(crops)
    imgH, imgW = REC_INPUT_SHAPE
    batch_input = np.zeros((REC_BATCH_SIZE, imgH, imgW, 3), dtype=np.float32)
    for start in range(0, len(crops), REC_BATCH_SIZE):
        chunk = crops[start:start + REC_BATCH_SIZE]

        if len(chunk) < REC_BATCH_SIZE:
            batch_input[:] = 0  # eksik parca: onceki turdan kalan dolu satirlari dummy'ye don

        for i, crop in enumerate(chunk):
            with profiler.measure_roi("Recognition Preprocess"):
                rec_preprocess(crop, out=batch_input[i:i + 1])

        with profiler.measure_roi("Recognition Inference"):
            batch_output = engine.run_rec(batch_input)  # (REC_BATCH_SIZE, T, C)

        for i in range(len(chunk)):
            with profiler.measure_roi("Recognition Decode"):
                results[start + i] = ctc_greedy_decode(batch_output[i], char_dict)
    return results


class PendingRecognition(NamedTuple):
    """detect_and_crop()'un uretip recognize_and_merge()'e verdigi paket -
    bkz. o iki fonksiyonun docstring'i. main()'deki thread'li pipeline'da
    bu, uretici (Detection) thread'inden tuketici (Recognition) thread'ine
    queue.Queue uzerinden gecirilen is birimi."""
    output: np.ndarray            # frame.copy() - cizim icin, boxes bulunamasa bile dolu
    boxes: list                   # detection kutulari (tam kare koordinatinda quad'lar)
    pairs: list                   # (label_idx, value_idx) ciftleri (bkz. roi_merge.py)
    needed_indices: list           # visualization dongusunun gezdigi box index'leri
    valid_box_indices: list        # gercekten kirpilmis (crop.size>0) box index'leri
    valid_crops: list              # valid_box_indices ile AYNI sirada kirpma goruntuleri


def detect_and_crop(frame, engine, active_channels, profiler):
    """process_frame()'in DETECTION tarafi: HSV -> Detection -> ROI Merge ->
    Crop. Eskiden process_frame() ile TEK fonksiyondu (bkz. asagidaki
    process_frame() sarmalayicisi) - 2026-07-22'de pipeline parallelism icin
    ikiye bolundu: main()'deki thread'li tasarimda bu fonksiyon bir arka plan
    thread'inde (uretici) calisirken, recognize_and_merge() (Recognition ->
    OCR Result Merge -> Visualization) ana thread'de (tuketici) ONCEKI
    karenin isini bitiriyor olabilir - boylece Kare N+1'in Detection'i, Kare
    N'in Recognition'iyla ES ZAMANLI ilerler. Algoritma/hesaplama SATIRLARI
    (HSV/Detection/ROI Merge/Crop) tek kelimesi bile degismedi, sadece
    fonksiyon siniri buraya cekildi.

    Returns:
        PendingRecognition - boxes/pairs bulunamasa bile DOLU bir paket doner
        (bos listelerle) ki recognize_and_merge() ayrica None kontrolu
        yapmadan her zaman ayni sekilde cagirilabilsin.
    """
    measure = profiler.measure

    # hsv_mask.build_combined_mask tek fonksiyonda hem maske uretimini hem
    # birlestirmeyi yapiyor (ana projede bunlar ayri fonksiyon oldugu icin
    # orada "HSV Color Mask" ve "Mask Combine" ayri olculuyor) - burada TEK
    # cagri oldugu icin ikisini ayni stage altinda tek kez olcuyoruz; ikisini
    # ayri isimlerle sarmak ayni sureyi Frame Total'a iki kez eklerdi.
    with measure("HSV Color Mask + Combine"):
        combined = build_combined_mask(frame, active_channels)

    with measure("Detection Preprocess"):
        det_input, meta = det_preprocess(combined)
    with measure("Detection Inference"):
        det_out = engine.run_det(det_input)
    with measure("Detection Postprocess"):
        boxes = det_postprocess(det_out, meta)

    output = frame.copy()
    if not boxes:
        return PendingRecognition(output, [], [], [], [], [])

    with measure("ROI Merge"):
        pairs, passthrough, _channel_by_index = prepare_ocr_rois(boxes, combined)

    if not pairs and not passthrough:
        return PendingRecognition(output, boxes, [], [], [], [])

    # Sadece eslesen ciftlerin + passthrough kutularinin indeksleri - geri
    # kalan her sey (eslesmeyen alarm limitleri, dusuk-doluluklu dalga formu
    # kutulari, vb.) recognition'a hic gitmeden burada elenir.
    needed_indices = sorted({idx for pair in pairs for idx in pair} | set(passthrough))

    # Onceki davranisla ayni: bos kirpmalar (crop.size == 0) recognition'a hic
    # girmez - bu yuzden sabit batch'e sadece GECERLI kirpmalari (ve onlarin
    # box_idx'lerini, ayni sirada) ekliyoruz.
    valid_box_indices = []
    valid_crops = []
    for box_idx in needed_indices:
        with measure("Crop Text Regions"):
            crop = get_rotate_crop_image(combined, boxes[box_idx])
        if crop.size == 0:
            continue
        valid_box_indices.append(box_idx)
        valid_crops.append(crop)

    return PendingRecognition(output, boxes, pairs, needed_indices, valid_box_indices, valid_crops)


def recognize_and_merge(pending, engine, char_dict, min_confidence, profiler):
    """process_frame()'in RECOGNITION tarafi: Recognition (batched) -> OCR
    Result Merge -> Visualization. bkz. detect_and_crop()'un docstring'i -
    ikisi birlikte eskiden TEK process_frame() fonksiyonuydu, hesaplama
    SATIRLARI degismedi.

    Returns:
        (output, vitals, recognized_texts) - bkz. eski process_frame()'in
        ayni dondurdugu deger, birebir ayni anlamda.
    """
    output, boxes, pairs, needed_indices, valid_box_indices, valid_crops = pending

    texts_by_box_idx = {}
    confident_indices = set()
    if valid_crops:
        rec_results = recognize_batched(engine, char_dict, valid_crops, profiler)
        for box_idx, (text, conf) in zip(valid_box_indices, rec_results):
            # clean_nbp_text: NBP blogunun mevcut-okuma baslik kutusu "NBP",
            # "Auto 1 min" ve bir zaman damgasini TEK kaynasmis string olarak
            # veriyor - vital olmayan kismini burada temizliyoruz (ana
            # projedeki paddle_backend.py ile ayni yer/sira).
            text = clean_nbp_text(text)
            texts_by_box_idx[box_idx] = text
            if text and conf >= min_confidence:
                confident_indices.add(box_idx)

    with profiler.measure("OCR Result Merge"):
        confident_pairs = [(l, v) for l, v in pairs if l in confident_indices and v in confident_indices]
        vitals = build_label_value_output(confident_pairs, texts_by_box_idx)

        # NBP hicbir zaman geometrik bir label:value cifti olusturamiyor
        # (bkz. extract_nbp_reading'in docstring'i) - guven esigini gecmis
        # ayni metinlerden burada ayrica olusturuluyor, ana projedeki
        # paddle_backend.py ile ayni mantik.
        nbp_reading = extract_nbp_reading(texts_by_box_idx[i] for i in confident_indices)
        if nbp_reading is not None:
            vitals["NBP"] = nbp_reading

    with profiler.measure("Visualization"):
        for box_idx in needed_indices:
            if box_idx not in confident_indices:
                continue
            pts = boxes[box_idx].astype(np.int32)
            text = texts_by_box_idx[box_idx]
            cv2.polylines(output, [pts], True, (0, 255, 0), 2)
            cv2.putText(
                output, text, tuple(pts[0]),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1, cv2.LINE_AA,
            )

    return output, vitals, list(texts_by_box_idx.values())


def process_frame(frame, engine, char_dict, active_channels, min_confidence, profiler):
    """Tek-thread'li/senkron kullanim icin (bkz. benchmark_board.py, hala
    DEGISMEDEN bu fonksiyonu cagiriyor) - detect_and_crop() + recognize_and_
    merge()'i sirayla cagirir, DAVRANIS eski (tek-fonksiyonlu) surumle
    BIREBIR AYNI, sadece icerigi 2026-07-22'de iki fonksiyona bolundu (bkz.
    o iki fonksiyonun docstring'i - main()'in thread'li pipeline'i onlari
    ayri ayri, farkli thread'lerden cagiriyor)."""
    pending = detect_and_crop(frame, engine, active_channels, profiler)
    return recognize_and_merge(pending, engine, char_dict, min_confidence, profiler)


def load_char_dict(path: str) -> list:
    with open(path, "r", encoding="utf-8") as f:
        return ["blank"] + [line.strip("\n") for line in f]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--video", required=True, help="Video dosyasi / kamera index / RTSP url")
    parser.add_argument("--engine", choices=["onnx", "rknn-sim", "board"], default="onnx")
    parser.add_argument("--det-model", required=True, help="engine=onnx/rknn-sim -> det.onnx; engine=board -> det.rknn")
    parser.add_argument("--rec-model", required=True, help="engine=onnx/rknn-sim -> rec.onnx; engine=board -> rec.rknn")
    parser.add_argument("--char-dict", required=True, help="latin_dict.txt / ppocr_keys_v1.txt")
    parser.add_argument(
        "--core", choices=["auto", "0", "1", "2", "0_1", "0_1_2", "all"], default="auto",
        help="Sadece --engine board icin: RK3576'nin NPU core secimi (bkz. engines.py::BoardEngine)",
    )
    parser.add_argument("--save", default=None, help="Kaydedilecek .mp4 yolu (opsiyonel)")
    parser.add_argument("--no-display", action="store_true", help="GUI penceresi acma (WSL/board headless icin)")
    parser.add_argument(
        "--min-confidence", type=float, default=MIN_CONFIDENCE_DEFAULT,
        help=f"Bu guvenin altindaki kutular cizilmez/vitals'a girmez (varsayilan: {MIN_CONFIDENCE_DEFAULT})",
    )
    parser.add_argument(
        "--profile", action="store_true",
        help="Ana projedeki main.py ile ayni detayda per-frame profil raporu "
             "(her asama + Recognition'in her ROI icin ayri suresi) ve "
             "cikista performans ozeti yazdirir. Verilmese bile 'Vitals: {...}' "
             "her karede yazdirilir - bu, profiling'den bagimsiz.",
    )
    return parser.parse_args()


_STOP = object()  # uretici -> tuketici sentinel'i: "video/kaynak bitti ya da durduruldu, daha fazla is yok"


def _put_or_stop(work_queue: "queue.Queue", item, stop_event: threading.Event) -> bool:
    """work_queue.put()'u SINIRSIZ bloke olmadan dener - maxsize=1 kuyruk
    doluyken tuketici de durmussa (orn. 'q' ile cikis) sonsuza kadar
    beklemek yerine, stop_event her 0.5s'de kontrol edilir. main()'in
    finally blogu 'q' sonrasi kuyrugu bir kez bosalttigi icin (bkz. main())
    bu normalde hemen basarili olur - burasi sadece kilitlenme onleyici bir
    guvenlik agi. Basarili olursa True, stop_event set edilip vazgecilirse
    False doner."""
    while not stop_event.is_set():
        try:
            work_queue.put(item, timeout=0.5)
            return True
        except queue.Full:
            continue
    return False


def _detection_producer_loop(cap, engine, active_channels, active_channels_lock, profiler,
                              pause_event, stop_event, work_queue):
    """Arka plan (uretici) thread'i: Frame Capture + detect_and_crop() (HSV +
    Detection + ROI Merge + Crop). recognize_and_merge() (Recognition + OCR
    Result Merge + Visualization) ana thread'de calisirken bu thread BIR
    SONRAKI karenin Detection'ini calistirabilir - kullanicinin istedigi
    pipeline parallelism tam olarak bu (bkz. modulun ust docstring'i).

    work_queue maxsize=1 (main()'de olusturulur) oldugu icin tuketici bir
    onceki kareyi bitirmeden bu thread ikinci bir kareyi kuyruklayamaz -
    "N+1 Detection, N Recognition" derinliginde kaliyor, daha derin bir
    pipeline/gecikme birikmiyor.

    Kendi profiler nesnesini kullanir (ana thread'in kendi profiler'indan
    AYRI) - FrameProfiler'in _current/_totals dict'leri iki thread'den ayni
    anda mutasyona ugramasin diye (bkz. main()'in profiler kurulumu)."""
    while not stop_event.is_set():
        if pause_event.is_set():
            time.sleep(0.01)
            continue
        with profiler.measure("Frame Capture"):
            ok, frame = cap.read()
        if not ok:
            break
        with active_channels_lock:
            channels_snapshot = dict(active_channels)
        pending = detect_and_crop(frame, engine, channels_snapshot, profiler)
        profiler.end_frame()
        if not _put_or_stop(work_queue, (frame, pending), stop_event):
            return
    _put_or_stop(work_queue, _STOP, stop_event)


def main() -> None:
    args = parse_args()
    char_dict = load_char_dict(args.char_dict)
    # rec_batch_size sadece --engine rknn-sim icin anlamli (RknnSimEngine onnx'ten
    # yeniden build eder) - onnx/board zaten kendi dosyalarinin sabit batch'ini
    # kullanir. Ikisinin de REC_BATCH_SIZE ile AYNI olmasi sart (bkz. modul docstring'i).
    engine = build_engine(args.engine, args.det_model, args.rec_model, rec_batch_size=REC_BATCH_SIZE, core=args.core)
    active_channels = dict(ACTIVE_CHANNELS_DEFAULT)
    active_channels_lock = threading.Lock()

    # Uretici (Detection) ve tuketici (Recognition) THREAD BASINA AYRI birer
    # FrameProfiler kullanir - ikisi de ayni nesneyi paylasirsa _current/
    # _totals dict'lerine iki thread'den ayni anda yazilir (bkz. detect_and_
    # crop/recognize_and_merge'in hangi thread'den cagrildigi - modulun ust
    # docstring'i). --profile verilmemisse per-frame rapor hic basilmaz,
    # olcumler yine de biriktirilir - cikista print_summary() HER ZAMAN
    # cagrilir (ana projedeki main.py gibi), iki thread icin AYRI AYRI.
    producer_profiler = FrameProfiler(
        print_every_n_frames=1 if args.profile else 10 ** 9,
        blank_line_after=BLANK_LINE_AFTER,
    )
    consumer_profiler = FrameProfiler(
        print_every_n_frames=1 if args.profile else 10 ** 9,
        blank_line_after=BLANK_LINE_AFTER,
    )

    source = int(args.video) if args.video.isdigit() else args.video
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Video acilamadi: {args.video}")

    writer = None
    if args.save:
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps_in = cap.get(cv2.CAP_PROP_FPS) or 25.0
        writer = cv2.VideoWriter(args.save, cv2.VideoWriter_fourcc(*"mp4v"), fps_in, (w, h))

    pause_event = threading.Event()
    stop_event = threading.Event()
    work_queue = queue.Queue(maxsize=1)  # "N+1 Detection, N Recognition" derinliginde - daha derin degil

    producer = threading.Thread(
        target=_detection_producer_loop,
        args=(cap, engine, active_channels, active_channels_lock, producer_profiler,
              pause_event, stop_event, work_queue),
        daemon=True,
    )
    producer.start()

    prev_time = time.time()
    frame_count = 0
    run_start = time.time()
    output = None

    try:
        while True:
            if not pause_event.is_set():
                item = work_queue.get()
                if item is _STOP:
                    print("Video bitti / kamera koptu.")
                    break
                _frame, pending = item

                output, vitals, _recognized_texts = recognize_and_merge(
                    pending, engine, char_dict, args.min_confidence, consumer_profiler,
                )
                with consumer_profiler.measure("Visualization"):
                    now = time.time()
                    fps = 1.0 / max(now - prev_time, 1e-6)
                    prev_time = now
                    cv2.putText(output, f"FPS: {fps:.1f}", (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2, cv2.LINE_AA)
                with consumer_profiler.measure("Video Write"):
                    if writer is not None:
                        writer.write(output)
                consumer_profiler.end_frame()
                frame_count += 1
                if vitals:
                    print(f"Vitals: {vitals}")
            else:
                if output is not None:
                    cv2.putText(output, "PAUSED", (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2, cv2.LINE_AA)

            if not args.no_display:
                if output is not None:
                    cv2.imshow(f"HSV + OCR ({args.engine})", output)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    stop_event.set()
                    break
                elif key == ord(" "):
                    if pause_event.is_set():
                        pause_event.clear()
                    else:
                        pause_event.set()
                elif key in KEY_TO_CHANNEL:
                    ch = KEY_TO_CHANNEL[key]
                    with active_channels_lock:
                        active_channels[ch] = not active_channels[ch]
    finally:
        stop_event.set()
        # Uretici, kuyruk dolu (maxsize=1) oldugu icin put()'ta bekliyor
        # olabilir ('q' ile cikildiginde tuketici artik hic get() cagirmiyor) -
        # bir kez bosaltip _put_or_stop()'un stop_event'i gorup cikmasini
        # saglamak icin kuyrugu drenaj ediyoruz, sonra producer.join() ile
        # temiz kapanisi garanti ediyoruz.
        try:
            while True:
                work_queue.get_nowait()
        except queue.Empty:
            pass
        producer.join(timeout=5.0)

        cap.release()
        if writer is not None:
            writer.release()
        cv2.destroyAllWindows()
        engine.close()

        elapsed = time.time() - run_start
        overall_fps = frame_count / elapsed if elapsed > 0 else 0.0
        print("\n===== TOPLAM (iki thread birlikte, gercek pipeline hizi) =====")
        print(f"Islenen kare        : {frame_count}")
        print(f"Toplam sure         : {elapsed:.2f} s")
        print(f"Ortalama FPS        : {overall_fps:.2f}")

        print("\n===== DETECTION THREAD (uretici) profili =====")
        producer_profiler.print_summary()
        print("\n===== RECOGNITION THREAD (tuketici) profili =====")
        consumer_profiler.print_summary()


if __name__ == "__main__":
    main()
