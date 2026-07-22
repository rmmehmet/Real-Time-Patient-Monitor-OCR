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
"""
import argparse
import time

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


def process_frame(frame, engine, char_dict, active_channels, min_confidence, profiler):
    """Tek bir kareyi isler: HSV maske -> det -> ROI Merge -> (crop + batched rec) x
    secilen kutular -> annotate. ../pipeline.py + ../ocr_backend/paddle_backend.py
    ile ayni asama sirasi ve ayni FrameProfiler stage isimleri kullanilir.

    Returns:
        (output, vitals, recognized_texts):
          - output: kutu/metin cizilmis orijinal-boyutlu BGR goruntu.
          - vitals: {label_text: value_text} sozlugu (bkz. roi_merge.py) -
            SADECE basariyla eslesmis label+value ciftleri.
          - recognized_texts: o karede recognition'in ciktigi TUM metinlerin
            duz listesi (eslesmis olsun olmasin) - orn. benchmark_board.py'nin
            NBP gibi eslesmemis/passthrough degerleri de olcebilmesi icin.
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
        return output, {}, []

    with measure("ROI Merge"):
        pairs, passthrough, _channel_by_index = prepare_ocr_rois(boxes, combined)

    if not pairs and not passthrough:
        return output, {}, []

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

    with measure("OCR Result Merge"):
        confident_pairs = [(l, v) for l, v in pairs if l in confident_indices and v in confident_indices]
        vitals = build_label_value_output(confident_pairs, texts_by_box_idx)

        # NBP hicbir zaman geometrik bir label:value cifti olusturamiyor
        # (bkz. extract_nbp_reading'in docstring'i) - guven esigini gecmis
        # ayni metinlerden burada ayrica olusturuluyor, ana projedeki
        # paddle_backend.py ile ayni mantik.
        nbp_reading = extract_nbp_reading(texts_by_box_idx[i] for i in confident_indices)
        if nbp_reading is not None:
            vitals["NBP"] = nbp_reading

    with measure("Visualization"):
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


def main() -> None:
    args = parse_args()
    char_dict = load_char_dict(args.char_dict)
    # rec_batch_size sadece --engine rknn-sim icin anlamli (RknnSimEngine onnx'ten
    # yeniden build eder) - onnx/board zaten kendi dosyalarinin sabit batch'ini
    # kullanir. Ikisinin de REC_BATCH_SIZE ile AYNI olmasi sart (bkz. modul docstring'i).
    engine = build_engine(args.engine, args.det_model, args.rec_model, rec_batch_size=REC_BATCH_SIZE, core=args.core)
    active_channels = dict(ACTIVE_CHANNELS_DEFAULT)

    # --profile verilmemisse per-frame rapor hic basilmaz (print_every_n_frames
    # pratikte sonsuz), ama olcumler yine de biriktirilir - cikista
    # print_summary() her zaman cagrilir (ana projedeki main.py gibi).
    profiler = FrameProfiler(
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

    paused = False
    prev_time = time.time()
    frame = None
    output = None

    try:
        while True:
            if not paused:
                with profiler.measure("Frame Capture"):
                    ok, frame = cap.read()
                if not ok:
                    print("Video bitti / kamera koptu.")
                    break

                # process_frame (ve dolayisiyla profiler.measure*/end_frame)
                # SADECE yeni bir frame islenirken cagrilir - duraklatilmisken
                # her dongude ayni frame'i yeniden isleyip profiler._current'i
                # end_frame() hic cagrilmadan biriktirmemek icin (ana projedeki
                # main.py'nin ayni "if not paused" korumasi).
                output, vitals, _recognized_texts = process_frame(
                    frame, engine, char_dict, active_channels, args.min_confidence, profiler,
                )
                with profiler.measure("Visualization"):
                    now = time.time()
                    fps = 1.0 / max(now - prev_time, 1e-6)
                    prev_time = now
                    cv2.putText(output, f"FPS: {fps:.1f}", (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2, cv2.LINE_AA)
                with profiler.measure("Video Write"):
                    if writer is not None:
                        writer.write(output)
                profiler.end_frame()
                if vitals:
                    print(f"Vitals: {vitals}")
            else:
                cv2.putText(output, "PAUSED", (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2, cv2.LINE_AA)

            if not args.no_display:
                cv2.imshow(f"HSV + OCR ({args.engine})", output)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                elif key == ord(" "):
                    paused = not paused
                elif key in KEY_TO_CHANNEL:
                    ch = KEY_TO_CHANNEL[key]
                    active_channels[ch] = not active_channels[ch]
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        cv2.destroyAllWindows()
        engine.close()
        profiler.print_summary()


if __name__ == "__main__":
    main()
