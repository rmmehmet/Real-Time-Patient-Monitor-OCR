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
    5) Her kirpmayi rec modeline ver, CTC decode ile metni cikar.
    6) Guven skoru --min-confidence altindaysa kutuyu (ve varsa ciftini)
       ele - dalga formu gibi sahte tespitler zaten dusuk guvenle
       isaretleniyor.
    7) Eslesen ciftlerden {label: value} sozlugunu olustur, her karede yazdir.
    8) Kutu+metni orijinal frame uzerine ciz, goster/kaydet.

Pre/post-processing fonksiyonlari bu klasordeki pp_ocr_pre_post.py'den AYNEN
kullanilir (export/build sirasinda kullanilan sabitlerle - DET_INPUT_SHAPE,
REC_INPUT_SHAPE, DB_* esikleri - birebir tutarli olmasi icin; bu dosyayi
degistirmeden calistir, aksi halde export/inference preprocessing'i birbirinden
sapar - bkz. model_conversion/docs/08_accuracy_pitfalls_checklist.md).
engines.py de degistirilmedi - bu dosyadaki degisiklikler sadece HSV/ROI
Merge/profiling katmaninda, model calistirma/pre-post-processing katmaninda degil.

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
from roi_merge import build_label_value_output, prepare_ocr_rois
from pp_ocr_pre_post import (
    det_preprocess, det_postprocess,
    rec_preprocess, ctc_greedy_decode,
    get_rotate_crop_image,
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


def process_frame(frame, engine, char_dict, active_channels, min_confidence, profiler):
    """Tek bir kareyi isler: HSV maske -> det -> ROI Merge -> (crop + rec) x
    secilen kutu -> annotate. ../pipeline.py + ../ocr_backend/paddle_backend.py
    ile ayni asama sirasi ve ayni FrameProfiler stage isimleri kullanilir.

    Returns:
        (output, vitals): kutu/metin cizilmis orijinal-boyutlu BGR goruntu,
        ve {label_text: value_text} sozlugu (bkz. roi_merge.py).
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
        return output, {}

    with measure("ROI Merge"):
        pairs, passthrough = prepare_ocr_rois(boxes, combined)

    if not pairs and not passthrough:
        return output, {}

    # Sadece eslesen ciftlerin + passthrough kutularinin indeksleri - geri
    # kalan her sey (eslesmeyen alarm limitleri, dusuk-doluluklu dalga formu
    # kutulari, vb.) recognition'a hic gitmeden burada elenir.
    needed_indices = sorted({idx for pair in pairs for idx in pair} | set(passthrough))

    texts_by_box_idx = {}
    confident_indices = set()
    for box_idx in needed_indices:
        box = boxes[box_idx]
        with measure("Crop Text Regions"):
            crop = get_rotate_crop_image(combined, box)
        if crop.size == 0:
            continue

        # Bu script her kirpmayi TEK TEK isliyor (PaddleOCR'in aksine batch
        # yapmiyor), bu yuzden Recognition Preprocess/Inference/Decode'un
        # UCU DE burada gercekten ROI-basina - ana projede (paddle_backend.py)
        # Inference/Decode batch toplami olarak raporlanmak zorundaydi, ama
        # burada gercek per-ROI degerler.
        with profiler.measure_roi("Recognition Preprocess"):
            rec_input = rec_preprocess(crop)
        with profiler.measure_roi("Recognition Inference"):
            rec_out = engine.run_rec(rec_input)
        with profiler.measure_roi("Recognition Decode"):
            text, conf = ctc_greedy_decode(rec_out, char_dict)

        texts_by_box_idx[box_idx] = text
        if text and conf >= min_confidence:
            confident_indices.add(box_idx)

    with measure("OCR Result Merge"):
        confident_pairs = [(l, v) for l, v in pairs if l in confident_indices and v in confident_indices]
        vitals = build_label_value_output(confident_pairs, texts_by_box_idx)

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

    return output, vitals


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
    engine = build_engine(args.engine, args.det_model, args.rec_model)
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
                output, vitals = process_frame(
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
