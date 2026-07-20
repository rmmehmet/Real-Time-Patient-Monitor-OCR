# -*- coding: utf-8 -*-
"""
infer_hsv_onnx_video.py
=========================
Ana projedeki (real-time-ocr) HSV renk maskeleme yaklasimini, bu klasorde
donusturulmus PaddleOCR modelleriyle (varsayilan: det.onnx + rec.onnx;
RKNN simulator icin --engine rknn-sim; RK3576 KARTI icin --engine board)
birlestiren giris scripti. HSV mantigi hsv_mask.py'de, motor siniflari
engines.py'de - bu dosya sadece CLI + video donguyu yonetir.

Akis (ana projenin pipeline.py + color_masks.py mantigiyla BIREBIR ayni):
    1) Frame'den 5 renk kanali (green/yellow/red/white/gray) icin HSV maskesi
       cikar, hepsini TEK bir goruntude birlestir (bitwise_or) - boylece
       detection SADECE BIR KEZ calisir (ana projenin ana optimizasyonu,
       bkz. hsv_mask.py / ../color_masks.py::build_combined_mask).
    2) Bu birlesik (renkli metin disi her sey siyah) goruntuyu det modeline ver.
    3) Cikan her kutuyu AYNI birlesik goruntuden kirp (orijinal frame'den DEGIL -
       ana proje de boyle yapiyor: sadece renkli metin taniniyor, arka plandaki
       tesadufen benzer metin yok sayiliyor).
    4) Her kirpmayi rec modeline ver, CTC decode ile metni cikar.
    5) Guven skoru --min-confidence altindaysa kutuyu at - dalga formu
       (EKG/Pleth/CO2 egrisi) gibi HSV maskesine yakalanip yanlislikla
       "metin" sanilan kutular recognizer tarafindan zaten dusuk guvenle
       isaretleniyor (gercek metinlerin hicbiri bu kadar dusuk cikmiyor),
       bu yuzden statik ROI'ye ya da monitore ozel bir geometriye gerek
       kalmadan, tum monitor markalarinda gecerli tek bir esikle elenebiliyor.
    6) Kutu+metni orijinal frame uzerine ciz, goster/kaydet.

Pre/post-processing fonksiyonlari bu klasordeki pp_ocr_pre_post.py'den AYNEN
kullanilir (export/build sirasinda kullanilan sabitlerle - DET_INPUT_SHAPE,
REC_INPUT_SHAPE, DB_* esikleri - birebir tutarli olmasi icin; bu dosyayi
degistirmeden calistir, aksi halde export/inference preprocessing'i birbirinden
sapar - bkz. model_conversion/docs/08_accuracy_pitfalls_checklist.md).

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
    1-5=renk kanali ac/kapa (green/yellow/red/white/gray)
"""
import argparse
import time

import cv2
import numpy as np

from engines import build_engine
from hsv_mask import build_combined_mask
from pp_ocr_pre_post import (
    det_preprocess, det_postprocess,
    rec_preprocess, ctc_greedy_decode,
    get_rotate_crop_image,
)

ACTIVE_CHANNELS_DEFAULT = {"green": True, "yellow": True, "red": True, "white": True, "gray": True}
KEY_TO_CHANNEL = {ord("1"): "green", ord("2"): "yellow", ord("3"): "red", ord("4"): "white", ord("5"): "gray"}

# Gercek monitor goruntusunde olculdu: dalga formu (EKG/Pleth/CO2 egrisi)
# kaynakli sahte kutular recognizer'dan hep dusuk guven aliyor (0.11-0.50),
# gercek metinlerin en dusugu bile bu esigin uzerinde kaliyor (bkz. sohbet
# gecmisindeki gercek olcum: '29' 0.627, '1mV' 0.673 - en yakin gercekler).
MIN_CONFIDENCE_DEFAULT = 0.6


def process_frame(frame, engine, char_dict, active_channels, min_confidence=MIN_CONFIDENCE_DEFAULT, timings=None):
    """Tek bir kareyi isler: HSV maske -> det -> (crop + rec) x kutu -> annotate.

    Args:
        min_confidence: bu degerin altindaki guven skoruna sahip kutular
            cizilmez (dalga formu gibi sahte tespitleri elemek icin).
        timings: verilirse, her asamanin suresini (saniye) buraya ekler
            (bkz. --profile) - hangi adimin fps'i yediginin olculmesi icin.

    Returns:
        Kutu/metin cizilmis, orijinal frame boyutunda BGR goruntu.
    """
    t0 = time.perf_counter()
    combined = build_combined_mask(frame, active_channels)

    t1 = time.perf_counter()
    det_input, meta = det_preprocess(combined)
    t2 = time.perf_counter()
    det_out = engine.run_det(det_input)
    t3 = time.perf_counter()
    boxes = det_postprocess(det_out, meta)
    t4 = time.perf_counter()

    output = frame.copy()
    rec_pre_total = rec_infer_total = rec_post_total = 0.0
    for box in boxes:
        crop = get_rotate_crop_image(combined, box)
        if crop.size == 0:
            continue
        r0 = time.perf_counter()
        rec_input = rec_preprocess(crop)
        r1 = time.perf_counter()
        rec_out = engine.run_rec(rec_input)
        r2 = time.perf_counter()
        text, conf = ctc_greedy_decode(rec_out, char_dict)
        r3 = time.perf_counter()
        rec_pre_total += r1 - r0
        rec_infer_total += r2 - r1
        rec_post_total += r3 - r2
        if not text or conf < min_confidence:
            continue
        pts = box.astype(np.int32)
        cv2.polylines(output, [pts], True, (0, 255, 0), 2)
        cv2.putText(
            output, f"{text} ({conf:.2f})", tuple(pts[0]),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1, cv2.LINE_AA,
        )
    t5 = time.perf_counter()

    if timings is not None:
        timings.setdefault("hsv_mask", []).append(t1 - t0)
        timings.setdefault("det_pre", []).append(t2 - t1)
        timings.setdefault("det_infer", []).append(t3 - t2)
        timings.setdefault("det_post", []).append(t4 - t3)
        timings.setdefault("rec_pre", []).append(rec_pre_total)
        timings.setdefault("rec_infer", []).append(rec_infer_total)
        timings.setdefault("rec_post", []).append(rec_post_total)
        timings.setdefault("annotate", []).append(t5 - t4 - rec_pre_total - rec_infer_total - rec_post_total)
        timings.setdefault("box_count", []).append(len(boxes))
    return output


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
        help=f"Bu guvenin altindaki kutular cizilmez (varsayilan: {MIN_CONFIDENCE_DEFAULT}) - "
             "dalga formu gibi sahte tespitleri elemek icin",
    )
    parser.add_argument(
        "--profile", action="store_true",
        help="Her 30 karede bir asama basina ortalama sure (ms) ve kutu sayisini yazdirir "
             "(hsv_mask/det_pre/det_infer/det_post/rec_pre/rec_infer/rec_post/annotate) - "
             "fps darboğazının hangi adimdan geldigini olcmek icin.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    char_dict = load_char_dict(args.char_dict)
    engine = build_engine(args.engine, args.det_model, args.rec_model)
    active_channels = dict(ACTIVE_CHANNELS_DEFAULT)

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
    timings = {} if args.profile else None
    frame_no = 0

    try:
        while True:
            if not paused:
                ok, frame = cap.read()
                if not ok:
                    print("Video bitti / kamera koptu.")
                    break

            output = process_frame(
                frame, engine, char_dict, active_channels, args.min_confidence, timings=timings,
            )

            if args.profile:
                frame_no += 1
                if frame_no % 30 == 0:
                    parts = []
                    for key in ("hsv_mask", "det_pre", "det_infer", "det_post", "rec_pre", "rec_infer", "rec_post", "annotate"):
                        vals = timings.get(key, [])
                        avg_ms = (sum(vals) / len(vals)) * 1000 if vals else 0.0
                        parts.append(f"{key}={avg_ms:.1f}ms")
                    box_vals = timings.get("box_count", [])
                    avg_boxes = sum(box_vals) / len(box_vals) if box_vals else 0.0
                    print(f"[profile] frame {frame_no} | " + " ".join(parts) + f" | avg_boxes={avg_boxes:.1f}")
                    timings.clear()

            now = time.time()
            fps = 1.0 / max(now - prev_time, 1e-6)
            prev_time = now
            status = "PAUSED" if paused else f"FPS: {fps:.1f}"
            cv2.putText(output, status, (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2, cv2.LINE_AA)

            if writer is not None:
                writer.write(output)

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


if __name__ == "__main__":
    main()
