# -*- coding: utf-8 -*-
"""
benchmark_pc.py
===============
PC/PaddleOCR pipeline'ini (root projedeki pipeline.py + ocr_backend/paddle_backend.py)
benchmark/ground_truth.csv'ye karsi calistirip alan-basina ve genel dogruluk
raporu uretir.

ground_truth.csv NASIL OLUSTURULDU (bkz. benchmark/README.md):
    media/MH Vitals.mp4 videosunda her 10 saniyede bir kare, gercek ekran
    goruntusu GORSEL olarak (OCR'a guvenilmeden) okunarak elle dogrulanmis
    HR/SpO2/etCO2/imCO2/awRR/Tperi/NBP(sys/dia/map) degerleri. Bu yuzden bu
    script'in urettigi dogruluk, sistemin OCR ciktisiyla kendi ciktisini degil,
    GERCEK ekran degerleriyle karsilastirir.

KULLANIM:
    python benchmark/benchmark_pc.py
    python benchmark/benchmark_pc.py --video "baska/video.mp4" --ground-truth benchmark/ground_truth.csv
    python benchmark/benchmark_pc.py --output benchmark/results_pc.csv   # detayli kare-kare CSV de yazar

Not: rk3576_deploy/benchmark_board.py bu dosyanin RKNN/board karsiligi -
ayni ground_truth.csv'yi kullanir ama kendi pipeline'ini (infer_hsv_onnx_video.py)
calistirir; ikisi ayni compare_utils.py mantigini (birebir kopya, bkz. o
dosyanin docstring'i) kullanarak KARSILASTIRILABILIR sonuc uretir.
"""
import argparse
import csv
import os
import sys
import warnings

warnings.filterwarnings("ignore")

# benchmark/ klasorunden calistirilinca root projeyi (pipeline.py, config.py,
# ocr_backend/) import edebilmek icin ust dizini path'e ekliyoruz.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2

from compare_utils import compare_frame, load_ground_truth, summarize

from config import OCRConfig
from ocr_backend import get_backend
from pipeline import OCRPipeline


def parse_args() -> argparse.Namespace:
    here = os.path.dirname(os.path.abspath(__file__))
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--video", default=os.path.join(here, "..", "media", "MH Vitals.mp4"))
    parser.add_argument("--ground-truth", default=os.path.join(here, "ground_truth.csv"))
    parser.add_argument("--output", default=None, help="Detayli kare-kare karsilastirma CSV'si (opsiyonel)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ground_truth = load_ground_truth(args.ground_truth)

    config = OCRConfig()
    config.video_path = args.video
    backend = get_backend(config)
    backend.warmup()
    pipeline = OCRPipeline(backend)

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise RuntimeError(f"Video acilamadi: {args.video}")
    fps = cap.get(cv2.CAP_PROP_FPS)

    active_channels = {"green": True, "yellow": True, "white": True, "red": True}

    all_results = {}
    detail_rows = []
    for t in sorted(ground_truth.keys()):
        frame_idx = int(round(t * fps))
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ok, frame = cap.read()
        if not ok:
            print(f"t={t}s: kare okunamadi (video sonu?), atlaniyor.")
            continue

        _output, ocr_results = pipeline.process_frame(frame, active_channels, profiler=None)
        recognized_texts = [text for _bbox, text, _conf in ocr_results]
        vitals = getattr(backend, "last_vitals", {})

        frame_result = compare_frame(vitals, recognized_texts, ground_truth[t])
        all_results[t] = frame_result

        for field, outcome in frame_result.items():
            detail_rows.append({
                "time_s": t, "field": field,
                "expected": outcome["expected"], "predicted": outcome["predicted"],
                "match": outcome["match"],
            })

        print(f"t={t:>4}s | " + " | ".join(
            f"{field}: {outcome['predicted']!r} ({'OK' if outcome['match'] else 'MISS'}, beklenen={outcome['expected']!r})"
            for field, outcome in frame_result.items()
        ))

    cap.release()
    backend.close()

    summarize(all_results)

    if args.output:
        with open(args.output, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["time_s", "field", "expected", "predicted", "match"])
            writer.writeheader()
            writer.writerows(detail_rows)
        print(f"\nDetayli sonuclar yazildi: {args.output}")


if __name__ == "__main__":
    main()
