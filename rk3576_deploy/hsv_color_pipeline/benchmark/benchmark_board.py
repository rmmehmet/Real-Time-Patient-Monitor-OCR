# -*- coding: utf-8 -*-
"""
benchmark_board.py
===================
../benchmark/value_benchmark.py'nin RK3576/RKNN (ya da WSL rknn-sim/ONNX)
karsiligi - infer_hsv_onnx_video.py'nin process_frame()'ini ground_truth.csv'ye
karsi calistirip alan-basina ve genel dogruluk raporu uretir.

ground_truth.csv NASIL OLUSTURULDU (2026-07-21 senkronizasyonu): artik
../benchmark/ground_truth_manual.csv ile BIREBIR AYNI dosya (video MD5
dogrulandi - iki kopya birebir ayni) - media/MH Vitals.mp4'te SANIYEDE BIR
kare, gercek ekran goruntusu GORSEL olarak (OCR'a guvenilmeden) tek tek
okunarak elle dogrulanmis 7 alan (NBP/Pulse/awRR/etCO2/SpO2/HR/Tperi). Eski
surum 10 saniyede bir orneklenen, imCO2/NBP_sys/NBP_dia/NBP_map iceren 9
alanlik bir dosyaydi - bkz. compare_utils.py'nin senkronizasyon notu.

Bu dosya, ../benchmark/value_benchmark.py ile AYNI compare_utils.py mantigini
kullanir (bu klasordeki kopya - rk3576_deploy'un "tek basina calisabilmeli"
kuralina uyar) - boylece PC ve kart sonuclari BIREBIR AYNI metrikle
karsilastirilabilir.

KULLANIM (ONNX ile, PC/WSL'de de calisir):
    python benchmark_board.py --engine onnx \
        --det-model ./onnx_out/det.onnx --rec-model ./onnx_out/rec.onnx \
        --char-dict ./latin_dict.txt

KULLANIM (GERCEK RK3576 KARTINDA):
    python3 benchmark_board.py --engine board \
        --det-model ./det.rknn --rec-model ./rec.rknn \
        --char-dict ./latin_dict.txt

--video verilmezse bu klasordeki "MH Vitals.mp4" kullanilir (ground_truth.csv
ile ayni video - kartta da mevcut, bkz. README.md).

2026-07-27: screen-tracking-aware rewrite. screen_tracker.py STATEFUL -
tracking modunun devreye girip girmedigi, ne zamandir tracking'te oldugu
tamamen ONCEKI HER karenin gecmisine bagli. Eski surum (saniyede bir,
cap.set(POS_FRAMES,...) ile dogrudan o saniyeye ATLAYAN) her ornegi izole
isliyordu - tracking kapaliyken sorun degildi (her kare zaten ayni tam-detect
yolunu izliyordu), ama tracking acikken bu izolasyon sistemin hicbir zaman
"tracking" moduna gececek gecmisi biriktirememesi demek - yani --no-screen-
tracking verilmemis olsa bile ESKI davranisi (her zaman tam-detect) sessizce
olcerdi. Sirali/tracking-aware kare dongusu artik ocr_runner_board.py'de -
label_benchmark_board.py ile AYNI ornekleme mantigini paylasir (bkz. o
dosyanin ust docstring'i, ../pc_pipeline/benchmark/ocr_runner.py'nin ayni
gerekcesi).
"""
import argparse
import csv
import os
import sys
import warnings

warnings.filterwarnings("ignore")

_PIPELINE_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _PIPELINE_ROOT)  # infer_hsv_onnx_video.py lives here
sys.path.insert(0, os.path.join(_PIPELINE_ROOT, "core"))  # engines.py/etc. live here
sys.path.insert(0, os.path.join(_PIPELINE_ROOT, "benchmark", "metrics"))  # compare_utils.py lives here

from compare_utils import compare_frame, load_ground_truth, summarize
from engines import build_engine
from infer_hsv_onnx_video import MIN_CONFIDENCE_DEFAULT, REC_BATCH_SIZE, load_char_dict
from ocr_runner_board import run_raw_vitals_per_second


def parse_args() -> argparse.Namespace:
    here = os.path.dirname(os.path.abspath(__file__))
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--video", default=os.path.join(here, "MH Vitals.mp4"))
    parser.add_argument("--ground-truth", default=os.path.join(here, "ground_truth.csv"))
    parser.add_argument("--engine", choices=["onnx", "rknn-sim", "board"], default="onnx")
    parser.add_argument("--det-model", required=True)
    parser.add_argument("--rec-model", required=True)
    parser.add_argument("--char-dict", required=True)
    parser.add_argument(
        "--core", choices=["auto", "0", "1", "2", "0_1", "0_1_2", "all"], default="auto",
        help="Sadece --engine board icin: RK3576'nin NPU core secimi (bkz. engines.py::BoardEngine)",
    )
    parser.add_argument("--min-confidence", type=float, default=MIN_CONFIDENCE_DEFAULT)
    parser.add_argument("--output", default=None, help="Detayli kare-kare karsilastirma CSV'si (opsiyonel)")
    parser.add_argument(
        "--no-screen-tracking", action="store_true",
        help="OCR-based screen change detection/tracking'i kapat (her zaman tam-detect baseline'ini olcer)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ground_truth = load_ground_truth(args.ground_truth)
    char_dict = load_char_dict(args.char_dict)
    engine = build_engine(args.engine, args.det_model, args.rec_model, rec_batch_size=REC_BATCH_SIZE, core=args.core)

    try:
        raw_vitals_by_second = run_raw_vitals_per_second(
            args.video, engine, char_dict, args.min_confidence,
            screen_tracking_enabled=not args.no_screen_tracking,
        )
    finally:
        engine.close()

    all_results = {}
    detail_rows = []
    for t in sorted(ground_truth.keys()):
        vitals = raw_vitals_by_second.get(t, {})
        frame_result = compare_frame(vitals, ground_truth[t])
        all_results[t] = frame_result

        for field, outcome in frame_result.items():
            detail_rows.append({
                "time_s": t, "field": field,
                "expected": outcome["expected"], "predicted": outcome["predicted"],
                "status": outcome["status"],
            })

        if frame_result:
            print(f"t={t:>4}s | " + " | ".join(
                f"{field}: {outcome['predicted']!r} ({outcome['status']}, beklenen={outcome['expected']!r})"
                for field, outcome in frame_result.items()
            ))

    summarize(all_results)

    if args.output:
        with open(args.output, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["time_s", "field", "expected", "predicted", "status"])
            writer.writeheader()
            writer.writerows(detail_rows)
        print(f"\nDetayli sonuclar yazildi: {args.output}")


if __name__ == "__main__":
    main()
