# -*- coding: utf-8 -*-
"""
label_benchmark_board.py
=========================
../pc_pipeline/benchmark/label_benchmark.py'nin kart karsiligi - HAM OCR
label metnini (deger degil - bkz. benchmark_board.py) ground_truth.csv'ye
karsi calistirip alan-basina ve genel dogruluk raporu uretir. label_metrics.py'nin
modul docstring'ine bakin (Mode 1: raw exact-match, Mode 2: RapidFuzz-
normalized canonical match).

ocr_runner_board.run_raw_vitals_per_second() ile AYNI {time_s: raw_vitals}
sozlugunu benchmark_board.py ile paylasir (bkz. o dosyanin modul docstring'i) -
ornekleme mantigi (hangi kare hangi saniyeyi temsil eder) ikisi arasinda
asla kaymaz.

Usage:
    python label_benchmark_board.py --engine onnx \
        --det-model ./onnx_out/det.onnx --rec-model ./onnx_out/rec.onnx \
        --char-dict ./latin_dict.txt
    python3 label_benchmark_board.py --engine board \
        --det-model ./det.rknn --rec-model ./rec.rknn --char-dict ./latin_dict.txt
"""
import argparse
import os
import sys
import warnings

warnings.filterwarnings("ignore")

_PIPELINE_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _PIPELINE_ROOT)  # infer_hsv_onnx_video.py lives here
sys.path.insert(0, os.path.join(_PIPELINE_ROOT, "core"))  # engines.py/etc. live here
sys.path.insert(0, os.path.join(_PIPELINE_ROOT, "benchmark", "metrics"))  # compare_utils.py/label_metrics.py live here

from compare_utils import load_ground_truth
from engines import build_engine
from infer_hsv_onnx_video import MIN_CONFIDENCE_DEFAULT, REC_BATCH_SIZE, load_char_dict
from label_metrics import canonical_verdict, compare_labels, print_summary, raw_verdict, write_report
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
    parser.add_argument("--raw-report", default=os.path.join(here, "label_report_raw_board.csv"))
    parser.add_argument("--canonical-report", default=os.path.join(here, "label_report_canonical_board.csv"))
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
        raw_predictions = run_raw_vitals_per_second(
            args.video, engine, char_dict, args.min_confidence,
            screen_tracking_enabled=not args.no_screen_tracking,
        )
    finally:
        engine.close()

    raw_rows, raw_fields, raw_overall = compare_labels(ground_truth, raw_predictions, raw_verdict)
    print_summary("Mode 1: Raw OCR Label Accuracy", raw_fields, raw_overall, show_unknown=False)
    write_report(raw_rows, args.raw_report)
    print(f"Detayli rapor yazildi: {args.raw_report}")

    canon_rows, canon_fields, canon_overall = compare_labels(ground_truth, raw_predictions, canonical_verdict)
    print_summary("Mode 2: Canonical Label Accuracy", canon_fields, canon_overall, show_unknown=True)
    write_report(canon_rows, args.canonical_report)
    print(f"Detayli rapor yazildi: {args.canonical_report}")


if __name__ == "__main__":
    main()
