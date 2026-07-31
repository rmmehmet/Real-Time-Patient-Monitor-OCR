# -*- coding: utf-8 -*-
"""
label_benchmark.py
===================
RK3576/NPU port of ../../new_method/benchmark/label_benchmark.py (raw +
canonical modes) - only ocr_runner.py's internals differ (RKNN engine
instead of PaddleOCR, see its own docstring). Cannot be run on this
machine - needs `--engine rknn-sim` (WSL + rknn-toolkit2) or `--engine
board` on the actual RK3576 device (per rk3576_deploy/README.md).
"""
import argparse
import os
import warnings

warnings.filterwarnings("ignore")

from gt_loader import load_ground_truth
from ocr_runner import run_ocr_labels_per_second, run_ocr_labels_per_second_tracking
from label_metrics import compare_labels, canonical_verdict, print_summary, raw_verdict, write_report
from value_metrics import VITAL_FIELDS


def parse_args() -> argparse.Namespace:
    here = os.path.dirname(os.path.abspath(__file__))
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--video", default=os.path.join(here, "..", "..", "MH Vitals.mp4"))
    parser.add_argument("--ground-truth", default=os.path.join(here, "ground_truth_manual.csv"))
    parser.add_argument(
        "--tracking", action="store_true",
        help="Faz B: measure the screen-tracking pipeline (sequential decode) instead of the Faz A always-full-detect baseline",
    )
    parser.add_argument("--report-raw", default=None, help="Defaults to label_report_raw.csv, or _tracking.csv with --tracking")
    parser.add_argument("--report-canonical", default=None, help="Defaults to label_report_canonical.csv, or _tracking.csv with --tracking")
    parser.add_argument("--engine", choices=["onnx", "rknn-sim", "board"], default="board")
    parser.add_argument("--det-model", default=None, help="Defaults to rk3576_deploy/models/det_pp_en.rknn")
    parser.add_argument("--rec-model", default=None, help="Defaults to rk3576_deploy/models/rec_pp_en.rknn")
    parser.add_argument("--char-dict", default=None, help="Defaults to rk3576_deploy/models/en_dict.txt")
    parser.add_argument("--core", choices=["auto", "0", "1", "2", "0_1", "0_1_2", "all"], default="auto")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    here = os.path.dirname(os.path.abspath(__file__))
    suffix = "_tracking.csv" if args.tracking else ".csv"
    report_raw = args.report_raw or os.path.join(here, f"label_report_raw{suffix}")
    report_canonical = args.report_canonical or os.path.join(here, f"label_report_canonical{suffix}")

    ground_truth = load_ground_truth(args.ground_truth)
    engine_kwargs = dict(
        engine_name=args.engine, det_model=args.det_model, rec_model=args.rec_model,
        char_dict=args.char_dict, core=args.core,
    )
    run_fn = run_ocr_labels_per_second_tracking if args.tracking else run_ocr_labels_per_second
    raw_predictions = run_fn(args.video, **engine_kwargs)

    raw_rows, raw_metrics, raw_overall = compare_labels(ground_truth, raw_predictions, raw_verdict, VITAL_FIELDS)
    print_summary("RAW (exact string match)", raw_metrics, raw_overall, show_unknown=False)
    write_report(raw_rows, report_raw)

    canon_rows, canon_metrics, canon_overall = compare_labels(ground_truth, raw_predictions, canonical_verdict, VITAL_FIELDS)
    print_summary("CANONICAL (RapidFuzz >= 80)", canon_metrics, canon_overall, show_unknown=True)
    write_report(canon_rows, report_canonical)

    print(f"\nRaporlar yazildi: {report_raw}, {report_canonical}")


if __name__ == "__main__":
    main()
