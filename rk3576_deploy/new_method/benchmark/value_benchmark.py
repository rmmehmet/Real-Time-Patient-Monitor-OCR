# -*- coding: utf-8 -*-
"""
value_benchmark.py
===================
RK3576/NPU port of ../../new_method/benchmark/value_benchmark.py - same
ground truth CSV, same metrics module, same seek-vs-sequential sampling
split (--tracking) - only ocr_runner.py's internals differ (RKNN engine
instead of PaddleOCR, see its own docstring). Cannot be run on this
machine - needs `--engine rknn-sim` (WSL + rknn-toolkit2) or `--engine
board` on the actual RK3576 device (per rk3576_deploy/README.md).
"""
import argparse
import os
import warnings

warnings.filterwarnings("ignore")

from gt_loader import load_ground_truth
from ocr_runner import run_ocr_per_second, run_ocr_per_second_tracking
from value_metrics import VITAL_FIELDS, compare_all, print_summary, write_report


def parse_args() -> argparse.Namespace:
    here = os.path.dirname(os.path.abspath(__file__))
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--video", default=os.path.join(here, "..", "..", "MH Vitals.mp4"))
    parser.add_argument("--ground-truth", default=os.path.join(here, "ground_truth_manual.csv"))
    parser.add_argument(
        "--tracking", action="store_true",
        help="Faz B: measure the screen-tracking pipeline (sequential decode) instead of the Faz A always-full-detect baseline",
    )
    parser.add_argument("--report", default=None, help="Defaults to value_report.csv, or value_report_tracking.csv with --tracking")
    parser.add_argument("--engine", choices=["onnx", "rknn-sim", "board"], default="board")
    parser.add_argument("--det-model", default=None, help="Defaults to rk3576_deploy/models/det_pp_en.rknn")
    parser.add_argument("--rec-model", default=None, help="Defaults to rk3576_deploy/models/rec_pp_en.rknn")
    parser.add_argument("--char-dict", default=None, help="Defaults to rk3576_deploy/models/en_dict.txt")
    parser.add_argument("--core", choices=["auto", "0", "1", "2", "0_1", "0_1_2", "all"], default="auto")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    here = os.path.dirname(os.path.abspath(__file__))
    report_path = args.report or os.path.join(here, "value_report_tracking.csv" if args.tracking else "value_report.csv")

    ground_truth = load_ground_truth(args.ground_truth)
    engine_kwargs = dict(
        engine_name=args.engine, det_model=args.det_model, rec_model=args.rec_model,
        char_dict=args.char_dict, core=args.core,
    )
    run_fn = run_ocr_per_second_tracking if args.tracking else run_ocr_per_second
    predictions = run_fn(args.video, VITAL_FIELDS, **engine_kwargs)
    rows, field_metrics, overall = compare_all(ground_truth, predictions, VITAL_FIELDS)
    print_summary(field_metrics, overall)
    write_report(rows, report_path)
    print(f"\nDetayli rapor yazildi: {report_path}")


if __name__ == "__main__":
    main()
