# -*- coding: utf-8 -*-
"""
value_benchmark.py
===================
Faz A value-only benchmark: same ground truth CSV, same metrics module as
the original pc_pipeline/ project - only ocr_runner.py's internals differ
(no screen tracking in Faz A).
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
    parser.add_argument("--video", default=os.path.join(here, "..", "..", "media", "MH Vitals.mp4"))
    parser.add_argument("--ground-truth", default=os.path.join(here, "ground_truth_manual.csv"))
    parser.add_argument(
        "--tracking", action="store_true",
        help="Faz B: measure the screen-tracking pipeline (sequential decode) instead of the Faz A always-full-detect baseline",
    )
    parser.add_argument("--report", default=None, help="Defaults to value_report.csv, or value_report_tracking.csv with --tracking")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    here = os.path.dirname(os.path.abspath(__file__))
    report_path = args.report or os.path.join(here, "value_report_tracking.csv" if args.tracking else "value_report.csv")

    ground_truth = load_ground_truth(args.ground_truth)
    predictions = (run_ocr_per_second_tracking if args.tracking else run_ocr_per_second)(args.video, VITAL_FIELDS)
    rows, field_metrics, overall = compare_all(ground_truth, predictions, VITAL_FIELDS)
    print_summary(field_metrics, overall)
    write_report(rows, report_path)
    print(f"\nDetayli rapor yazildi: {report_path}")


if __name__ == "__main__":
    main()
