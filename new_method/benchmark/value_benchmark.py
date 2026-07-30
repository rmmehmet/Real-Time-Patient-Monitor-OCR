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
from ocr_runner import run_ocr_per_second
from value_metrics import VITAL_FIELDS, compare_all, print_summary, write_report


def parse_args() -> argparse.Namespace:
    here = os.path.dirname(os.path.abspath(__file__))
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--video", default=os.path.join(here, "..", "..", "media", "MH Vitals.mp4"))
    parser.add_argument("--ground-truth", default=os.path.join(here, "ground_truth_manual.csv"))
    parser.add_argument("--report", default=os.path.join(here, "value_report.csv"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ground_truth = load_ground_truth(args.ground_truth)
    predictions = run_ocr_per_second(args.video, VITAL_FIELDS)
    rows, field_metrics, overall = compare_all(ground_truth, predictions, VITAL_FIELDS)
    print_summary(field_metrics, overall)
    write_report(rows, args.report)
    print(f"\nDetayli rapor yazildi: {args.report}")


if __name__ == "__main__":
    main()
