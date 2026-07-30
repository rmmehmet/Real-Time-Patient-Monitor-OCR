# -*- coding: utf-8 -*-
"""
label_benchmark.py
===================
Faz A label-only benchmark (raw + canonical modes) - see
pc_pipeline/benchmark/label_metrics.py's module docstring for the full
methodology; only ocr_runner.py's internals differ here.
"""
import argparse
import os
import warnings

warnings.filterwarnings("ignore")

from gt_loader import load_ground_truth
from ocr_runner import run_ocr_labels_per_second
from label_metrics import compare_labels, canonical_verdict, print_summary, raw_verdict, write_report
from value_metrics import VITAL_FIELDS


def parse_args() -> argparse.Namespace:
    here = os.path.dirname(os.path.abspath(__file__))
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--video", default=os.path.join(here, "..", "..", "media", "MH Vitals.mp4"))
    parser.add_argument("--ground-truth", default=os.path.join(here, "ground_truth_manual.csv"))
    parser.add_argument("--report-raw", default=os.path.join(here, "label_report_raw.csv"))
    parser.add_argument("--report-canonical", default=os.path.join(here, "label_report_canonical.csv"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ground_truth = load_ground_truth(args.ground_truth)
    raw_predictions = run_ocr_labels_per_second(args.video)

    raw_rows, raw_metrics, raw_overall = compare_labels(ground_truth, raw_predictions, raw_verdict, VITAL_FIELDS)
    print_summary("RAW (exact string match)", raw_metrics, raw_overall, show_unknown=False)
    write_report(raw_rows, args.report_raw)

    canon_rows, canon_metrics, canon_overall = compare_labels(ground_truth, raw_predictions, canonical_verdict, VITAL_FIELDS)
    print_summary("CANONICAL (RapidFuzz >= 80)", canon_metrics, canon_overall, show_unknown=True)
    write_report(canon_rows, args.report_canonical)

    print(f"\nRaporlar yazildi: {args.report_raw}, {args.report_canonical}")


if __name__ == "__main__":
    main()
