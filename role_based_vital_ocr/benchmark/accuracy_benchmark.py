# -*- coding: utf-8 -*-
"""
accuracy_benchmark.py
======================
Merge of the former value_benchmark.py + label_benchmark.py - both ran the
exact same shape (load ground truth -> run OCR over the video once -> score
-> print + write report), just scoring a different half of the OCR output
(the recognized VALUE vs the recognized LABEL text), so they're one script
with a --mode flag instead of two near-identical ones.

Faz A/B benchmark: same ground truth CSV (benchmark/ground_truth_manual.csv),
same metrics modules as the original pc_pipeline/ (now hsv_color_pipeline/)
project - only ocr_runner.py's internals differ (--tracking selects Faz B's
screen-tracking pipeline / sequential decode instead of Faz A's
always-full-detect baseline).

  --mode value  - does the recognized VALUE match ground truth exactly?
                  (value_metrics.compare_all) -> value_report.csv
  --mode label  - does the recognized vital LABEL match, regardless of the
                  number (label_metrics.compare_labels)? Two independent
                  sub-modes, both always run: RAW (exact string match) ->
                  label_report_raw.csv; CANONICAL (RapidFuzz-normalized to
                  the closest of the 7 valid vital names, >=80 similarity,
                  else "Unknown") -> label_report_canonical.csv
  --mode both   - runs both (default) - OCR only runs ONCE per mode selected,
                  same as running the two original scripts back to back.

Usage:
    python benchmark/accuracy_benchmark.py
    python benchmark/accuracy_benchmark.py --mode value --tracking
    python benchmark/accuracy_benchmark.py --mode label \
        --video "../../media/MH Vitals.mp4" --ground-truth benchmark/ground_truth_manual.csv
"""
import argparse
import os
import sys
import warnings

warnings.filterwarnings("ignore")

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "metrics"))

from gt_loader import load_ground_truth
# ocr_runner must be imported before label_metrics/value_metrics: it's the
# one that bootstraps sys.path with the project root + core/ + core/
# role_classifier/ (see its own module docstring) that label_metrics.py's
# `from canonical_labels import ...` needs to resolve.
from ocr_runner import (
    run_ocr_labels_per_second, run_ocr_labels_per_second_tracking,
    run_ocr_per_second, run_ocr_per_second_tracking,
)
from label_metrics import canonical_verdict, compare_labels, print_summary as print_label_summary, raw_verdict, write_report as write_label_report
from value_metrics import VITAL_FIELDS, compare_all, print_summary as print_value_summary, write_report as write_value_report

HERE = os.path.dirname(os.path.abspath(__file__))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mode", choices=["value", "label", "both"], default="both")
    parser.add_argument("--video", default=os.path.join(HERE, "..", "..", "media", "MH Vitals.mp4"))
    parser.add_argument("--ground-truth", default=os.path.join(HERE, "ground_truth_manual.csv"))
    parser.add_argument(
        "--tracking", action="store_true",
        help="Faz B: measure the screen-tracking pipeline (sequential decode) instead of the Faz A always-full-detect baseline",
    )
    parser.add_argument("--report", default=None, help="--mode value's report path (defaults to value_report[_tracking].csv)")
    parser.add_argument("--report-raw", default=None, help="--mode label's RAW report path (defaults to label_report_raw[_tracking].csv)")
    parser.add_argument("--report-canonical", default=None, help="--mode label's CANONICAL report path (defaults to label_report_canonical[_tracking].csv)")
    return parser.parse_args()


def run_value(args) -> None:
    report_path = args.report or os.path.join(HERE, "value_report_tracking.csv" if args.tracking else "value_report.csv")

    ground_truth = load_ground_truth(args.ground_truth)
    predictions = (run_ocr_per_second_tracking if args.tracking else run_ocr_per_second)(args.video, VITAL_FIELDS)
    rows, field_metrics, overall = compare_all(ground_truth, predictions, VITAL_FIELDS)
    print_value_summary(field_metrics, overall)
    write_value_report(rows, report_path)
    print(f"\nDetayli rapor yazildi: {report_path}")


def run_label(args) -> None:
    suffix = "_tracking.csv" if args.tracking else ".csv"
    report_raw = args.report_raw or os.path.join(HERE, f"label_report_raw{suffix}")
    report_canonical = args.report_canonical or os.path.join(HERE, f"label_report_canonical{suffix}")

    ground_truth = load_ground_truth(args.ground_truth)
    raw_predictions = (run_ocr_labels_per_second_tracking if args.tracking else run_ocr_labels_per_second)(args.video)

    raw_rows, raw_metrics, raw_overall = compare_labels(ground_truth, raw_predictions, raw_verdict, VITAL_FIELDS)
    print_label_summary("RAW (exact string match)", raw_metrics, raw_overall, show_unknown=False)
    write_label_report(raw_rows, report_raw)

    canon_rows, canon_metrics, canon_overall = compare_labels(ground_truth, raw_predictions, canonical_verdict, VITAL_FIELDS)
    print_label_summary("CANONICAL (RapidFuzz >= 80)", canon_metrics, canon_overall, show_unknown=True)
    write_label_report(canon_rows, report_canonical)

    print(f"\nRaporlar yazildi: {report_raw}, {report_canonical}")


def main() -> None:
    args = parse_args()
    if args.mode in ("value", "both"):
        run_value(args)
    if args.mode in ("label", "both"):
        run_label(args)


if __name__ == "__main__":
    main()
