# -*- coding: utf-8 -*-
"""
accuracy_benchmark.py
======================
Merge of the former value_benchmark.py + label_benchmark.py - both ran the
exact same shape (load ground truth -> run OCR over the video once -> score
-> print + write report), just scoring a different half of the OCR output
(the recognized VALUE vs the recognized LABEL text), so they're one script
with a --mode flag instead of two near-identical ones.

Benchmarks the OCR pipeline against a manually-verified, per-second ground
truth CSV (see benchmark/ground_truth_manual.csv - built by visually reading
media/MH Vitals.mp4 frame by frame, not by trusting the OCR itself):

  --mode value  - does backend.last_vitals[field] match ground truth exactly?
                  (value_metrics.compare_all) -> value_report.csv
  --mode label  - does the recognized vital *name* match, regardless of the
                  number (label_metrics.compare_labels)? Two independent
                  sub-modes, both always run: Mode 1 (raw, exact string
                  match) -> label_report_raw.csv; Mode 2 (canonical,
                  RapidFuzz-normalized to the closest of the 7 valid vital
                  names, >=80 similarity, else "Unknown") -> label_report_canonical.csv
  --mode both   - runs both (default) - OCR only runs ONCE per mode selected,
                  same as running the two original scripts back to back.

Usage:
    python benchmark/accuracy_benchmark.py
    python benchmark/accuracy_benchmark.py --mode value --no-screen-tracking
    python benchmark/accuracy_benchmark.py --mode label \
        --video "media/MH Vitals.mp4" --ground-truth benchmark/ground_truth_manual.csv
"""
import argparse
import os
import sys
import warnings

warnings.filterwarnings("ignore")

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "metrics"))

from gt_loader import load_ground_truth
from label_metrics import canonical_verdict, compare_labels, print_summary as print_label_summary, raw_verdict, write_report as write_label_report
from ocr_runner import run_ocr_labels_per_second, run_ocr_per_second
from value_metrics import VITAL_FIELDS, compare_all, print_summary as print_value_summary, write_report as write_value_report

HERE = os.path.dirname(os.path.abspath(__file__))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mode", choices=["value", "label", "both"], default="both")
    parser.add_argument("--video", default=os.path.join(HERE, "..", "media", "MH Vitals.mp4"))
    parser.add_argument("--ground-truth", default=os.path.join(HERE, "ground_truth_manual.csv"))
    parser.add_argument("--report", default=os.path.join(HERE, "value_report.csv"), help="--mode value's report path")
    parser.add_argument("--raw-report", default=os.path.join(HERE, "label_report_raw.csv"), help="--mode label's Mode 1 report path")
    parser.add_argument("--canonical-report", default=os.path.join(HERE, "label_report_canonical.csv"), help="--mode label's Mode 2 report path")
    parser.add_argument(
        "--no-screen-tracking", action="store_true",
        help="Disable OCR-based screen change detection (measures the always-full-detect baseline)",
    )
    return parser.parse_args()


def run_value(args) -> None:
    ground_truth = load_ground_truth(args.ground_truth)
    predictions = run_ocr_per_second(
        args.video, VITAL_FIELDS, screen_tracking_enabled=not args.no_screen_tracking
    )
    rows, field_metrics, overall = compare_all(ground_truth, predictions, VITAL_FIELDS)
    print_value_summary(field_metrics, overall)
    write_value_report(rows, args.report)
    print(f"\nDetayli rapor yazildi: {args.report}")


def run_label(args) -> None:
    ground_truth = load_ground_truth(args.ground_truth)
    raw_predictions = run_ocr_labels_per_second(args.video, screen_tracking_enabled=not args.no_screen_tracking)

    raw_rows, raw_fields, raw_overall = compare_labels(ground_truth, raw_predictions, raw_verdict, VITAL_FIELDS)
    print_label_summary("Mode 1: Raw OCR Label Accuracy", raw_fields, raw_overall, show_unknown=False)
    write_label_report(raw_rows, args.raw_report)
    print(f"Detayli rapor yazildi: {args.raw_report}")

    canon_rows, canon_fields, canon_overall = compare_labels(ground_truth, raw_predictions, canonical_verdict, VITAL_FIELDS)
    print_label_summary("Mode 2: Canonical Label Accuracy", canon_fields, canon_overall, show_unknown=True)
    write_label_report(canon_rows, args.canonical_report)
    print(f"Detayli rapor yazildi: {args.canonical_report}")


def main() -> None:
    args = parse_args()
    if args.mode in ("value", "both"):
        run_value(args)
    if args.mode in ("label", "both"):
        run_label(args)


if __name__ == "__main__":
    main()
