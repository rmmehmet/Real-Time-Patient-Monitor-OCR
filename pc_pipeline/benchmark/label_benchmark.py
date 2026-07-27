# -*- coding: utf-8 -*-
"""
label_benchmark.py
===================
Benchmarks the OCR pipeline's recognized LABEL text (not the values -
see value_benchmark.py for that) against the same per-second ground truth
CSV (benchmark/ground_truth_manual.csv). Ground truth's own non-time
columns (NBP, Pulse, awRR, etCO2, SpO2, HR, Tperi) only tell us WHEN a
label should have been visible that second - the expected label text is
just that column's name.

Runs two independent evaluation modes (see label_metrics.py's module
docstring for the full rationale):
    Mode 1 - Raw accuracy:       exact string match, no normalization.
    Mode 2 - Canonical accuracy: RapidFuzz-normalized to the closest of the
                                  7 valid vital names (>=80 similarity),
                                  else "Unknown".

Usage:
    python benchmark/label_benchmark.py
    python benchmark/label_benchmark.py --video "media/MH Vitals.mp4" \
        --ground-truth benchmark/ground_truth_manual.csv \
        --raw-report benchmark/label_report_raw.csv \
        --canonical-report benchmark/label_report_canonical.csv
"""
import argparse
import os
import warnings

warnings.filterwarnings("ignore")

from gt_loader import load_ground_truth
from label_metrics import canonical_verdict, compare_labels, print_summary, raw_verdict, write_report
from ocr_runner import run_ocr_labels_per_second
from value_metrics import VITAL_FIELDS


def parse_args() -> argparse.Namespace:
    here = os.path.dirname(os.path.abspath(__file__))
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--video", default=os.path.join(here, "..", "media", "MH Vitals.mp4"))
    parser.add_argument("--ground-truth", default=os.path.join(here, "ground_truth_manual.csv"))
    parser.add_argument("--raw-report", default=os.path.join(here, "label_report_raw.csv"))
    parser.add_argument("--canonical-report", default=os.path.join(here, "label_report_canonical.csv"))
    parser.add_argument(
        "--no-screen-tracking", action="store_true",
        help="Disable OCR-based screen change detection (measures the always-full-detect baseline)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    ground_truth = load_ground_truth(args.ground_truth)
    raw_predictions = run_ocr_labels_per_second(args.video, screen_tracking_enabled=not args.no_screen_tracking)

    raw_rows, raw_fields, raw_overall = compare_labels(ground_truth, raw_predictions, raw_verdict, VITAL_FIELDS)
    print_summary("Mode 1: Raw OCR Label Accuracy", raw_fields, raw_overall, show_unknown=False)
    write_report(raw_rows, args.raw_report)
    print(f"Detayli rapor yazildi: {args.raw_report}")

    canon_rows, canon_fields, canon_overall = compare_labels(ground_truth, raw_predictions, canonical_verdict, VITAL_FIELDS)
    print_summary("Mode 2: Canonical Label Accuracy", canon_fields, canon_overall, show_unknown=True)
    write_report(canon_rows, args.canonical_report)
    print(f"Detayli rapor yazildi: {args.canonical_report}")


if __name__ == "__main__":
    main()
