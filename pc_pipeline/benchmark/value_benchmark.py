# -*- coding: utf-8 -*-
"""
value_benchmark.py
===================
Benchmarks ONLY the extracted VALUES the OCR pipeline produces (NBP, Pulse,
awRR, etCO2, SpO2, HR, Tperi) against a manually-verified, per-second ground
truth CSV (see benchmark/ground_truth_manual.csv - built by visually reading
media/MH Vitals.mp4 frame by frame, not by trusting the OCR itself).

Label benchmarking (whether the recognized LABEL text itself, e.g. "HR" vs
"IR", matches) is intentionally out of scope here - dict keys coming out of
the pipeline are already normalized label text, so this script only ever
compares values. See value_metrics.py's module docstring for where label
benchmarking would hook in later without needing to change this file.

Pipeline:
    gt_loader.load_ground_truth()   -> {time_s: {field: value_or_None}}
    ocr_runner.run_ocr_per_second() -> {time_s: {field: value_or_""}}
    value_metrics.compare_all()     -> per-cell rows + per-field + overall metrics
    value_metrics.print_summary() / write_report()

Usage:
    python benchmark/value_benchmark.py
    python benchmark/value_benchmark.py --video "media/MH Vitals.mp4" \
        --ground-truth benchmark/ground_truth_manual.csv --report benchmark/value_report.csv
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
    parser.add_argument("--video", default=os.path.join(here, "..", "media", "MH Vitals.mp4"))
    parser.add_argument("--ground-truth", default=os.path.join(here, "ground_truth_manual.csv"))
    parser.add_argument("--report", default=os.path.join(here, "value_report.csv"))
    parser.add_argument(
        "--no-screen-tracking", action="store_true",
        help="Disable OCR-based screen change detection (measures the always-full-detect baseline)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    ground_truth = load_ground_truth(args.ground_truth)
    predictions = run_ocr_per_second(
        args.video, VITAL_FIELDS, screen_tracking_enabled=not args.no_screen_tracking
    )

    rows, field_metrics, overall = compare_all(ground_truth, predictions, VITAL_FIELDS)

    print_summary(field_metrics, overall)
    write_report(rows, args.report)
    print(f"\nDetayli rapor yazildi: {args.report}")


if __name__ == "__main__":
    main()
