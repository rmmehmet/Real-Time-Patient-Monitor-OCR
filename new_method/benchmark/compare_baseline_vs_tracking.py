# -*- coding: utf-8 -*-
"""
compare_baseline_vs_tracking.py
================================
Renders one PNG comparing perf_benchmark.py's baseline vs tracking FPS
(perf_summary.csv / perf_summary_tracking.csv). Does NOT re-run anything -
purely reads the two CSVs already on disk.

Accuracy (value/label) comparison is deliberately NOT included here yet:
value_benchmark.py/label_benchmark.py's ocr_runner.py seeks to each
second's nearest frame independently (see its own docstring for why -
correct for measuring the always-full-detect baseline, but screen
tracking's cross-frame state needs real sequential decoding to mean
anything). A tracking-mode accuracy benchmark would need its own
sequential-decode ocr_runner variant - noted as a follow-up, not built
here rather than measuring something misleading.

Usage:
    python compare_baseline_vs_tracking.py
"""
import argparse
import csv
import os

import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))


def _read_summary(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return next(csv.DictReader(f))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--baseline-summary", default=os.path.join(HERE, "perf_summary.csv"))
    parser.add_argument("--tracking-summary", default=os.path.join(HERE, "perf_summary_tracking.csv"))
    parser.add_argument("--output", default=os.path.join(HERE, "benchmark_comparison_baseline_vs_tracking.png"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    baseline = _read_summary(args.baseline_summary)
    tracking = _read_summary(args.tracking_summary)

    baseline_fps = float(baseline["overall_fps"])
    tracking_fps = float(tracking["overall_fps"])
    speedup = tracking_fps / baseline_fps if baseline_fps else 0.0

    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(["Baseline\n(full-detect)", "Tracking"], [baseline_fps, tracking_fps], color=["#4C72B0", "#55A868"])
    ax.set_ylabel("FPS")
    ax.set_title(f"Screen Tracking vs Baseline\n(Tracking is {speedup:.2f}x the baseline FPS)")
    ax.bar_label(bars, fmt="%.2f")
    fig.tight_layout()
    fig.savefig(args.output, dpi=150)
    plt.close(fig)

    print(f"Baseline FPS : {baseline_fps:.2f} ({baseline['frames_processed']} kare, {baseline['elapsed_s']}s)")
    print(f"Tracking FPS : {tracking_fps:.2f} ({tracking['frames_processed']} kare, {tracking['elapsed_s']}s)")
    print(f"Speedup      : {speedup:.2f}x")
    print(f"\nYazildi: {args.output}")


if __name__ == "__main__":
    main()
