# -*- coding: utf-8 -*-
"""
compare_baseline_vs_tracking.py
================================
Compares the always-full-detect baseline (value_report.csv,
label_report_raw.csv, label_report_canonical.csv, perf_report.csv,
perf_summary.csv - the reports already committed, from before the OCR-based
screen change detection feature existed) against a screen-tracking-enabled
run (the *_tracking.csv counterparts - see value_benchmark.py/
label_benchmark.py/perf_benchmark.py's --no-screen-tracking flag and
ocr_runner.py's screen_tracking_enabled param) and renders one seaborn-styled
PNG with per-vital accuracy (value + canonical label) and overall throughput
(FPS) side by side, baseline vs tracking.

Does NOT re-run anything: purely re-aggregates the report CSVs already on
disk, reusing visualize_results.py's value_summary()/label_summary() and
perf_visualize.py's load_perf_data() - the exact same aggregation logic the
individual dashboards use, so the numbers here are guaranteed consistent
with full_benchmark_summary.png / full_benchmark_summary_tracking.png.

Usage:
    python benchmark/compare_baseline_vs_tracking.py
    python benchmark/compare_baseline_vs_tracking.py --output benchmark/my_comparison.png

Output: benchmark/benchmark_comparison_baseline_vs_tracking.png
"""
import argparse
import os

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from perf_visualize import load_perf_data
from visualize_results import label_summary, value_summary

HERE = os.path.dirname(os.path.abspath(__file__))
sns.set_theme(style="whitegrid", font_scale=1.0)


def _accuracy_comparison_df(baseline_summary: pd.DataFrame, tracking_summary: pd.DataFrame) -> pd.DataFrame:
    """Long-form {Vital, Run, Accuracy} frame from two value_summary()/
    label_summary() outputs (same "Vital" index, both already including
    their own OVERALL row), for a grouped seaborn barplot."""
    baseline = baseline_summary[["Accuracy"]].reset_index().assign(Run="Baseline")
    tracking = tracking_summary[["Accuracy"]].reset_index().assign(Run="Tracking")
    return pd.concat([baseline, tracking], ignore_index=True)


def _draw_accuracy_panel(fig, gs_slice, baseline_summary: pd.DataFrame, tracking_summary: pd.DataFrame, title: str) -> None:
    df = _accuracy_comparison_df(baseline_summary, tracking_summary)
    ax = fig.add_subplot(gs_slice)
    sns.barplot(
        data=df, y="Vital", x="Accuracy", hue="Run",
        palette={"Baseline": "#4C72B0", "Tracking": "#55A868"}, ax=ax,
    )
    ax.set_xlim(0, 100)
    ax.set_xlabel("Accuracy (%)")
    ax.set_ylabel("")
    ax.set_title(title, fontsize=11)
    # Every row has both bars running most of the way to 100, so there's no
    # empty corner inside the axes for an auto-placed legend - anchor it
    # outside the plot instead (main() reserves the right margin for this).
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), framealpha=0.9)
    for container in ax.containers:
        ax.bar_label(container, fmt="%.1f", fontsize=8, padding=2)


def _draw_perf_panel(fig, gs_slice, baseline_row, tracking_row) -> None:
    df = pd.DataFrame([
        {"Run": "Baseline", "Metric": "Overall FPS", "Value": baseline_row["overall_fps"]},
        {"Run": "Tracking", "Metric": "Overall FPS", "Value": tracking_row["overall_fps"]},
        {"Run": "Baseline", "Metric": "Producer Frame Total (ms)", "Value": baseline_row["producer_frame_total_avg_ms"]},
        {"Run": "Tracking", "Metric": "Producer Frame Total (ms)", "Value": tracking_row["producer_frame_total_avg_ms"]},
        {"Run": "Baseline", "Metric": "Consumer Frame Total (ms)", "Value": baseline_row["consumer_frame_total_avg_ms"]},
        {"Run": "Tracking", "Metric": "Consumer Frame Total (ms)", "Value": tracking_row["consumer_frame_total_avg_ms"]},
    ])
    ax = fig.add_subplot(gs_slice)
    sns.barplot(
        data=df, y="Metric", x="Value", hue="Run",
        palette={"Baseline": "#4C72B0", "Tracking": "#55A868"}, ax=ax,
    )
    ax.set_xlabel("")
    ax.set_ylabel("")
    speedup = tracking_row["overall_fps"] / baseline_row["overall_fps"] if baseline_row["overall_fps"] else 0.0
    ax.set_title(
        f"Throughput - Baseline vs Tracking (Tracking is {speedup:.2f}x the baseline FPS)",
        fontsize=11,
    )
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), framealpha=0.9)
    for container in ax.containers:
        ax.bar_label(container, fmt="%.1f", fontsize=8, padding=2)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--baseline-value-report", default=os.path.join(HERE, "value_report.csv"))
    parser.add_argument("--baseline-label-canonical-report", default=os.path.join(HERE, "label_report_canonical.csv"))
    parser.add_argument("--baseline-perf-report", default=os.path.join(HERE, "perf_report.csv"))
    parser.add_argument("--baseline-perf-summary", default=os.path.join(HERE, "perf_summary.csv"))
    parser.add_argument("--tracking-value-report", default=os.path.join(HERE, "value_report_tracking.csv"))
    parser.add_argument("--tracking-label-canonical-report", default=os.path.join(HERE, "label_report_canonical_tracking.csv"))
    parser.add_argument("--tracking-perf-report", default=os.path.join(HERE, "perf_report_tracking.csv"))
    parser.add_argument("--tracking-perf-summary", default=os.path.join(HERE, "perf_summary_tracking.csv"))
    parser.add_argument("--ground-truth", default=os.path.join(HERE, "ground_truth_manual.csv"))
    parser.add_argument("--output", default=os.path.join(HERE, "benchmark_comparison_baseline_vs_tracking.png"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    baseline_value = value_summary(args.baseline_value_report, args.ground_truth)
    tracking_value = value_summary(args.tracking_value_report, args.ground_truth)

    baseline_label = label_summary(args.baseline_label_canonical_report, has_unknown=True)
    tracking_label = label_summary(args.tracking_label_canonical_report, has_unknown=True)

    _stage_df_baseline, baseline_perf_row = load_perf_data(args.baseline_perf_report, args.baseline_perf_summary)
    _stage_df_tracking, tracking_perf_row = load_perf_data(args.tracking_perf_report, args.tracking_perf_summary)

    fig = plt.figure(figsize=(9, 11))
    gs = fig.add_gridspec(3, 1, height_ratios=[len(baseline_value), len(baseline_label), 3], hspace=0.6)

    _draw_accuracy_panel(fig, gs[0], baseline_value, tracking_value, "Value Accuracy - Baseline vs Tracking")
    _draw_accuracy_panel(fig, gs[1], baseline_label, tracking_label, "Canonical Label Accuracy - Baseline vs Tracking")
    _draw_perf_panel(fig, gs[2], baseline_perf_row, tracking_perf_row)

    fig.suptitle("Screen Tracking vs Baseline - Benchmark Comparison", fontsize=15, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    # tight_layout() doesn't know about the legends anchored outside the axes
    # (bbox_to_anchor=(1.01, ...)) or the perf panel's longer y tick labels
    # ("Producer Frame Total (ms)") - set both margins explicitly afterward,
    # same fix full_benchmark_summary.py already applies for its own
    # tight_layout limitations with mixed axes.
    fig.subplots_adjust(left=0.24, right=0.8)

    fig.savefig(args.output, dpi=150)
    plt.close(fig)
    print(f"Yazildi: {args.output}")


if __name__ == "__main__":
    main()
