# -*- coding: utf-8 -*-
"""
visualize.py
=============
Merge of visualize_results.py + perf_visualize.py + compare_baseline_vs_tracking.py
+ full_benchmark_summary.py - four scripts that were already just different
combinations of the SAME small set of reusable pieces (value_summary()/
label_summary()/draw_panel() for the three accuracy reports, load_perf_data()/
draw_perf_panel() for the perf report), each with its own tiny CLI. One file,
one CLI, --mode picks which dashboard(s) to render; the reusable functions
below are unchanged from the original four files (same names, same
signatures), so nothing about the actual plotting logic changed.

None of these modes re-run OCR/the benchmark - they only re-aggregate report
CSVs the accuracy_benchmark.py / perf_benchmark.py scripts already wrote. Run
those first (or again, if the pipeline changed) to refresh the CSVs before
re-running this script.

Modes (default: all):
  tables   - value_benchmark_table.png / label_raw_table.png /
             label_canonical_table.png / benchmark_summary.png
             (former visualize_results.py)
  perf     - perf_benchmark_table.png (former perf_visualize.py)
  compare  - benchmark_comparison_baseline_vs_tracking.png, baseline vs
             tracking accuracy + FPS side by side (former
             compare_baseline_vs_tracking.py)
  full     - full_benchmark_summary.png, one dashboard combining all three
             accuracy reports + the perf report (former
             full_benchmark_summary.py)

Usage:
    python benchmark/visualize.py                    # renders everything
    python benchmark/visualize.py --mode tables
    python benchmark/visualize.py --mode compare --output benchmark/my_comparison.png
    python benchmark/visualize.py --mode full \
        --value-report benchmark/value_report_tracking.csv \
        --label-raw-report benchmark/label_report_raw_tracking.csv \
        --label-canonical-report benchmark/label_report_canonical_tracking.csv \
        --perf-report benchmark/perf_report_tracking.csv \
        --perf-summary benchmark/perf_summary_tracking.csv \
        --output benchmark/full_benchmark_summary_tracking.png \
        --title "OCR Full Benchmark Summary (Screen Tracking)"
"""
import argparse
import os
import sys

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "metrics"))

from gt_loader import load_ground_truth
from value_metrics import VITAL_FIELDS


# ============================================================
# Shared re-aggregation + drawing (former visualize_results.py)
# ============================================================

def value_summary(report_path: str, ground_truth_path: str) -> pd.DataFrame:
    """Re-aggregates value_report.csv into one row per vital (+ OVERALL).

    total_expected/correct/wrong/missed come straight from the report (every
    row in it is one of those three statuses, or "False Positive"). The
    false-positive rate's denominator - total cells where ground truth was
    empty - isn't itself in the report (a true-negative, both-empty cell is
    never written there, see value_metrics.compare_all), so it's recovered
    from the ground truth CSV directly: total_seconds - total_expected.
    """
    df = pd.read_csv(report_path)
    ground_truth = load_ground_truth(ground_truth_path)
    total_seconds = len(ground_truth)

    rows = []
    for field in VITAL_FIELDS:
        field_df = df[df["vital_name"] == field]
        correct = (field_df["status"] == "Correct").sum()
        wrong = (field_df["status"] == "Wrong").sum()
        missed = (field_df["status"] == "Missed").sum()
        false_positives = (field_df["status"] == "False Positive").sum()
        total_expected = correct + wrong + missed
        total_negatives = total_seconds - total_expected
        rows.append({
            "Vital": field,
            "Expected": total_expected,
            "Correct": correct,
            "Wrong": wrong,
            "Missed": missed,
            "FalsePos": false_positives,
            "Accuracy": 100 * correct / total_expected if total_expected else 0.0,
            "MissRate": 100 * missed / total_expected if total_expected else 0.0,
            "FPRate": 100 * false_positives / total_negatives if total_negatives else 0.0,
        })

    overall = {
        "Vital": "OVERALL",
        "Expected": sum(r["Expected"] for r in rows),
        "Correct": sum(r["Correct"] for r in rows),
        "Wrong": sum(r["Wrong"] for r in rows),
        "Missed": sum(r["Missed"] for r in rows),
        "FalsePos": sum(r["FalsePos"] for r in rows),
    }
    overall_negatives = total_seconds * len(VITAL_FIELDS) - overall["Expected"]
    overall["Accuracy"] = 100 * overall["Correct"] / overall["Expected"] if overall["Expected"] else 0.0
    overall["MissRate"] = 100 * overall["Missed"] / overall["Expected"] if overall["Expected"] else 0.0
    overall["FPRate"] = 100 * overall["FalsePos"] / overall_negatives if overall_negatives else 0.0
    rows.append(overall)

    return pd.DataFrame(rows).set_index("Vital")


def label_summary(report_path: str, has_unknown: bool) -> pd.DataFrame:
    """Re-aggregates a label report (raw or canonical) into one row per
    vital (+ OVERALL). Every row in these reports counts toward
    total_expected (see label_metrics.compare_labels - unlike the value
    report, there's no "both empty, ignored" case here)."""
    df = pd.read_csv(report_path)

    rows = []
    for field in VITAL_FIELDS:
        field_df = df[df["vital_name"] == field]
        correct = (field_df["status"] == "Correct").sum()
        wrong = (field_df["status"] == "Wrong").sum()
        missing = (field_df["status"] == "Missing").sum()
        unknown = (field_df["status"] == "Unknown").sum() if has_unknown else 0
        total_expected = len(field_df)
        row = {
            "Vital": field,
            "Expected": total_expected,
            "Correct": correct,
            "Wrong": wrong,
            "Missing": missing,
            "Accuracy": 100 * correct / total_expected if total_expected else 0.0,
        }
        if has_unknown:
            row["Unknown"] = unknown
        rows.append(row)

    overall = {
        "Vital": "OVERALL",
        "Expected": sum(r["Expected"] for r in rows),
        "Correct": sum(r["Correct"] for r in rows),
        "Wrong": sum(r["Wrong"] for r in rows),
        "Missing": sum(r["Missing"] for r in rows),
    }
    if has_unknown:
        overall["Unknown"] = sum(r["Unknown"] for r in rows)
    overall["Accuracy"] = 100 * overall["Correct"] / overall["Expected"] if overall["Expected"] else 0.0
    rows.append(overall)

    return pd.DataFrame(rows).set_index("Vital")


def _count_columns(summary: pd.DataFrame) -> list:
    return [c for c in summary.columns if not c.endswith("Rate") and c != "Accuracy"]


def _rate_columns(summary: pd.DataFrame) -> list:
    return [c for c in summary.columns if c.endswith("Rate") or c == "Accuracy"]


def draw_panel(fig, gs_slice, summary: pd.DataFrame, title: str) -> None:
    """Draws one benchmark's summary as two side-by-side heatmaps (counts
    in a neutral palette, rate/percentage columns in a red-green scale) onto
    the given subplot slice of `fig`."""
    count_cols = _count_columns(summary)
    rate_cols = _rate_columns(summary)

    inner = gs_slice.subgridspec(1, 2, width_ratios=[len(count_cols), len(rate_cols)], wspace=0.15)
    ax_counts = fig.add_subplot(inner[0])
    ax_rates = fig.add_subplot(inner[1])

    sns.heatmap(
        summary[count_cols], annot=True, fmt="d", cmap="Blues", cbar=False,
        linewidths=0.5, linecolor="white", ax=ax_counts,
    )
    ax_counts.set_ylabel("")
    ax_counts.set_title(f"{title} - counts", fontsize=10)
    ax_counts.tick_params(axis="y", rotation=0)

    sns.heatmap(
        summary[rate_cols], annot=True, fmt=".1f", cmap="RdYlGn", vmin=0, vmax=100, cbar=False,
        linewidths=0.5, linecolor="white", ax=ax_rates,
    )
    ax_rates.set_ylabel("")
    ax_rates.set_yticklabels([])
    ax_rates.set_title(f"{title} - rates (%)", fontsize=10)


def _save_single(summary: pd.DataFrame, title: str, out_path: str) -> None:
    fig = plt.figure(figsize=(9, 0.55 * len(summary) + 1.5))
    gs = fig.add_gridspec(1, 1)
    draw_panel(fig, gs[0], summary, title)
    fig.suptitle(title, fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Yazildi: {out_path}")


def run_tables(args) -> None:
    sns.set_theme(style="white", font_scale=1.0)
    value_df = value_summary(args.value_report, args.ground_truth)
    label_raw_df = label_summary(args.label_raw_report, has_unknown=False)
    label_canonical_df = label_summary(args.label_canonical_report, has_unknown=True)

    _save_single(value_df, "Value Benchmark", os.path.join(HERE, "value_benchmark_table.png"))
    _save_single(label_raw_df, "Mode 1: Raw OCR Label Accuracy", os.path.join(HERE, "label_raw_table.png"))
    _save_single(
        label_canonical_df, "Mode 2: Canonical Label Accuracy", os.path.join(HERE, "label_canonical_table.png")
    )

    fig = plt.figure(figsize=(9, 0.55 * (len(value_df) + len(label_raw_df) + len(label_canonical_df)) + 4))
    gs = fig.add_gridspec(3, 1, hspace=0.55)
    draw_panel(fig, gs[0], value_df, "Value Benchmark")
    draw_panel(fig, gs[1], label_raw_df, "Mode 1: Raw OCR Label Accuracy")
    draw_panel(fig, gs[2], label_canonical_df, "Mode 2: Canonical Label Accuracy")
    fig.suptitle("OCR Benchmark Summary", fontsize=15, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    combined_path = os.path.join(HERE, "benchmark_summary.png")
    fig.savefig(combined_path, dpi=150)
    plt.close(fig)
    print(f"Yazildi: {combined_path}")


# ============================================================
# Perf report loading + drawing (former perf_visualize.py)
# ============================================================

def _load_perf(report_path: str, summary_path: str):
    stage_df = pd.read_csv(report_path)
    summary_df = pd.read_csv(summary_path)
    return stage_df, summary_df.iloc[0]


def _perf_stats_line(summary_row) -> str:
    return (
        f"{summary_row['frames_processed']} frames, {summary_row['elapsed_s']:.1f}s, "
        f"{summary_row['overall_fps']:.2f} FPS overall\n"
        f"Producer (Detection) Frame Total avg: {summary_row['producer_frame_total_avg_ms']:.1f} ms   "
        f"Consumer (Recognition) Frame Total avg: {summary_row['consumer_frame_total_avg_ms']:.1f} ms"
    )


def draw_perf_panel(fig, gs_slice, stage_df: pd.DataFrame, summary_row, title: str = "Performance Benchmark") -> None:
    """Draws the per-(thread, stage) avg-duration bar chart onto the given
    subplot slice of `fig`. `stage_df` must already be sorted the way the
    caller wants stages to appear (load_perf_data() below sorts by avg_ms
    descending per thread)."""
    ax = fig.add_subplot(gs_slice)
    sns.barplot(
        data=stage_df, y="stage", x="avg_ms", hue="thread",
        palette={"producer": "#4C72B0", "consumer": "#DD8452"}, ax=ax,
    )
    ax.set_xlabel("Avg duration (ms)")
    ax.set_ylabel("")
    ax.set_title(f"{title}\n{_perf_stats_line(summary_row)}", fontsize=9)
    for container in ax.containers:
        ax.bar_label(container, fmt="%.1f", fontsize=7, padding=2)


def load_perf_data(report_path: str, summary_path: str):
    """Public loader: (stage_df, summary_row), already sorted per-thread by
    avg_ms descending (slowest/bottleneck stage first within each thread's
    group)."""
    stage_df, summary_row = _load_perf(report_path, summary_path)
    return stage_df.sort_values(["thread", "avg_ms"], ascending=[True, False]), summary_row


def run_perf(args) -> None:
    sns.set_theme(style="whitegrid", font_scale=1.0)
    stage_df, summary_row = load_perf_data(args.perf_report, args.perf_summary)

    fig = plt.figure(figsize=(9, 0.45 * len(stage_df) + 2.5))
    gs = fig.add_gridspec(1, 1)
    draw_perf_panel(fig, gs[0], stage_df, summary_row, title="PC Pipeline Performance")
    fig.tight_layout(rect=(0, 0, 1, 0.88))

    out_path = os.path.join(HERE, "perf_benchmark_table.png")
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Yazildi: {out_path}")


# ============================================================
# Baseline vs tracking comparison (former compare_baseline_vs_tracking.py)
# ============================================================

def _accuracy_comparison_df(baseline_summary: pd.DataFrame, tracking_summary: pd.DataFrame) -> pd.DataFrame:
    baseline = baseline_summary[["Accuracy"]].reset_index().assign(Run="Baseline")
    tracking = tracking_summary[["Accuracy"]].reset_index().assign(Run="Tracking")
    return pd.concat([baseline, tracking], ignore_index=True)


def _draw_accuracy_comparison_panel(fig, gs_slice, baseline_summary: pd.DataFrame, tracking_summary: pd.DataFrame, title: str) -> None:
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
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), framealpha=0.9)
    for container in ax.containers:
        ax.bar_label(container, fmt="%.1f", fontsize=8, padding=2)


def _draw_throughput_comparison_panel(fig, gs_slice, baseline_row, tracking_row) -> None:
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


def run_compare(args) -> None:
    sns.set_theme(style="whitegrid", font_scale=1.0)
    baseline_value = value_summary(args.baseline_value_report, args.ground_truth)
    tracking_value = value_summary(args.tracking_value_report, args.ground_truth)

    baseline_label = label_summary(args.baseline_label_canonical_report, has_unknown=True)
    tracking_label = label_summary(args.tracking_label_canonical_report, has_unknown=True)

    _stage_df_baseline, baseline_perf_row = load_perf_data(args.baseline_perf_report, args.baseline_perf_summary)
    _stage_df_tracking, tracking_perf_row = load_perf_data(args.tracking_perf_report, args.tracking_perf_summary)

    fig = plt.figure(figsize=(9, 11))
    gs = fig.add_gridspec(3, 1, height_ratios=[len(baseline_value), len(baseline_label), 3], hspace=0.6)

    _draw_accuracy_comparison_panel(fig, gs[0], baseline_value, tracking_value, "Value Accuracy - Baseline vs Tracking")
    _draw_accuracy_comparison_panel(fig, gs[1], baseline_label, tracking_label, "Canonical Label Accuracy - Baseline vs Tracking")
    _draw_throughput_comparison_panel(fig, gs[2], baseline_perf_row, tracking_perf_row)

    fig.suptitle("Screen Tracking vs Baseline - Benchmark Comparison", fontsize=15, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.subplots_adjust(left=0.24, right=0.8)

    fig.savefig(args.compare_output, dpi=150)
    plt.close(fig)
    print(f"Yazildi: {args.compare_output}")


# ============================================================
# Combined accuracy+performance dashboard (former full_benchmark_summary.py)
# ============================================================

def run_full(args) -> None:
    sns.set_theme(style="white", font_scale=1.0)
    value = value_summary(args.value_report, args.ground_truth)
    label_raw = label_summary(args.label_raw_report, has_unknown=False)
    label_canonical = label_summary(args.label_canonical_report, has_unknown=True)
    stage_df, perf_summary_row = load_perf_data(args.perf_report, args.perf_summary)

    accuracy_row_h = 0.55
    perf_row_h = 0.45
    height_ratios = [
        len(value) * accuracy_row_h,
        len(label_raw) * accuracy_row_h,
        len(label_canonical) * accuracy_row_h,
        len(stage_df) * perf_row_h,
    ]
    fig = plt.figure(figsize=(9, sum(height_ratios) + 4.5))
    gs = fig.add_gridspec(4, 1, height_ratios=height_ratios, hspace=0.75)

    draw_panel(fig, gs[0], value, "Value Benchmark")
    draw_panel(fig, gs[1], label_raw, "Mode 1: Raw OCR Label Accuracy")
    draw_panel(fig, gs[2], label_canonical, "Mode 2: Canonical Label Accuracy")
    draw_perf_panel(fig, gs[3], stage_df, perf_summary_row, title="Performance Benchmark")

    fig.suptitle(args.full_title, fontsize=15, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.subplots_adjust(left=0.22)

    fig.savefig(args.full_output, dpi=150)
    plt.close(fig)
    print(f"Yazildi: {args.full_output}")


# ============================================================
# CLI
# ============================================================

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mode", choices=["tables", "perf", "compare", "full", "all"], default="all")

    # tables / full (shared accuracy report defaults)
    parser.add_argument("--value-report", default=os.path.join(HERE, "value_report.csv"))
    parser.add_argument("--ground-truth", default=os.path.join(HERE, "ground_truth_manual.csv"))
    parser.add_argument("--label-raw-report", default=os.path.join(HERE, "label_report_raw.csv"))
    parser.add_argument("--label-canonical-report", default=os.path.join(HERE, "label_report_canonical.csv"))

    # perf / full (shared perf report defaults)
    parser.add_argument("--perf-report", default=os.path.join(HERE, "perf_report.csv"))
    parser.add_argument("--perf-summary", default=os.path.join(HERE, "perf_summary.csv"))

    # full-only
    parser.add_argument("--full-output", default=os.path.join(HERE, "full_benchmark_summary.png"))
    parser.add_argument("--full-title", default="OCR Full Benchmark Summary (Accuracy + Performance)")

    # compare-only
    parser.add_argument("--baseline-value-report", default=os.path.join(HERE, "value_report.csv"))
    parser.add_argument("--baseline-label-canonical-report", default=os.path.join(HERE, "label_report_canonical.csv"))
    parser.add_argument("--baseline-perf-report", default=os.path.join(HERE, "perf_report.csv"))
    parser.add_argument("--baseline-perf-summary", default=os.path.join(HERE, "perf_summary.csv"))
    parser.add_argument("--tracking-value-report", default=os.path.join(HERE, "value_report_tracking.csv"))
    parser.add_argument("--tracking-label-canonical-report", default=os.path.join(HERE, "label_report_canonical_tracking.csv"))
    parser.add_argument("--tracking-perf-report", default=os.path.join(HERE, "perf_report_tracking.csv"))
    parser.add_argument("--tracking-perf-summary", default=os.path.join(HERE, "perf_summary_tracking.csv"))
    parser.add_argument("--compare-output", default=os.path.join(HERE, "benchmark_comparison_baseline_vs_tracking.png"))

    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.mode in ("tables", "all"):
        run_tables(args)
    if args.mode in ("perf", "all"):
        run_perf(args)
    if args.mode in ("compare", "all"):
        run_compare(args)
    if args.mode in ("full", "all"):
        run_full(args)


if __name__ == "__main__":
    main()
