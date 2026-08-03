# -*- coding: utf-8 -*-
"""
compare_faz_a_vs_faz_b.py
===========================
Merge of the former compare_baseline_vs_tracking.py + compare_faz_a_vs_faz_b_
accuracy.py - both were "Faz A (baseline) vs Faz B (tracking)" comparisons,
just split across two files by metric (one did ONLY perf/FPS, the other
ONLY accuracy) under two different naming conventions ("baseline/tracking"
vs "Faz A/Faz B") for the exact same two runs. One script, one CLI now;
each panel is unchanged from its original file.

Does NOT re-run anything - purely reads report CSVs already on disk
(perf_summary.csv/perf_summary_tracking.csv for --mode perf;
value_report(_tracking).csv + label_report_raw(_tracking).csv +
label_report_canonical(_tracking).csv for --mode accuracy, reusing
visualize_results.py's value_summary()/label_summary()). Run
accuracy_benchmark.py / perf_benchmark.py, with and without --tracking,
first (or again, if the pipeline changed) to refresh those CSVs.

Usage:
    python compare_faz_a_vs_faz_b.py                  # both panels (default)
    python compare_faz_a_vs_faz_b.py --mode perf
    python compare_faz_a_vs_faz_b.py --mode accuracy
"""
import argparse
import csv
import os

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from visualize_results import label_summary, value_summary

HERE = os.path.dirname(os.path.abspath(__file__))

FAZ_A = "Faz A (full-detect)"
FAZ_B = "Faz B (tracking)"


# ============================================================
# Perf/FPS comparison (former compare_baseline_vs_tracking.py)
# ============================================================

def _read_perf_summary(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return next(csv.DictReader(f))


def run_perf(args) -> None:
    baseline = _read_perf_summary(args.baseline_perf_summary)
    tracking = _read_perf_summary(args.tracking_perf_summary)

    baseline_fps = float(baseline["overall_fps"])
    tracking_fps = float(tracking["overall_fps"])
    speedup = tracking_fps / baseline_fps if baseline_fps else 0.0

    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(["Baseline\n(full-detect)", "Tracking"], [baseline_fps, tracking_fps], color=["#4C72B0", "#55A868"])
    ax.set_ylabel("FPS")
    ax.set_title(f"Screen Tracking vs Baseline\n(Tracking is {speedup:.2f}x the baseline FPS)")
    ax.bar_label(bars, fmt="%.2f")
    fig.tight_layout()
    fig.savefig(args.perf_output, dpi=150)
    plt.close(fig)

    print(f"Baseline FPS : {baseline_fps:.2f} ({baseline['frames_processed']} kare, {baseline['elapsed_s']}s)")
    print(f"Tracking FPS : {tracking_fps:.2f} ({tracking['frames_processed']} kare, {tracking['elapsed_s']}s)")
    print(f"Speedup      : {speedup:.2f}x")
    print(f"\nYazildi: {args.perf_output}")


# ============================================================
# Accuracy comparison (former compare_faz_a_vs_faz_b_accuracy.py)
# ============================================================

def _long_form(baseline: pd.DataFrame, tracking: pd.DataFrame) -> pd.DataFrame:
    """Stacks two Vital-indexed summaries' Accuracy columns into one long
    DataFrame ready for sns.barplot(x=Vital, hue=Faz), OVERALL kept last."""
    order = list(baseline.index)
    baseline_long = baseline[["Accuracy"]].reset_index().assign(Faz=FAZ_A)
    tracking_long = tracking[["Accuracy"]].reset_index().assign(Faz=FAZ_B)
    combined = pd.concat([baseline_long, tracking_long], ignore_index=True)
    combined["Vital"] = pd.Categorical(combined["Vital"], categories=order, ordered=True)
    return combined


def _draw_accuracy_subplot(ax, data: pd.DataFrame, title: str) -> None:
    sns.barplot(
        data=data, x="Vital", y="Accuracy", hue="Faz", ax=ax,
        palette={FAZ_A: "#4C72B0", FAZ_B: "#55A868"},
    )
    for container in ax.containers:
        ax.bar_label(container, fmt="%.1f", fontsize=8, padding=2)
    ax.set_ylim(0, 108)
    ax.set_ylabel("Accuracy (%)")
    ax.set_xlabel("")
    ax.set_title(title, fontsize=11)
    ax.axvline(len(data["Vital"].cat.categories) - 1.5, color="gray", linestyle="--", linewidth=0.8)
    ax.legend(loc="lower right", fontsize=8)


def run_accuracy(args) -> None:
    sns.set_theme(style="whitegrid", font_scale=1.0)

    value_baseline = value_summary(args.baseline_value_report, args.ground_truth)
    value_tracking = value_summary(args.tracking_value_report, args.ground_truth)
    label_raw_baseline = label_summary(args.baseline_label_raw_report, has_unknown=False)
    label_raw_tracking = label_summary(args.tracking_label_raw_report, has_unknown=False)
    label_canon_baseline = label_summary(args.baseline_label_canonical_report, has_unknown=True)
    label_canon_tracking = label_summary(args.tracking_label_canonical_report, has_unknown=True)

    value_long = _long_form(value_baseline, value_tracking)
    label_raw_long = _long_form(label_raw_baseline, label_raw_tracking)
    label_canon_long = _long_form(label_canon_baseline, label_canon_tracking)

    fig, axes = plt.subplots(3, 1, figsize=(11, 12))
    _draw_accuracy_subplot(axes[0], value_long, "Value Accuracy - Faz A vs Faz B")
    _draw_accuracy_subplot(axes[1], label_raw_long, "Label Accuracy (RAW) - Faz A vs Faz B")
    _draw_accuracy_subplot(axes[2], label_canon_long, "Label Accuracy (CANONICAL) - Faz A vs Faz B")
    fig.suptitle("Faz A vs Faz B Doğruluk Karşılaştırması", fontsize=15, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.96))

    fig.savefig(args.accuracy_output, dpi=150)
    plt.close(fig)
    print(f"Yazildi: {args.accuracy_output}")


# ============================================================
# CLI
# ============================================================

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mode", choices=["perf", "accuracy", "both"], default="both")

    # perf
    parser.add_argument("--baseline-perf-summary", default=os.path.join(HERE, "perf_summary.csv"))
    parser.add_argument("--tracking-perf-summary", default=os.path.join(HERE, "perf_summary_tracking.csv"))
    parser.add_argument("--perf-output", default=os.path.join(HERE, "benchmark_comparison_baseline_vs_tracking.png"))

    # accuracy
    parser.add_argument("--ground-truth", default=os.path.join(HERE, "ground_truth_manual.csv"))
    parser.add_argument("--baseline-value-report", default=os.path.join(HERE, "value_report.csv"))
    parser.add_argument("--tracking-value-report", default=os.path.join(HERE, "value_report_tracking.csv"))
    parser.add_argument("--baseline-label-raw-report", default=os.path.join(HERE, "label_report_raw.csv"))
    parser.add_argument("--tracking-label-raw-report", default=os.path.join(HERE, "label_report_raw_tracking.csv"))
    parser.add_argument("--baseline-label-canonical-report", default=os.path.join(HERE, "label_report_canonical.csv"))
    parser.add_argument("--tracking-label-canonical-report", default=os.path.join(HERE, "label_report_canonical_tracking.csv"))
    parser.add_argument("--accuracy-output", default=os.path.join(HERE, "faz_a_vs_faz_b_accuracy.png"))

    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.mode in ("perf", "both"):
        run_perf(args)
    if args.mode in ("accuracy", "both"):
        run_accuracy(args)


if __name__ == "__main__":
    main()
