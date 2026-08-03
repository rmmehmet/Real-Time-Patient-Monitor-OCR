# -*- coding: utf-8 -*-
"""
compare_baseline_vs_tracking_board.py
======================================
../pc_pipeline/benchmark/compare_baseline_vs_tracking.py'nin kart karsiligi -
her zaman tam-detect baseline'i (benchmark_board.py/perf_benchmark_board.py
--no-screen-tracking ile calistirilmis CSV'ler) screen-tracking-enabled bir
kosumla (aynen ama --no-screen-tracking VERILMEDEN) karsilastirir, tek bir
seaborn-stilinde PNG'de: value accuracy (baseline vs tracking) + throughput
(baseline vs tracking FPS).

2026-07-27: label karsilastirma paneli eklendi - artik PC'nin
compare_baseline_vs_tracking.py'siyla AYNI 3 panel (value accuracy + canonical
label accuracy + performance), --*-label-canonical-report verilmezse (varsayilan)
o panel atlanir - geriye donuk uyumlu.

HICBIR SEYI TEKRAR CALISTIRMAZ: sadece diskte zaten olan CSV'leri yeniden
toplar (visualize_board.py'nin value_summary()/label_summary()'si +
perf_visualize_board.py'nin load_perf_data()'si araciligiyla). Once tum
kosumlari al:
    python benchmark_board.py --no-screen-tracking --engine ... --output value_report_baseline.csv ...
    python benchmark_board.py --engine ... --output value_report_tracking.csv ...
    python label_benchmark_board.py --no-screen-tracking --engine ... --canonical-report label_report_canonical_baseline.csv ...
    python label_benchmark_board.py --engine ... --canonical-report label_report_canonical_tracking.csv ...
    python perf_benchmark_board.py --no-screen-tracking --engine ... --report perf_report_baseline.csv --summary perf_summary_baseline.csv ...
    python perf_benchmark_board.py --engine ... --report perf_report_tracking.csv --summary perf_summary_tracking.csv ...
sonra bu scripti (PC/WSL'de, matplotlib/pandas/seaborn geregi) calistir.

Output: rk3576_deploy/benchmark_comparison_baseline_vs_tracking_board.png
"""
import argparse
import os

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from perf_visualize_board import load_perf_data
from visualize_board import label_summary, value_summary

HERE = os.path.dirname(os.path.abspath(__file__))
sns.set_theme(style="whitegrid", font_scale=1.0)


def _accuracy_comparison_df(baseline_summary: pd.DataFrame, tracking_summary: pd.DataFrame) -> pd.DataFrame:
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
    parser.add_argument("--baseline-value-report", default=os.path.join(HERE, "value_report_baseline.csv"))
    parser.add_argument("--baseline-label-canonical-report", default=None)
    parser.add_argument("--baseline-perf-report", default=os.path.join(HERE, "perf_report_baseline.csv"))
    parser.add_argument("--baseline-perf-summary", default=os.path.join(HERE, "perf_summary_baseline.csv"))
    parser.add_argument("--tracking-value-report", default=os.path.join(HERE, "value_report_tracking.csv"))
    parser.add_argument("--tracking-label-canonical-report", default=None)
    parser.add_argument("--tracking-perf-report", default=os.path.join(HERE, "perf_report_tracking.csv"))
    parser.add_argument("--tracking-perf-summary", default=os.path.join(HERE, "perf_summary_tracking.csv"))
    parser.add_argument("--ground-truth", default=os.path.join(HERE, "ground_truth.csv"))
    parser.add_argument("--output", default=os.path.join(HERE, "benchmark_comparison_baseline_vs_tracking_board.png"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    baseline_value = value_summary(args.baseline_value_report, args.ground_truth)
    tracking_value = value_summary(args.tracking_value_report, args.ground_truth)

    have_label = args.baseline_label_canonical_report and args.tracking_label_canonical_report
    if have_label:
        baseline_label = label_summary(args.baseline_label_canonical_report, has_unknown=True)
        tracking_label = label_summary(args.tracking_label_canonical_report, has_unknown=True)

    _stage_df_baseline, baseline_perf_row = load_perf_data(args.baseline_perf_report, args.baseline_perf_summary)
    _stage_df_tracking, tracking_perf_row = load_perf_data(args.tracking_perf_report, args.tracking_perf_summary)

    n_panels = 3 if have_label else 2
    height_ratios = [len(baseline_value)] + ([len(baseline_label)] if have_label else []) + [3]
    fig = plt.figure(figsize=(9, 8 if not have_label else 11))
    gs = fig.add_gridspec(n_panels, 1, height_ratios=height_ratios, hspace=0.6)

    _draw_accuracy_panel(fig, gs[0], baseline_value, tracking_value, "Value Accuracy - Baseline vs Tracking")
    if have_label:
        _draw_accuracy_panel(
            fig, gs[1], baseline_label, tracking_label, "Canonical Label Accuracy - Baseline vs Tracking",
        )
    _draw_perf_panel(fig, gs[n_panels - 1], baseline_perf_row, tracking_perf_row)

    fig.suptitle("RK3576: Screen Tracking vs Baseline - Benchmark Comparison", fontsize=15, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.subplots_adjust(left=0.24, right=0.8)

    fig.savefig(args.output, dpi=150)
    plt.close(fig)
    print(f"Yazildi: {args.output}")


if __name__ == "__main__":
    main()
