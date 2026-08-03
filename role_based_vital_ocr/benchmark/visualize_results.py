# -*- coding: utf-8 -*-
"""
visualize_results.py
=====================
Renders the three benchmark reports already on disk (value_report.csv,
label_report_raw.csv, label_report_canonical.csv - see value_benchmark.py /
label_benchmark.py) as seaborn-styled summary tables, and saves them as PNGs
into new_method/benchmark/. Straight port of pc_pipeline/benchmark/'s own
visualize_results.py (same aggregation/plotting logic) - the report CSV
schema is identical, only the paths point at this project's own benchmark/.

Does NOT re-run OCR: it only re-aggregates the per-cell CSV reports the
benchmark scripts already produced, plus benchmark/ground_truth_manual.csv
(just to know each field's total negative-cell count for the value
benchmark's false-positive rate - see value_summary's docstring). Run
value_benchmark.py / label_benchmark.py first (or again, if the pipeline
changed) to refresh those CSVs before re-running this script.

Output (all in new_method/benchmark/):
    value_benchmark_table.png       - NBP/Pulse/awRR/etCO2/SpO2/HR/Tperi
                                       value accuracy (counts + rates)
    label_raw_table.png             - Mode 1 raw label accuracy
    label_canonical_table.png       - Mode 2 canonical label accuracy
    benchmark_summary.png           - all three stacked in one dashboard
"""
import os
import sys

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "metrics"))

from gt_loader import load_ground_truth
from value_metrics import VITAL_FIELDS
sns.set_theme(style="white", font_scale=1.0)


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


def main() -> None:
    value_df = value_summary(
        os.path.join(HERE, "value_report.csv"), os.path.join(HERE, "ground_truth_manual.csv")
    )
    label_raw_df = label_summary(os.path.join(HERE, "label_report_raw.csv"), has_unknown=False)
    label_canonical_df = label_summary(os.path.join(HERE, "label_report_canonical.csv"), has_unknown=True)

    _save_single(value_df, "Value Benchmark", os.path.join(HERE, "value_benchmark_table.png"))
    _save_single(label_raw_df, "Mode 1: Raw OCR Label Accuracy", os.path.join(HERE, "label_raw_table.png"))
    _save_single(
        label_canonical_df, "Mode 2: Canonical Label Accuracy", os.path.join(HERE, "label_canonical_table.png")
    )

    # Combined dashboard: all three panels stacked in one figure.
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


if __name__ == "__main__":
    main()
