# -*- coding: utf-8 -*-
"""
compare_faz_a_vs_faz_b_accuracy.py
====================================
Renders one PNG comparing Faz A (always-full-detect baseline) vs Faz B
(screen tracking, --tracking) accuracy - value benchmark and both label
benchmark modes (raw + canonical) - as grouped bar charts, one subplot per
metric, vitals on the x-axis (OVERALL last).

Does NOT re-run OCR: reuses visualize_results.py's value_summary/
label_summary re-aggregation over the six report CSVs already on disk
(value_report.csv / value_report_tracking.csv, label_report_raw.csv /
label_report_raw_tracking.csv, label_report_canonical.csv /
label_report_canonical_tracking.csv). Run value_benchmark.py and
label_benchmark.py, with and without --tracking, first (or again, if the
pipeline changed) to refresh those CSVs before re-running this script.

Usage:
    python compare_faz_a_vs_faz_b_accuracy.py
"""
import os

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from visualize_results import label_summary, value_summary

HERE = os.path.dirname(os.path.abspath(__file__))
sns.set_theme(style="whitegrid", font_scale=1.0)

FAZ_A = "Faz A (full-detect)"
FAZ_B = "Faz B (tracking)"


def _long_form(baseline: pd.DataFrame, tracking: pd.DataFrame) -> pd.DataFrame:
    """Stacks two Vital-indexed summaries' Accuracy columns into one long
    DataFrame ready for sns.barplot(x=Vital, hue=Faz), OVERALL kept last."""
    order = list(baseline.index)
    baseline_long = baseline[["Accuracy"]].reset_index().assign(Faz=FAZ_A)
    tracking_long = tracking[["Accuracy"]].reset_index().assign(Faz=FAZ_B)
    combined = pd.concat([baseline_long, tracking_long], ignore_index=True)
    combined["Vital"] = pd.Categorical(combined["Vital"], categories=order, ordered=True)
    return combined


def _draw_subplot(ax, data: pd.DataFrame, title: str) -> None:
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


def main() -> None:
    value_baseline = value_summary(
        os.path.join(HERE, "value_report.csv"), os.path.join(HERE, "ground_truth_manual.csv")
    )
    value_tracking = value_summary(
        os.path.join(HERE, "value_report_tracking.csv"), os.path.join(HERE, "ground_truth_manual.csv")
    )
    label_raw_baseline = label_summary(os.path.join(HERE, "label_report_raw.csv"), has_unknown=False)
    label_raw_tracking = label_summary(os.path.join(HERE, "label_report_raw_tracking.csv"), has_unknown=False)
    label_canon_baseline = label_summary(os.path.join(HERE, "label_report_canonical.csv"), has_unknown=True)
    label_canon_tracking = label_summary(os.path.join(HERE, "label_report_canonical_tracking.csv"), has_unknown=True)

    value_long = _long_form(value_baseline, value_tracking)
    label_raw_long = _long_form(label_raw_baseline, label_raw_tracking)
    label_canon_long = _long_form(label_canon_baseline, label_canon_tracking)

    fig, axes = plt.subplots(3, 1, figsize=(11, 12))
    _draw_subplot(axes[0], value_long, "Value Accuracy - Faz A vs Faz B")
    _draw_subplot(axes[1], label_raw_long, "Label Accuracy (RAW) - Faz A vs Faz B")
    _draw_subplot(axes[2], label_canon_long, "Label Accuracy (CANONICAL) - Faz A vs Faz B")
    fig.suptitle("Faz A vs Faz B Doğruluk Karşılaştırması", fontsize=15, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.96))

    out_path = os.path.join(HERE, "faz_a_vs_faz_b_accuracy.png")
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Yazildi: {out_path}")


if __name__ == "__main__":
    main()
