# -*- coding: utf-8 -*-
"""
full_benchmark_summary.py
==========================
Combines every benchmark this project runs - the three accuracy reports
(value_report.csv, label_report_raw.csv, label_report_canonical.csv - see
visualize_results.py) and the performance report (perf_report.csv,
perf_summary.csv - see perf_benchmark.py/perf_visualize.py) - into ONE
detailed, seaborn-styled PNG: per-field/per-stage breakdown for every
benchmark, each with its own OVERALL row (accuracy benchmarks) or overall
FPS line (performance benchmark).

Does NOT re-run anything: purely re-aggregates the report CSVs the four
benchmark scripts already wrote (value_benchmark.py, label_benchmark.py,
perf_benchmark.py) via visualize_results.py's value_summary()/
label_summary()/draw_panel() and perf_visualize.py's load_perf_data()/
draw_perf_panel() - run those three benchmark scripts first (or again, if
the pipeline changed) to refresh their CSVs before re-running this script.

Output: benchmark/full_benchmark_summary.png
"""
import os

import matplotlib.pyplot as plt
import seaborn as sns

from visualize_results import value_summary, label_summary, draw_panel
from perf_visualize import load_perf_data, draw_perf_panel

HERE = os.path.dirname(os.path.abspath(__file__))
sns.set_theme(style="white", font_scale=1.0)


def main() -> None:
    value = value_summary(os.path.join(HERE, "value_report.csv"), os.path.join(HERE, "ground_truth_manual.csv"))
    label_raw = label_summary(os.path.join(HERE, "label_report_raw.csv"), has_unknown=False)
    label_canonical = label_summary(os.path.join(HERE, "label_report_canonical.csv"), has_unknown=True)
    stage_df, perf_summary_row = load_perf_data(
        os.path.join(HERE, "perf_report.csv"), os.path.join(HERE, "perf_summary.csv")
    )

    # Row heights scale with how many table rows / bars each panel actually
    # draws, so the performance panel (one bar per thread-stage, typically
    # more rows than any single accuracy table) gets proportionally more
    # vertical space instead of being squeezed to match the others.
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

    fig.suptitle("OCR Full Benchmark Summary (Accuracy + Performance)", fontsize=15, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    # tight_layout() only partially handles the mix of subgridspec'd heatmap
    # panels (accuracy) and a plain bar-chart axes (performance) - the
    # warning it prints confirms this - and left the performance panel's
    # longer stage labels ("Recognition Total", "Detection Preprocess") clipped
    # against the figure edge. Setting the left margin explicitly afterward
    # fixes that without depending on tight_layout getting the mixed axes right.
    fig.subplots_adjust(left=0.22)

    out_path = os.path.join(HERE, "full_benchmark_summary.png")
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Yazildi: {out_path}")


if __name__ == "__main__":
    main()
