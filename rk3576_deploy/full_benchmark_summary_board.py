# -*- coding: utf-8 -*-
"""
full_benchmark_summary_board.py
=================================
../pc_pipeline/benchmark/full_benchmark_summary.py'nin kart karsiligi - value
accuracy raporunu (value_report_board.csv - bkz. benchmark_board.py/
visualize_board.py), label accuracy raporlarini (label_report_raw_board.csv/
label_report_canonical_board.csv - bkz. label_benchmark_board.py, opsiyonel -
verilmezse o panel atlanir) ve performans raporunu (perf_report_board.csv/
perf_summary_board.csv - bkz. perf_benchmark_board.py/perf_visualize_board.py)
TEK bir seaborn-stilinde PNG'de birlestirir.

2026-07-27: label panelleri eklendi - --label-raw-report/--label-canonical-report
verildiginde artik PC'nin full_benchmark_summary.py'siyla AYNI 4 panel (value +
2 label + performance); verilmezse (varsayilan) eskisi gibi 2 panel (value +
performance) - geriye donuk uyumlu.

HICBIR SEYI TEKRAR CALISTIRMAZ: sadece benchmark_board.py/label_benchmark_board.py/
perf_benchmark_board.py'nin ONCEDEN yazdigi CSV'leri, visualize_board.py'nin
value_summary()/label_summary()/draw_panel()'i ve perf_visualize_board.py'nin
load_perf_data()/draw_perf_panel()'i araciligiyla yeniden toplar/cizer. Once o
benchmark scriptlerini (kartta) calistir, CSV'leri PC/WSL'e kopyala, sonra bu
scripti orada calistir (matplotlib/pandas/seaborn geregi - bkz.
visualize_board.py'nin ayni notu).

Output: rk3576_deploy/full_benchmark_summary_board.png
"""
import argparse
import os

import matplotlib.pyplot as plt
import seaborn as sns

from visualize_board import value_summary, label_summary, draw_panel
from perf_visualize_board import load_perf_data, draw_perf_panel

HERE = os.path.dirname(os.path.abspath(__file__))
sns.set_theme(style="white", font_scale=1.0)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--value-report", default=os.path.join(HERE, "value_report_board.csv"))
    parser.add_argument("--ground-truth", default=os.path.join(HERE, "ground_truth.csv"))
    parser.add_argument(
        "--label-raw-report", default=None,
        help="Verilirse Mode 1 (raw) label accuracy panelini de ekler (label_benchmark_board.py --raw-report)",
    )
    parser.add_argument(
        "--label-canonical-report", default=None,
        help="Verilirse Mode 2 (canonical) label accuracy panelini de ekler (label_benchmark_board.py --canonical-report)",
    )
    parser.add_argument("--perf-report", default=os.path.join(HERE, "perf_report_board.csv"))
    parser.add_argument("--perf-summary", default=os.path.join(HERE, "perf_summary_board.csv"))
    parser.add_argument("--output", default=os.path.join(HERE, "full_benchmark_summary_board.png"))
    parser.add_argument("--title", default="RK3576 Full Benchmark Summary (Accuracy + Performance)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    value = value_summary(args.value_report, args.ground_truth)
    label_raw = label_summary(args.label_raw_report, has_unknown=False) if args.label_raw_report else None
    label_canonical = (
        label_summary(args.label_canonical_report, has_unknown=True) if args.label_canonical_report else None
    )
    stage_df, perf_summary_row = load_perf_data(args.perf_report, args.perf_summary)

    # Panel yukseklikleri, her panelin GERCEKTEN cizdigi tablo satiri/cubuk
    # sayisiyla olceklenir - PC'deki full_benchmark_summary.py'nin ayni
    # mantigi (bkz. o dosyanin yorumu).
    accuracy_row_h = 0.55
    perf_row_h = 0.45
    panels = [("Value Benchmark", value, accuracy_row_h)]
    if label_raw is not None:
        panels.append(("Mode 1: Raw OCR Label Accuracy", label_raw, accuracy_row_h))
    if label_canonical is not None:
        panels.append(("Mode 2: Canonical Label Accuracy", label_canonical, accuracy_row_h))
    panels.append(("Performance Benchmark", stage_df, perf_row_h))

    height_ratios = [len(df) * row_h for _title, df, row_h in panels]
    fig = plt.figure(figsize=(9, sum(height_ratios) + 3.5))
    gs = fig.add_gridspec(len(panels), 1, height_ratios=height_ratios, hspace=0.6)

    for i, (title, df, _row_h) in enumerate(panels[:-1]):
        draw_panel(fig, gs[i], df, title)
    draw_perf_panel(fig, gs[len(panels) - 1], stage_df, perf_summary_row, title=panels[-1][0])

    fig.suptitle(args.title, fontsize=15, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    # tight_layout() heatmap-subgridspec (accuracy) + duz bar-chart eksenini
    # (performance) karisik tutamiyor - PC'deki full_benchmark_summary.py'de
    # de ayni sebeple sol kenar bosluğu elle ayarlaniyor.
    fig.subplots_adjust(left=0.22)

    fig.savefig(args.output, dpi=150)
    plt.close(fig)
    print(f"Yazildi: {args.output}")


if __name__ == "__main__":
    main()
