# -*- coding: utf-8 -*-
"""
full_benchmark_summary_board.py
=================================
../pc_pipeline/benchmark/full_benchmark_summary.py'nin kart karsiligi - value
accuracy raporunu (value_report_board.csv - bkz. benchmark_board.py/
visualize_board.py) ve performans raporunu (perf_report_board.csv/
perf_summary_board.csv - bkz. perf_benchmark_board.py/perf_visualize_board.py)
TEK bir seaborn-stilinde PNG'de birlestirir.

PC'nin full_benchmark_summary.py'sinden fark: kartta label-bazli (raw/
canonical) benchmark yok (bkz. visualize_board.py'nin notu), bu yuzden burada
2 panel var (value accuracy + performance), PC'deki 4 panel (value + 2 label +
performance) degil.

HICBIR SEYI TEKRAR CALISTIRMAZ: sadece benchmark_board.py/perf_benchmark_board.py'nin
ONCEDEN yazdigi CSV'leri, visualize_board.py'nin value_summary()/draw_panel()'i
ve perf_visualize_board.py'nin load_perf_data()/draw_perf_panel()'i araciligiyla
yeniden toplar/cizer. Once o iki benchmark scriptini (kartta) calistir, CSV'leri
PC/WSL'e kopyala, sonra bu scripti orada calistir (matplotlib/pandas/seaborn
geregi - bkz. visualize_board.py'nin ayni notu).

Output: rk3576_deploy/full_benchmark_summary_board.png
"""
import argparse
import os

import matplotlib.pyplot as plt
import seaborn as sns

from visualize_board import value_summary, draw_panel
from perf_visualize_board import load_perf_data, draw_perf_panel

HERE = os.path.dirname(os.path.abspath(__file__))
sns.set_theme(style="white", font_scale=1.0)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--value-report", default=os.path.join(HERE, "value_report_board.csv"))
    parser.add_argument("--ground-truth", default=os.path.join(HERE, "ground_truth.csv"))
    parser.add_argument("--perf-report", default=os.path.join(HERE, "perf_report_board.csv"))
    parser.add_argument("--perf-summary", default=os.path.join(HERE, "perf_summary_board.csv"))
    parser.add_argument("--output", default=os.path.join(HERE, "full_benchmark_summary_board.png"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    value = value_summary(args.value_report, args.ground_truth)
    stage_df, perf_summary_row = load_perf_data(args.perf_report, args.perf_summary)

    # Panel yukseklikleri, her panelin GERCEKTEN cizdigi tablo satiri/cubuk
    # sayisiyla olceklenir - PC'deki full_benchmark_summary.py'nin ayni
    # mantigi (bkz. o dosyanin yorumu).
    accuracy_row_h = 0.55
    perf_row_h = 0.45
    height_ratios = [len(value) * accuracy_row_h, len(stage_df) * perf_row_h]
    fig = plt.figure(figsize=(9, sum(height_ratios) + 3.5))
    gs = fig.add_gridspec(2, 1, height_ratios=height_ratios, hspace=0.6)

    draw_panel(fig, gs[0], value, "Value Benchmark")
    draw_perf_panel(fig, gs[1], stage_df, perf_summary_row, title="Performance Benchmark")

    fig.suptitle("RK3576 Full Benchmark Summary (Accuracy + Performance)", fontsize=15, fontweight="bold")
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
