# -*- coding: utf-8 -*-
"""
perf_visualize_board.py
=========================
../pc_pipeline/benchmark/perf_visualize.py'nin kart karsiligi - perf_report_board.csv
+ perf_summary_board.csv'yi (bkz. perf_benchmark_board.py) seaborn bar chart
olarak cizer: her (thread, stage) icin bir yatay cubuk (thread'e gore
gruplanmis), ortalama stage suresi (ms); ayrica genel FPS/kare sayisi/gecen
sure perf_summary_board.csv'den basligda gosterilir.

Benchmark'i TEKRAR CALISTIRMAZ: sadece perf_benchmark_board.py'nin ONCEDEN
yazdigi iki CSV'yi okur. Pipeline degistiyse once perf_benchmark_board.py'yi
(kartta) yeniden calistirip CSV'leri tazele.

draw_perf_panel()/load_perf_data() disariya acik - full_benchmark_summary_board.py
bu ayni cizim kodunu (benchmark'i tekrar calistirmadan/kodu kopyalamadan)
tekrar kullanir.

ONEMLI: matplotlib/pandas/seaborn gerektirir - genelde headless kartta degil
PC/WSL'de kurulu olur (bkz. visualize_board.py'nin ayni notu). Onerilen akis:
perf_benchmark_board.py'yi kartta calistir, iki CSV'yi PC'ye kopyala, bu
scripti orada calistir.

Output: rk3576_deploy/perf_benchmark_table_board.png
"""
import argparse
import os

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

HERE = os.path.dirname(os.path.abspath(__file__))
sns.set_theme(style="whitegrid", font_scale=1.0)


def _load(report_path: str, summary_path: str):
    stage_df = pd.read_csv(report_path)
    summary_df = pd.read_csv(summary_path)
    return stage_df, summary_df.iloc[0]


def _stats_line(summary_row) -> str:
    return (
        f"{summary_row['frames_processed']} frames, {summary_row['elapsed_s']:.1f}s, "
        f"{summary_row['overall_fps']:.2f} FPS overall\n"
        f"Producer (Detection) Frame Total avg: {summary_row['producer_frame_total_avg_ms']:.1f} ms   "
        f"Consumer (Recognition) Frame Total avg: {summary_row['consumer_frame_total_avg_ms']:.1f} ms"
    )


def draw_perf_panel(fig, gs_slice, stage_df: pd.DataFrame, summary_row, title: str = "Performance Benchmark") -> None:
    """PC'deki perf_visualize.py::draw_perf_panel ile BIREBIR ayni - per-
    (thread, stage) ortalama-sure bar chart'ini verilen subplot dilimine cizer."""
    ax = fig.add_subplot(gs_slice)
    sns.barplot(
        data=stage_df, y="stage", x="avg_ms", hue="thread",
        palette={"producer": "#4C72B0", "consumer": "#DD8452"}, ax=ax,
    )
    ax.set_xlabel("Avg duration (ms)")
    ax.set_ylabel("")
    ax.set_title(f"{title}\n{_stats_line(summary_row)}", fontsize=9)
    for container in ax.containers:
        ax.bar_label(container, fmt="%.1f", fontsize=7, padding=2)


def load_perf_data(report_path: str, summary_path: str):
    """Caller'lar (orn. full_benchmark_summary_board.py) icin genel yukleyici -
    draw_perf_panel()'in bekledigi (stage_df, summary_row) - her thread icin
    avg_ms azalan sirada (o thread'in en yavas/darbogaz stage'i once)."""
    stage_df, summary_row = _load(report_path, summary_path)
    return stage_df.sort_values(["thread", "avg_ms"], ascending=[True, False]), summary_row


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--report", default=os.path.join(HERE, "perf_report_board.csv"))
    parser.add_argument("--summary", default=os.path.join(HERE, "perf_summary_board.csv"))
    parser.add_argument("--output", default=os.path.join(HERE, "perf_benchmark_table_board.png"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    stage_df, summary_row = load_perf_data(args.report, args.summary)

    fig = plt.figure(figsize=(9, 0.45 * len(stage_df) + 2.5))
    gs = fig.add_gridspec(1, 1)
    draw_perf_panel(fig, gs[0], stage_df, summary_row, title="RK3576 Pipeline Performance")
    fig.tight_layout(rect=(0, 0, 1, 0.88))

    fig.savefig(args.output, dpi=150)
    plt.close(fig)
    print(f"Yazildi: {args.output}")


if __name__ == "__main__":
    main()
