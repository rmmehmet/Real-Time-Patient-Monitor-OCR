# -*- coding: utf-8 -*-
"""
perf_visualize.py
==================
Renders perf_report.csv + perf_summary.csv (see perf_benchmark.py) as a
seaborn bar chart - one horizontal bar per (thread, stage), grouped by
thread, showing average stage duration in ms - plus the overall FPS/frame
count/elapsed time from perf_summary.csv in the figure title.

Does NOT re-run the benchmark: it only reads the two CSVs perf_benchmark.py
already wrote. Run perf_benchmark.py first (or again, if the pipeline
changed) to refresh them before re-running this script.

Kept separate from visualize_results.py (which handles the three accuracy
reports) because the data shape is different - ms durations across an
unbounded range, not 0-100 rates/counts - so the same heatmap style there
doesn't fit here; a grouped bar chart reads better for "which stage is the
bottleneck, on which thread". `draw_perf_panel()`/`load_perf_data()` are
exposed so full_benchmark_summary.py can embed this exact panel into one
combined accuracy+performance dashboard without duplicating the plotting
code or re-running the benchmark.

Output: benchmark/perf_benchmark_table.png
"""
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
    """Draws the per-(thread, stage) avg-duration bar chart onto the given
    subplot slice of `fig` - the reusable half of what main() below saves as
    its own standalone image, so a caller building a bigger combined figure
    (see full_benchmark_summary.py) can embed this exact same panel instead
    of re-running the benchmark or duplicating the plotting code.

    `stage_df` must already be sorted the way the caller wants stages to
    appear (main() below sorts by avg_ms descending per thread - see there).
    """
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
    """Public loader for callers outside this module (e.g.
    full_benchmark_summary.py) that want the same (stage_df, summary_row)
    draw_perf_panel() expects, already sorted per-thread by avg_ms
    descending (slowest/bottleneck stage first within each thread's group)."""
    stage_df, summary_row = _load(report_path, summary_path)
    return stage_df.sort_values(["thread", "avg_ms"], ascending=[True, False]), summary_row


def main() -> None:
    stage_df, summary_row = load_perf_data(
        os.path.join(HERE, "perf_report.csv"), os.path.join(HERE, "perf_summary.csv")
    )

    fig = plt.figure(figsize=(9, 0.45 * len(stage_df) + 2.5))
    gs = fig.add_gridspec(1, 1)
    draw_perf_panel(fig, gs[0], stage_df, summary_row, title="PC Pipeline Performance")
    fig.tight_layout(rect=(0, 0, 1, 0.88))

    out_path = os.path.join(HERE, "perf_benchmark_table.png")
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Yazildi: {out_path}")


if __name__ == "__main__":
    main()
