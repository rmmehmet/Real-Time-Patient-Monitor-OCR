# -*- coding: utf-8 -*-
"""
visualize_board.py
====================
../pc_pipeline/benchmark/visualize_results.py'nin kart karsiligi -
benchmark_board.py'nin --output ile yazdigi detayli CSV'yi (sema: time_s,
field, expected, predicted, status - bkz. benchmark_board.py) seaborn-stilinde
bir ozet tabloya (PNG) donusturur.

PC'nin visualize_results.py'sinden fark: burada label-bazli (raw/canonical)
benchmark yok - benchmark_board.py/compare_utils.py sadece DEGER (value)
dogrulugu olcuyor (dict anahtarlari zaten normalize edilmis alan adi - bkz.
compare_utils.py'nin modul docstring'i), bu yuzden tek panel var: value
benchmark. PC'deki label_raw/label_canonical panelleri kartta karsiligi
olmadigi icin YOK.

OCR'i TEKRAR CALISTIRMAZ: sadece benchmark_board.py'nin ONCEDEN yazdigi CSV'yi
(+ ground_truth.csv, sadece false-positive orani icin toplam saniye sayisini
bilmek amaciyla) yeniden toplar. Once benchmark_board.py'yi --output ile
calistir (ya da pipeline degistiyse yeniden calistir), sonra bu scripti calistir.

ONEMLI: matplotlib/pandas/seaborn gerektirir - bunlar genelde HEADLESS kartta
degil, PC/WSL'de kurulu olur. Onerilen akis: benchmark_board.py --output'u
kartta/WSL'de calistir, ciktigi CSV'yi (+ ground_truth.csv) PC'ye kopyala,
bu scripti orada calistir.

value_summary()/draw_panel() disariya (alt cizgisiz) acik - full_benchmark_summary_board.py
bu ayni aggregation/plotting mantigini tekrar kullanir.

Output: rk3576_deploy/value_benchmark_table_board.png
"""
import argparse
import os

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from compare_utils import VITAL_FIELDS, load_ground_truth

HERE = os.path.dirname(os.path.abspath(__file__))
sns.set_theme(style="white", font_scale=1.0)


def value_summary(report_path: str, ground_truth_path: str) -> pd.DataFrame:
    """benchmark_board.py'nin --output CSV'sini (time_s,field,expected,
    predicted,status) alan basina bir satira (+ OVERALL) indirger.

    total_expected/correct/wrong/missed dogrudan rapordan gelir (rapordaki
    her satir bu ucunden biri ya da "False Positive"dir - bkz.
    compare_utils.compare_frame). False-positive oraninin paydasi (ground
    truth'un bos oldugu hucre sayisi) raporda YOK (bkz. compare_utils.
    classify_cell - iki tarafi da bos hucreler rapora hic girmiyor), bu
    yuzden ground_truth.csv'den geri hesaplaniyor: total_seconds - total_expected.
    """
    df = pd.read_csv(report_path)
    ground_truth = load_ground_truth(ground_truth_path)
    total_seconds = len(ground_truth)

    rows = []
    for field in VITAL_FIELDS:
        field_df = df[df["field"] == field]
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


def _count_columns(summary: pd.DataFrame) -> list:
    return [c for c in summary.columns if not c.endswith("Rate") and c != "Accuracy"]


def _rate_columns(summary: pd.DataFrame) -> list:
    return [c for c in summary.columns if c.endswith("Rate") or c == "Accuracy"]


def draw_panel(fig, gs_slice, summary: pd.DataFrame, title: str) -> None:
    """PC'deki visualize_results.py::draw_panel ile BIREBIR ayni - bir
    benchmark'in ozetini iki yan yana heatmap olarak (sayilar notr, oran/
    yuzde kolonlari kirmizi-yesil skalada) verilen subplot dilimine cizer."""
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--report", default=os.path.join(HERE, "value_report_board.csv"))
    parser.add_argument("--ground-truth", default=os.path.join(HERE, "ground_truth.csv"))
    parser.add_argument("--output", default=os.path.join(HERE, "value_benchmark_table_board.png"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    value_df = value_summary(args.report, args.ground_truth)
    _save_single(value_df, "RK3576 Value Benchmark", args.output)


if __name__ == "__main__":
    main()
