# -*- coding: utf-8 -*-
"""
value_metrics.py
================
Cell-level comparison + accuracy metrics for the VALUE-only benchmark (see
value_benchmark.py). Deliberately has no notion of "label" yet - dict keys
from the OCR pipeline are already the normalized vital name (roi_merge's
_normalize_label_text/build_label_value_output already did that job), so
this module only ever compares the two value strings for a given
(time_s, vital_name) cell.

Label benchmarking (e.g. did the pipeline recognize "HR" as "HR" and not
"IR"/"1R"?) is a separate, not-yet-implemented axis - it would need the raw
recognized label text (not just the already-normalized dict key), which
ocr_runner.py doesn't currently return. Keeping that concern out of
FieldMetrics/classify_cell here means adding it later is a new function
alongside these, not a rewrite of them.

Four possible outcomes for a cell where GT or predicted (or both) are
non-empty:
    Correct         - GT has a value, predicted matches it exactly
    Wrong           - GT has a value, predicted has a different value
    Missed          - GT has a value, predicted is empty
    False Positive  - GT is empty, predicted has a value (OCR hallucinated
                      a reading where the monitor genuinely showed none)
A cell where both are empty is ignored entirely - it isn't a benchmark
opportunity, since there's nothing the OCR was supposed to catch.
"""
import csv
from dataclasses import dataclass
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

VITAL_FIELDS = ("NBP", "Pulse", "awRR", "etCO2", "SpO2", "HR", "Tperi")

STATUS_CORRECT = "Correct"
STATUS_WRONG = "Wrong"
STATUS_MISSED = "Missed"
STATUS_FALSE_POSITIVE = "False Positive"


def classify_cell(gt_value: Optional[str], predicted_value: Optional[str]) -> Optional[str]:
    """Exact-string-match classification of one (ground_truth, predicted)
    pair. Returns None for a both-empty cell (ignored, not benchmarked)."""
    gt_empty = not gt_value
    pred_empty = not predicted_value
    if gt_empty and pred_empty:
        return None
    if gt_empty:
        return STATUS_FALSE_POSITIVE
    if pred_empty:
        return STATUS_MISSED
    return STATUS_CORRECT if gt_value == predicted_value else STATUS_WRONG


@dataclass
class FieldMetrics:
    """Running tally for one vital (or the OVERALL aggregate across all of
    them). `total_expected` only counts cells where GT had a value - that's
    the denominator accuracy/miss_rate are defined against, per the
    benchmark spec. `total_negatives` counts cells where GT was empty
    (whether OCR correctly stayed silent or hallucinated a value) - that's
    the denominator false_positive_rate is defined against, since a false
    positive is only meaningful relative to how often a negative case
    actually occurred.
    """

    total_expected: int = 0
    correct: int = 0
    wrong: int = 0
    missed: int = 0
    total_negatives: int = 0
    false_positives: int = 0

    def add(self, gt_value: Optional[str], status: Optional[str]) -> None:
        """Folds one classified cell into the running tally. `status` may
        be None (both empty, ignored) - still counted toward
        total_negatives if GT was empty, but affects nothing else."""
        if not gt_value:
            self.total_negatives += 1
            if status == STATUS_FALSE_POSITIVE:
                self.false_positives += 1
            return

        self.total_expected += 1
        if status == STATUS_CORRECT:
            self.correct += 1
        elif status == STATUS_WRONG:
            self.wrong += 1
        elif status == STATUS_MISSED:
            self.missed += 1

    @property
    def accuracy(self) -> Optional[float]:
        return self.correct / self.total_expected if self.total_expected else None

    @property
    def miss_rate(self) -> Optional[float]:
        return self.missed / self.total_expected if self.total_expected else None

    @property
    def false_positive_rate(self) -> Optional[float]:
        return self.false_positives / self.total_negatives if self.total_negatives else None


def compare_all(
    ground_truth: Mapping[int, Mapping[str, Optional[str]]],
    predictions: Mapping[int, Mapping[str, str]],
    fields: Sequence[str] = VITAL_FIELDS,
) -> Tuple[List[dict], Dict[str, FieldMetrics], FieldMetrics]:
    """Compares every (time_s, field) cell across the whole ground truth.

    Returns:
        rows: one dict per non-ignored cell - {time_s, vital_name,
            ground_truth, predicted, status} - ready for write_report().
        field_metrics: {field_name: FieldMetrics}, one per vital in `fields`.
        overall: a FieldMetrics aggregated across every field.
    """
    field_metrics = {field: FieldMetrics() for field in fields}
    overall = FieldMetrics()
    rows: List[dict] = []

    for t in sorted(ground_truth.keys()):
        gt_row = ground_truth[t]
        pred_row = predictions.get(t, {})
        for field in fields:
            gt_value = gt_row.get(field)
            predicted_value = pred_row.get(field) or None
            status = classify_cell(gt_value, predicted_value)

            field_metrics[field].add(gt_value, status)
            overall.add(gt_value, status)

            if status is not None:
                rows.append({
                    "time_s": t,
                    "vital_name": field,
                    "ground_truth": gt_value or "",
                    "predicted": predicted_value or "",
                    "status": status,
                })

    return rows, field_metrics, overall


def _fmt_pct(value: Optional[float]) -> str:
    return f"{value * 100:.1f}%" if value is not None else "-"


def print_summary(field_metrics: Dict[str, FieldMetrics], overall: FieldMetrics) -> None:
    """Prints a fixed-width benchmark summary table to stdout."""
    header = (
        f"{'Vital':<10}{'Expected':>10}{'Correct':>9}{'Wrong':>8}{'Missed':>8}"
        f"{'FalsePos':>10}{'Accuracy':>11}{'MissRate':>11}{'FPRate':>9}"
    )
    print(header)
    print("-" * len(header))

    for field, m in field_metrics.items():
        print(
            f"{field:<10}{m.total_expected:>10}{m.correct:>9}{m.wrong:>8}{m.missed:>8}"
            f"{m.false_positives:>10}{_fmt_pct(m.accuracy):>11}{_fmt_pct(m.miss_rate):>11}"
            f"{_fmt_pct(m.false_positive_rate):>9}"
        )

    print("-" * len(header))
    print(
        f"{'OVERALL':<10}{overall.total_expected:>10}{overall.correct:>9}{overall.wrong:>8}"
        f"{overall.missed:>8}{overall.false_positives:>10}{_fmt_pct(overall.accuracy):>11}"
        f"{_fmt_pct(overall.miss_rate):>11}{_fmt_pct(overall.false_positive_rate):>9}"
    )


def write_report(rows: List[dict], report_path: str) -> None:
    """Writes the detailed per-cell CSV report: time_s, vital_name,
    ground_truth, predicted, status. Rows are already time-ordered by
    compare_all()."""
    with open(report_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["time_s", "vital_name", "ground_truth", "predicted", "status"])
        writer.writeheader()
        writer.writerows(rows)
