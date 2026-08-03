# -*- coding: utf-8 -*-
"""
label_metrics.py
================
LABEL-only benchmark (as opposed to value_metrics.py's VALUE-only
benchmark): does the OCR pipeline recognize the right vital NAME for each
second the monitor displays one, regardless of whether the accompanying
number is also correct?

Ground truth only tells us WHEN a label should be visible (whichever of its
columns is non-empty that second - see gt_loader.py) - the expected label
text itself is just that column's own name (GT never records a separate
"how the label should be misspelled" field). What we compare against is the
RAW label text ocr_runner.run_ocr_labels_per_second() recognized that
second, via backend.last_vitals' keys.

Two independent evaluation modes:

    Mode 1 - Raw accuracy: exact string match, no normalization at all.
        "HR" vs "HR" -> Correct. "HR" vs "IR" -> Wrong. Nothing produced
        -> Missing.

    Mode 2 - Canonical accuracy: the raw label is normalized with the exact
        same function the real classifier uses at runtime -
        core/role_classifier/canonical_labels.normalize_label (full alias
        table, lowercased/space-stripped comparison, threshold from
        config.settings.SETTINGS.label_normalize_threshold) - not a
        separate, cruder approximation of it. An earlier version of this
        module had its own inline canonicalize_label() (case-sensitive, no
        alias table, no space-stripping, a different hardcoded threshold);
        it silently graded the classifier against a stricter ruler than the
        classifier actually uses, which understated real accuracy on any
        label the alias table or lowercasing would have caught (e.g. "**
        Tperi" - the real classifier normalizes it to "Tperi" at 83.3
        similarity, but the old benchmark-only canonicalizer scored it 76.9
        and called it "Unknown"). Below the real threshold it's "Unknown"
        (OCR produced text that doesn't resemble any real vital name at all
        - distinct from "Wrong", which means it resembled a DIFFERENT real
        vital than the one expected).

Both modes share one alignment step: per second, greedily pair each
expected field with whichever raw predicted label is textually closest to
it (RapidFuzz score, highest first, one-to-one) - the same greedy
nearest-first, one-to-one approach roi_merge.match_labels_with_values()
uses for label/value pairing, just over string similarity instead of pixel
distance. An expected field left unpaired (no predicted label available
that second) is "Missing" in both modes. This alignment only decides WHICH
predicted label is being judged against WHICH expected field - the actual
Correct/Wrong/Unknown verdict is entirely mode-specific (see raw_verdict/
canonical_verdict below).
"""
import csv
from dataclasses import dataclass
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

from rapidfuzz import fuzz

from canonical_labels import normalize_label
from config.settings import load_expected_vitals
from value_metrics import VITAL_FIELDS

EXPECTED_VITALS = load_expected_vitals()

STATUS_CORRECT = "Correct"
STATUS_WRONG = "Wrong"
STATUS_MISSING = "Missing"
STATUS_UNKNOWN = "Unknown"


def align_labels(expected_fields: Sequence[str], predicted_labels: Sequence[str]) -> Dict[str, Optional[str]]:
    """Greedy nearest-first, one-to-one pairing between this second's
    expected fields and its raw predicted labels, by RapidFuzz string
    similarity. An identical string always scores 100, so exact matches are
    always picked first regardless of what else is on screen that second.
    An expected field with no predicted label left over maps to None.
    """
    pairs: Dict[str, Optional[str]] = {field: None for field in expected_fields}
    if not expected_fields or not predicted_labels:
        return pairs

    candidates = [
        (fuzz.ratio(expected, predicted), ei, pi)
        for ei, expected in enumerate(expected_fields)
        for pi, predicted in enumerate(predicted_labels)
    ]
    candidates.sort(key=lambda c: -c[0])

    matched_expected, matched_predicted = set(), set()
    for _score, ei, pi in candidates:
        if ei in matched_expected or pi in matched_predicted:
            continue
        matched_expected.add(ei)
        matched_predicted.add(pi)
        pairs[expected_fields[ei]] = predicted_labels[pi]

    return pairs


def raw_verdict(expected_field: str, predicted_label: Optional[str]) -> str:
    """Mode 1: exact string match, no normalization."""
    if predicted_label is None:
        return STATUS_MISSING
    return STATUS_CORRECT if predicted_label == expected_field else STATUS_WRONG


def canonical_verdict(expected_field: str, predicted_label: Optional[str]) -> str:
    """Mode 2: normalize predicted_label with the real classifier's own
    normalize_label(), then compare - see module docstring for why this
    must be the production function, not a separate approximation."""
    if predicted_label is None:
        return STATUS_MISSING
    canonical = normalize_label(predicted_label, EXPECTED_VITALS)
    if canonical is None:
        return STATUS_UNKNOWN
    return STATUS_CORRECT if canonical == expected_field else STATUS_WRONG


@dataclass
class LabelFieldMetrics:
    """Running tally for one vital (or the OVERALL aggregate). `unknown`
    stays 0 forever under Mode 1 (raw_verdict never produces it) - it only
    becomes meaningful under Mode 2."""

    total_expected: int = 0
    correct: int = 0
    wrong: int = 0
    missing: int = 0
    unknown: int = 0

    def add(self, status: str) -> None:
        self.total_expected += 1
        if status == STATUS_CORRECT:
            self.correct += 1
        elif status == STATUS_WRONG:
            self.wrong += 1
        elif status == STATUS_MISSING:
            self.missing += 1
        elif status == STATUS_UNKNOWN:
            self.unknown += 1

    @property
    def accuracy(self) -> Optional[float]:
        return self.correct / self.total_expected if self.total_expected else None


def compare_labels(
    ground_truth: Mapping[int, Mapping[str, Optional[str]]],
    raw_predictions: Mapping[int, Mapping[str, str]],
    verdict_fn,
    fields: Sequence[str] = VITAL_FIELDS,
) -> Tuple[List[dict], Dict[str, LabelFieldMetrics], LabelFieldMetrics]:
    """Runs the shared per-second alignment, then applies `verdict_fn`
    (raw_verdict or canonical_verdict) to every expected field. Returns the
    same (rows, field_metrics, overall) shape both modes' CLI wrappers use.
    """
    field_metrics = {field: LabelFieldMetrics() for field in fields}
    overall = LabelFieldMetrics()
    rows: List[dict] = []

    for t in sorted(ground_truth.keys()):
        gt_row = ground_truth[t]
        expected_fields = [field for field in fields if gt_row.get(field) is not None]
        if not expected_fields:
            continue

        predicted_row = raw_predictions.get(t, {})
        aligned = align_labels(expected_fields, list(predicted_row.keys()))

        for field in expected_fields:
            predicted_label = aligned[field]
            status = verdict_fn(field, predicted_label)

            field_metrics[field].add(status)
            overall.add(status)
            rows.append({
                "time_s": t,
                "vital_name": field,
                "expected_label": field,
                "predicted_label": predicted_label or "",
                "status": status,
            })

    return rows, field_metrics, overall


def _fmt_pct(value: Optional[float]) -> str:
    return f"{value * 100:.1f}%" if value is not None else "-"


def print_summary(title: str, field_metrics: Dict[str, LabelFieldMetrics], overall: LabelFieldMetrics, show_unknown: bool) -> None:
    """Prints a fixed-width benchmark summary table. `show_unknown` adds the
    Unknown column (Mode 2 only) - Mode 1's raw_verdict never sets it."""
    print(f"\n=== {title} ===")

    if show_unknown:
        header = f"{'Vital':<10}{'Expected':>10}{'Correct':>9}{'Wrong':>8}{'Unknown':>9}{'Missing':>9}{'Accuracy':>11}"
    else:
        header = f"{'Vital':<10}{'Expected':>10}{'Correct':>9}{'Wrong':>8}{'Missing':>9}{'Accuracy':>11}"
    print(header)
    print("-" * len(header))

    for field, m in field_metrics.items():
        if show_unknown:
            print(
                f"{field:<10}{m.total_expected:>10}{m.correct:>9}{m.wrong:>8}"
                f"{m.unknown:>9}{m.missing:>9}{_fmt_pct(m.accuracy):>11}"
            )
        else:
            print(
                f"{field:<10}{m.total_expected:>10}{m.correct:>9}{m.wrong:>8}"
                f"{m.missing:>9}{_fmt_pct(m.accuracy):>11}"
            )

    print("-" * len(header))
    if show_unknown:
        print(
            f"{'OVERALL':<10}{overall.total_expected:>10}{overall.correct:>9}{overall.wrong:>8}"
            f"{overall.unknown:>9}{overall.missing:>9}{_fmt_pct(overall.accuracy):>11}"
        )
    else:
        print(
            f"{'OVERALL':<10}{overall.total_expected:>10}{overall.correct:>9}{overall.wrong:>8}"
            f"{overall.missing:>9}{_fmt_pct(overall.accuracy):>11}"
        )


def write_report(rows: List[dict], report_path: str) -> None:
    """Writes the detailed per-cell CSV report: time_s, vital_name,
    expected_label, predicted_label, status."""
    with open(report_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["time_s", "vital_name", "expected_label", "predicted_label", "status"])
        writer.writeheader()
        writer.writerows(rows)
