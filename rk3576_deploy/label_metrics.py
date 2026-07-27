# -*- coding: utf-8 -*-
"""
label_metrics.py
================
../pc_pipeline/benchmark/label_metrics.py ile BIREBIR ayni mantik - bu
klasore ozel (compare_utils.VITAL_FIELDS kullanan) kopyasi, rk3576_deploy'un
"tek basina calisabilmeli" kuralina uyar.

LABEL-only benchmark (compare_utils.py'nin VALUE-only benchmark'inin
aksine): OCR pipeline, monitorun her saniye gosterdigi vital ADINI dogru
taniyor mu - yaninda yazan sayi dogru olsun olmasin?

Ground truth sadece bir label'in NE ZAMAN gorunur olmasi gerektigini soyler
(ground_truth.csv'nin hangi kolonu o saniye bos degilse - bkz. compare_utils.
load_ground_truth) - beklenen label metni o kolonun kendi adidir. Karsilastirilan
sey, ocr_runner_board.run_raw_vitals_per_second()'in o saniye tanidigi HAM
label metni (recognize_and_merge()'in dondurdugu vitals sozlugunun anahtarlari).

Iki bagimsiz degerlendirme modu (PC ile ayni):

    Mode 1 - Raw accuracy: normalize etmeden tam string eslesmesi.
    Mode 2 - Canonical accuracy: ham label once en yakin 7 gecerli vital
        adina normalize edilir (RapidFuzz, >=80 benzerlik), altindaysa
        "Unknown".

Her iki modun paylastigi tek hizalama adimi: saniye basina, her beklenen
alani metinsel olarak en yakin ham tahmin edilen label ile greedy, bire-bir
eslestir (RapidFuzz skoru, en yuksekten, roi_merge.match_labels_with_values()'
un pixel mesafesi yerine string benzerligi kullanan ayni mantigi).
"""
import csv
from dataclasses import dataclass
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

from rapidfuzz import fuzz, process

from compare_utils import VITAL_FIELDS

CANONICAL_MATCH_THRESHOLD = 80.0

STATUS_CORRECT = "Correct"
STATUS_WRONG = "Wrong"
STATUS_MISSING = "Missing"
STATUS_UNKNOWN = "Unknown"


def align_labels(expected_fields: Sequence[str], predicted_labels: Sequence[str]) -> Dict[str, Optional[str]]:
    """Greedy nearest-first, one-to-one pairing between this second's
    expected fields and its raw predicted labels, by RapidFuzz string
    similarity."""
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


def canonicalize_label(
    raw_label: str,
    valid_labels: Sequence[str] = VITAL_FIELDS,
    threshold: float = CANONICAL_MATCH_THRESHOLD,
) -> Optional[str]:
    """Best RapidFuzz match for `raw_label` among `valid_labels`, or None
    ("Unknown") if even the best match scores below `threshold`."""
    best = process.extractOne(raw_label, valid_labels, scorer=fuzz.ratio)
    if best is None or best[1] < threshold:
        return None
    return best[0]


def raw_verdict(expected_field: str, predicted_label: Optional[str]) -> str:
    """Mode 1: exact string match, no normalization."""
    if predicted_label is None:
        return STATUS_MISSING
    return STATUS_CORRECT if predicted_label == expected_field else STATUS_WRONG


def canonical_verdict(expected_field: str, predicted_label: Optional[str]) -> str:
    """Mode 2: normalize predicted_label to its closest valid vital name
    first, then compare."""
    if predicted_label is None:
        return STATUS_MISSING
    canonical = canonicalize_label(predicted_label)
    if canonical is None:
        return STATUS_UNKNOWN
    return STATUS_CORRECT if canonical == expected_field else STATUS_WRONG


@dataclass
class LabelFieldMetrics:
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
    (raw_verdict or canonical_verdict) to every expected field."""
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
    with open(report_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["time_s", "vital_name", "expected_label", "predicted_label", "status"])
        writer.writeheader()
        writer.writerows(rows)
