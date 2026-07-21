# -*- coding: utf-8 -*-
"""
compare_utils.py
================
Ground truth CSV yukleme + bir frame'in recognized {label: value} sozlugunu
(bkz. roi_merge.build_label_value_output) ground truth ile karsilastirma.

NOT (2026-07-21 senkronizasyonu): bu dosya, ana projenin ../benchmark/'daki
DEGERLI (value-only) benchmark metodolojisiyle (value_metrics.py) BIREBIR
ayni mantiga getirildi - eski surum HR/SpO2/etCO2/imCO2/awRR/Tperi/NBP_sys/
NBP_dia/NBP_map (9 alan, NBP 3 ayri sayiya bolunmus, difflib ile bulanik
etiket eslestirmesi) kullaniyordu; artik ayni 7 alan (NBP/Pulse/awRR/etCO2/
SpO2/HR/Tperi, NBP TEK "141/85 (104)" string'i - bkz. roi_merge.
extract_nbp_reading) ve ayni 4 sonuc kategorisi (Correct/Wrong/Missed/
FalsePositive) kullaniliyor, boylece PC ve kart sonuclari BIREBIR AYNI
metrikle karsilastirilabilir. Bulanik label eslestirmesi (difflib) artik
GEREKMIYOR: `vitals` sozlugu zaten canonical alan adiyla (orn. "HR")
aranıyor - eger OCR etiketi "IR" gibi yanlis okumussa vitals["HR"] zaten
yok, bu da doğru sekilde "Missed" sayiliyor (ana projenin ocr_runner.py'siyle
ayni yaklasim).

Bu dosya ../benchmark/ (PC) ile AYNI mantigi kullanir - kart tarafi kendi
kopyasini tutar (rk3576_deploy'un "tek basina calisabilmeli" kurali) ama
pandas/seaborn gibi ek bagimlilik gerektirmeyen, sade (dict tabanli) bir
port'u.
"""
import csv
from typing import Dict, Optional

VITAL_FIELDS = ("NBP", "Pulse", "awRR", "etCO2", "SpO2", "HR", "Tperi")

STATUS_CORRECT = "Correct"
STATUS_WRONG = "Wrong"
STATUS_MISSED = "Missed"
STATUS_FALSE_POSITIVE = "False Positive"


def load_ground_truth(csv_path: str) -> Dict[int, Dict[str, Optional[str]]]:
    """CSV'yi {time_s: {alan: deger_string_veya_None}} seklinde yukler. Bos
    hucreler (yuklenme ekrani / Tperi'nin periyodik bosalmasi gibi GERCEK
    "deger yok" anlari) None olarak tutulur - bu satirlarda o alan
    karsilastirmadan tamamen haric tutulur (ne basari ne basarisizlik
    sayilir)."""
    rows: Dict[int, Dict[str, Optional[str]]] = {}
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            t = int(row["time_s"])
            rows[t] = {
                field: (value.strip() if value and value.strip() else None)
                for field, value in row.items()
                if field != "time_s"
            }
    return rows


def classify_cell(gt_value: Optional[str], predicted_value: Optional[str]) -> Optional[str]:
    """Tek bir (ground_truth, predicted) ciftinin tam-string-esitligiyle
    siniflandirilmasi. Ikisi de bossa None doner (karsilastirmaya girmez -
    o an ekranda GERCEKTEN o deger yoktu)."""
    gt_empty = not gt_value
    pred_empty = not predicted_value
    if gt_empty and pred_empty:
        return None
    if gt_empty:
        return STATUS_FALSE_POSITIVE
    if pred_empty:
        return STATUS_MISSED
    return STATUS_CORRECT if gt_value == predicted_value else STATUS_WRONG


class FieldMetrics:
    """Bir vital (ya da OVERALL toplami) icin biriken sayac. `total_expected`
    sadece ground truth'un gercek bir deger tasidigi hucreleri sayar -
    Accuracy/MissRate'in paydasi budur. `total_negatives`, ground truth'un
    bos oldugu hucreleri sayar (OCR sessiz kalmis olsun ya da halusinasyon
    uretmis olsun) - FalsePositiveRate'in paydasi budur."""

    def __init__(self):
        self.total_expected = 0
        self.correct = 0
        self.wrong = 0
        self.missed = 0
        self.total_negatives = 0
        self.false_positives = 0

    def add(self, gt_value: Optional[str], status: Optional[str]) -> None:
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


def compare_frame(predicted_vitals: Dict[str, str], gt_row: Dict[str, Optional[str]]) -> Dict[str, dict]:
    """Bir frame'in tahminini (roi_merge.build_label_value_output +
    extract_nbp_reading ciktisi, ana projedeki last_vitals ile ayni sekil) o
    zamana ait ground truth satiriyla karsilastirir.

    Returns:
        {field: {"expected": ..., "predicted": ..., "status": ...}} - GT'de
        ve tahminde ikisi de bos olan alanlar sozlukte hic yer almaz (bkz.
        classify_cell).
    """
    results = {}
    for field in VITAL_FIELDS:
        gt_value = gt_row.get(field)
        predicted_value = predicted_vitals.get(field) or None
        status = classify_cell(gt_value, predicted_value)
        if status is None:
            continue
        results[field] = {"expected": gt_value or "", "predicted": predicted_value or "", "status": status}
    return results


def _fmt_pct(value: Optional[float]) -> str:
    return f"{value * 100:.1f}%" if value is not None else "-"


def summarize(all_frame_results: Dict[int, Dict[str, dict]]) -> None:
    """Alan basina ve genel Correct/Wrong/Missed/FalsePositive + Accuracy/
    MissRate/FPRate yazdirir - ../benchmark/value_metrics.py'nin
    print_summary()'siyle AYNI format."""
    field_metrics: Dict[str, FieldMetrics] = {field: FieldMetrics() for field in VITAL_FIELDS}
    overall = FieldMetrics()

    for frame_result in all_frame_results.values():
        for field, outcome in frame_result.items():
            field_metrics[field].add(outcome["expected"], outcome["status"])
            overall.add(outcome["expected"], outcome["status"])

    header = (
        f"{'Vital':<10}{'Expected':>10}{'Correct':>9}{'Wrong':>8}{'Missed':>8}"
        f"{'FalsePos':>10}{'Accuracy':>11}{'MissRate':>11}{'FPRate':>9}"
    )
    print("\n===== BENCHMARK ACCURACY =====\n")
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
    print(f"\nToplam karsilastirilan kare: {len(all_frame_results)}")
