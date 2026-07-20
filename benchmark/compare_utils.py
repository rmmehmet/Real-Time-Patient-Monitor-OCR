# -*- coding: utf-8 -*-
"""
compare_utils.py
================
Ground truth CSV yukleme + bir frame'in recognized {label: value} sozlugunu
(bkz. roi_merge.build_label_value_output) ground truth ile karsilastirma.

OCR'nin LABEL metni de yanlis okunabildigi icin (orn. "SpO2" -> "SpO7", "HR"
-> "IR"), tam string esitligi yerine en yakin canonical label'a (kucuk edit
distance ile) esleniyor - sadece deger karsilastirmasi TAM (sayisal) esitlik
gerektiriyor.

Bu dosya benchmark/ (PC) ve rk3576_deploy/ (kart) icin AYNI - kart tarafi
kendi kopyasini tutar (rk3576_deploy'un "tek basina calisabilmeli" kurali,
bkz. o klasordeki diger dosyalar) ama mantik birebir aynidir.
"""
import csv
import difflib
import re
from typing import Dict, Optional, Tuple

# Ground truth CSV'deki alan adlari - roi_merge'in urettigi label metniyle
# esletirme icin "canonical" (referans) isimler.
CANONICAL_LABELS = ("HR", "SpO2", "etCO2", "imCO2", "awRR", "Tperi", "Sys.")

# Ground truth CSV kolon adlari (NBP tek "Sys." etiketinden 3 sayiya ayrisir:
# sys/dia "122/80" formatinda, map "(94)" formatinda parantez icinde).
NUMERIC_FIELDS = ("HR", "SpO2", "etCO2", "imCO2", "awRR", "Tperi", "NBP_sys", "NBP_dia", "NBP_map")


def load_ground_truth(csv_path: str) -> Dict[int, Dict[str, str]]:
    """CSV'yi {time_s: {alan: deger_string}} seklinde yukler. Bos hucreler
    (yuklenme ekrani / Tperi'nin periyodik bosalmasi gibi GERCEK "deger yok"
    anlari) None olarak tutulur - bu satirlarda o alan karsilastirmadan
    tamamen haric tutulur (ne basari ne basarisizlik sayilir)."""
    rows: Dict[int, Dict[str, str]] = {}
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            t = int(row["time_s"])
            rows[t] = {k: (v.strip() if v and v.strip() else None) for k, v in row.items() if k != "time_s"}
    return rows


def match_label_to_field(predicted_label: str, min_similarity: float = 0.6) -> Optional[str]:
    """OCR'nin okudugu (muhtemelen kusurlu) label metnini en yakin canonical
    label'a esler (difflib - stdlib, ek bagimlilik yok). Yeterince yakin bir
    esleme yoksa None doner (bu deger karsilastirmaya hic girmez)."""
    matches = difflib.get_close_matches(predicted_label, CANONICAL_LABELS, n=1, cutoff=min_similarity)
    return matches[0] if matches else None


def parse_sys_dia(text: str) -> Optional[Tuple[str, str]]:
    """'122/80' -> ('122', '80'). Format uymuyorsa None."""
    m = re.search(r"(\d+)\s*/\s*(\d+)", text or "")
    if not m:
        return None
    return m.group(1), m.group(2)


def parse_paren_value(text: str) -> Optional[str]:
    """'(94)' -> '94'. Parantez ZORUNLU - aksi halde etCO2/awRR gibi diger
    alanlarin ciplak sayilari (orn. '35', '16') yanlislikla NBP_map sanilabilir
    (recognized_texts o karede taninan HER metni icerdigi icin)."""
    m = re.search(r"\((\d+(?:\.\d+)?)\)", text or "")
    return m.group(1) if m else None


def numeric_equal(expected: str, predicted: str) -> bool:
    """Sayisal karsilastirma - '98.70' == '98.7' gibi bicimsel farklari yok
    sayar, ama gercek deger farkini (98.7 != 98.8) yakalar."""
    try:
        return float(expected) == float(predicted)
    except (TypeError, ValueError):
        return str(expected).strip() == str(predicted).strip()


def extract_predicted_fields(vitals: Dict[str, str], recognized_texts=()) -> Dict[str, str]:
    """Bir frame'in tahmin edilen alanlarini iki kaynaktan derler:

    1. `vitals` - roi_merge.build_label_value_output()'un urettigi
       {label_text: value_text} (label+value BASARIYLA eslestirilmis
       ciftler) - HR/SpO2/etCO2/imCO2/awRR/Tperi buradan gelir.
    2. `recognized_texts` - o karede recognition'in ciktigi TUM metinler
       (eslesmis olsun olmasin - bkz. infer()'in dondurdugu OCRResult listesi
       / rk3576 tarafinda ayni sekilde toplanan metinler). NBP icin bu
       gerekli: "Sys.122/80" ve "(94)" mevcut roi_merge mantiginda genelde
       AYRI birer "passthrough" (eslesmemis) kutu olarak taninir (kirmizi
       grupta boy farki net bir "value" sicramasi olusturmuyor), yani
       `vitals` sozlugunde hic yer almazlar - bu yuzden NBP'yi olcebilmek
       icin ham tanima metinlerinin TAMAMINI regex ile taramak gerekiyor.
       Bu, mevcut roi_merge/pairing mantigina DOKUNMADAN, sistemin GERCEKTE
       ne okudugunu olcmenin tek yolu.

    Returns:
        {canonical_field: value_string} - ground truth ile karsilastirilabilir.
    """
    result: Dict[str, str] = {}

    for label_text, value_text in vitals.items():
        field = match_label_to_field(label_text)
        if field is None or field == "Sys.":
            continue
        result[field] = value_text

    for text in recognized_texts:
        if "NBP_sys" not in result:
            sys_dia = parse_sys_dia(text)
            if sys_dia is not None:
                result["NBP_sys"], result["NBP_dia"] = sys_dia
                continue
        if "NBP_map" not in result:
            map_value = parse_paren_value(text)
            if map_value is not None:
                result["NBP_map"] = map_value

    return result


def compare_frame(predicted_vitals: Dict[str, str], recognized_texts, gt_row: Dict[str, str]) -> Dict[str, dict]:
    """Bir frame'in tahminini (roi_merge ciktisi + ham tanima metinleri) o
    zamana ait ground truth satiriyla karsilastirir.

    Args:
        predicted_vitals: roi_merge.build_label_value_output() ciktisi
            (eslesmis label:value ciftleri).
        recognized_texts: o karede recognition'in ciktigi TUM metinler
            (eslesmis olsun olmasin) - NBP'yi cikarmak icin gerekli, bkz.
            extract_predicted_fields().
        gt_row: load_ground_truth()'un o zaman damgasi icin dondurdugu satir.

    Returns:
        {field: {"expected": ..., "predicted": ..., "match": bool}} - ground
        truth'ta o alan icin deger YOKSA (None, orn. yuklenme ekrani ya da
        Tperi'nin periyodik bosalmasi) o alan sozlukte hic yer almaz - ne
        basari ne basarisizlik olarak sayilir.
    """
    predicted_fields = extract_predicted_fields(predicted_vitals, recognized_texts)
    results = {}
    for field in NUMERIC_FIELDS:
        expected = gt_row.get(field)
        if expected is None:
            continue
        predicted = predicted_fields.get(field)
        match = predicted is not None and numeric_equal(expected, predicted)
        results[field] = {"expected": expected, "predicted": predicted, "match": match}
    return results


def summarize(all_frame_results: Dict[int, Dict[str, dict]]) -> None:
    """Alan basina ve genel dogruluk oranini yazdirir."""
    per_field_total: Dict[str, int] = {}
    per_field_match: Dict[str, int] = {}

    for frame_result in all_frame_results.values():
        for field, outcome in frame_result.items():
            per_field_total[field] = per_field_total.get(field, 0) + 1
            if outcome["match"]:
                per_field_match[field] = per_field_match.get(field, 0) + 1

    print("\n===== BENCHMARK ACCURACY =====\n")
    print(f"{'Field':<10}{'Correct':>10}{'Total':>10}{'Accuracy':>12}")
    overall_total = overall_match = 0
    for field in NUMERIC_FIELDS:
        total = per_field_total.get(field, 0)
        match = per_field_match.get(field, 0)
        if total == 0:
            continue
        overall_total += total
        overall_match += match
        print(f"{field:<10}{match:>10}{total:>10}{match / total * 100:>11.1f}%")

    print(f"\n{'TOPLAM':<10}{overall_match:>10}{overall_total:>10}"
          f"{(overall_match / overall_total * 100) if overall_total else 0:>11.1f}%")
    print(f"\nToplam karsilastirilan kare: {len(all_frame_results)}")
