# -*- coding: utf-8 -*-
"""
gt_loader.py
============
Loads the per-second, manually-verified ground truth CSV into
{time_s: {field: value_or_None}}. Same CSV, same schema as the original
pc_pipeline/ project's benchmark (columns: time_s,NBP,Pulse,awRR,etCO2,
SpO2,HR,Tperi) - this file is a straight port, not a rewrite, since the
format itself is pipeline-agnostic.
"""
import csv
from typing import Dict, Optional


def load_ground_truth(csv_path: str) -> Dict[int, Dict[str, Optional[str]]]:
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
