# -*- coding: utf-8 -*-
"""
gt_loader.py
============
Loads a per-second, manually-verified ground truth CSV (see
benchmark/ground_truth_manual.csv) into {time_s: {field: value_or_None}}.

CSV format:
    time_s,NBP,Pulse,awRR,etCO2,SpO2,HR,Tperi
    0,,,,,,,
    3,,,,,100,,
    15,122/80 (94),78,16,35,100,78,98.7

Blank cells become None - a real "no reading yet" moment (paused screen,
mid-measurement NBP, etc.), not a value to compare against.
"""
import csv
from typing import Dict, Optional


def load_ground_truth(csv_path: str) -> Dict[int, Dict[str, Optional[str]]]:
    """Returns {time_s: {field_name: value_or_None}}, one row per second."""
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
