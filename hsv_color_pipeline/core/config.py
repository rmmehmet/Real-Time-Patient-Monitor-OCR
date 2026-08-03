# -*- coding: utf-8 -*-
"""
config.py
=========
Project configuration settings, including video source, OCR backend selection, and display options.
"""

from dataclasses import dataclass, field
from typing import Dict, Tuple

@dataclass
class OCRConfig:
    # --- Video Source ---
    video_path: str = r"C:/Users/mehmet/Desktop/real-time-ocr/media/MH Vitals.mp4"
    # RK3576 uzerinde canli kamera icin ornek: video_path = 0  (int index)
    process_every_n_frames: int = 1

    # --- OCR Backend Selection ---
    backend: str = "paddle"  # "paddle" | "rknn"

    # --- PaddleOCR Backend Settings ---
    lang: str = "en"
    use_angle_cls: bool = False
    rec_batch_num: int = 16
    det_db_unclip_ratio: float = 3.0  # DB box padding - see ocr_backend/paddle_backend.py's DEFAULT_DET_DB_UNCLIP_RATIO docstring
    det_db_box_thresh: float = 0.6    # DB box detection threshold (PaddleOCR's own default) - see ocr_backend/paddle_backend.py's DEFAULT_DET_DB_BOX_THRESH docstring for why this isn't lowered

    # --- RKNN Backend Settings ---
    rknn_det_model_path: str = ""   # e.g., "models/ch_PP-OCRv4_det.rknn"
    rknn_rec_model_path: str = ""   # e.g., "models/ch_PP-OCRv4_rec.rknn"
    rknn_rec_char_dict_path: str = ""  # Character dictionary for recognition output
    rknn_target: str = "rk3576"     # rknn-toolkit2 export/runtime target (rk3566/rk3568/rk3588/rk3576)
    rknn_core_mask: str = "AUTO"    # NPU core selection: "AUTO" | "0" | "1" | "2"

    # --- Display Options ---
    display: bool = True            # If True, show GUI window with annotated output; if False, run headless (e.g., on SBC).
    save_output_path: str = ""      # If set, save annotated output to this .mp4 file (e.g., "output.mp4").
    window_name: str = "OCR - Det+Rec with color mask"

    # --- Screen Change Detection (OCR-based) ---
    # See docs/superpowers/specs/2026-07-27-screen-change-detection-design.md
    screen_tracking_enabled: bool = True  # False = today's always-full-detect behavior (safety fallback)
    screen_change_check_interval_sec: float = 5.0
    expected_labels: Tuple[str, ...] = ("HR", "Pulse", "SpO2", "NBP", "etCO2", "awRR", "Tperi")
    label_match_quorum_ratio: float = 0.7      # verification: fraction of reference labels that must still match
    label_similarity_threshold: float = 0.75   # Levenshtein similarity ratio for fuzzy label-name matching
    label_position_tolerance_px: float = 40.0  # verification: max center-point drift, in pixels


CHANNEL_DRAW_COLOR: Dict[str, Tuple[int, int, int]] = {
    "green": (0, 255, 0),
    "yellow": (0, 255, 255),
    "white": (255, 255, 255),
    "red": (0, 0, 255),
    "unknown": (180, 180, 180),
}

ACTIVE_CHANNELS_DEFAULT: Dict[str, bool] = {
    "green": True,
    "yellow": True,
    "white": True,
    "red": True,
}

# Key mappings for toggling color channels (only meaningful when GUI is enabled and display is on).
# Same add/remove toggle behavior as before (main.py just flips active_channels[channel]) -
# keys 1-4 cover green/yellow/white/red.

KEY_TO_CHANNEL = {
    ord("1"): "green",
    ord("2"): "yellow",
    ord("3"): "white",
    ord("4"): "red",
}
