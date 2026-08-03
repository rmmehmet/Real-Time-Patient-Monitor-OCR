# -*- coding: utf-8 -*-
"""
cli.py
======
Command-line argument parsing into an OCRConfig. Split out of main.py so
main.py stays a thin entry point.
"""

import argparse

from config import OCRConfig


def parse_args() -> OCRConfig:
    parser = argparse.ArgumentParser(description="Real-time OCR with detection and recognition, with color mask overlay.")
    parser.add_argument("--video", default=None, help="Video file, camera index, or RTSP URL")
    parser.add_argument("--backend", choices=["paddle", "rknn"], default=None)
    parser.add_argument("--no-display", action="store_true", help="Do not open GUI window (headless/SBC)")
    parser.add_argument(
        "--no-screen-tracking", action="store_true",
        help="Disable OCR-based screen change detection/tracking (safety kill-switch: always full-detect every frame)",
    )
    parser.add_argument("--save", default=None, help="Save annotated output to this .mp4 file")
    parser.add_argument("--every-n", type=int, default=None, help="Process every N frames (default: 1)")
    # for RKNN backend, specify model paths and char dict
    parser.add_argument("--det-model", default=None, help="RKNN detection model path (.rknn)")
    parser.add_argument("--rec-model", default=None, help="RKNN recognition model path (.rknn)")
    parser.add_argument("--char-dict", default=None, help="Recognition model for character dictionary path (.txt)")

    args = parser.parse_args()
    config = OCRConfig()

    if args.video is not None:
        # camera index is an integer, video file or RTSP URL is a string
        config.video_path = int(args.video) if args.video.isdigit() else args.video
    if args.backend is not None:
        config.backend = args.backend
    if args.no_display:
        config.display = False
    if args.no_screen_tracking:
        config.screen_tracking_enabled = False
    if args.save is not None:
        config.save_output_path = args.save
    if args.every_n is not None:
        config.process_every_n_frames = args.every_n
    if args.det_model is not None:
        config.rknn_det_model_path = args.det_model
    if args.rec_model is not None:
        config.rknn_rec_model_path = args.rec_model
    if args.char_dict is not None:
        config.rknn_rec_char_dict_path = args.char_dict

    return config
