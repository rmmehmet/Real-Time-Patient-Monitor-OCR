# -*- coding: utf-8 -*-
"""
main.py
=======
Entry point: parse CLI args into an OCRConfig, then hand off to app.run().

Usage on RK3576 (RKNN backend, headless / no display):
    python main.py --backend rknn --video 0 --no-display \
        --det-model models/det.rknn --rec-model models/rec.rknn \
        --char-dict models/ppocr_keys_v1.txt --save output.mp4

Keyboard controls (only meaningful when display=True):
    1-4   -> toggle color channels (green/yellow/white/red)
    space -> pause/resume
    q     -> quit
"""

from app import run
from cli import parse_args


def main() -> None:
    run(parse_args())


if __name__ == "__main__":
    main()
