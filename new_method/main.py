# -*- coding: utf-8 -*-
"""
main.py
=======
Faz A CLI entry point: python main.py --video "path/to/video.mp4"
Runs the full-detect pipeline frame by frame, printing {vital: value} once
per second. Display is on by default (a text overlay panel, since
FrameResult carries no per-vital bbox in Faz A - see core/annotate.py);
pass --no-display for the original headless/benchmark-driver behavior.
Still no save-to-file option (Faz B territory, alongside screen tracking).
"""
import argparse
import os
import sys
import time
import warnings

warnings.filterwarnings("ignore")

# See pytest.ini's comment (Task 1) for why BOTH of these are needed: every
# role_classifier/ submodule imports its siblings as bare absolute imports.
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, "core"))
sys.path.insert(0, os.path.join(_HERE, "core", "role_classifier"))

import cv2

from annotate import draw_status_line, draw_vitals_panel
from pipeline import VitalsPipeline
from video_source import VideoSource

WINDOW_NAME = "new_method - Faz A"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", required=True, help="Video file, camera index, or RTSP URL")
    parser.add_argument("--every-n", type=int, default=1, help="Process every N frames")
    parser.add_argument("--no-display", action="store_true", help="Headless: no GUI window, print only")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    video_path = int(args.video) if str(args.video).isdigit() else args.video
    display = not args.no_display

    if display:
        cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)

    pipeline = VitalsPipeline()
    frame_index = 0
    prev_time = time.time()
    try:
        with VideoSource(video_path) as video:
            while True:
                ok, frame = video.read()
                if not ok:
                    break
                frame_index += 1
                if frame_index % args.every_n != 0:
                    continue
                result = pipeline.process_frame(frame)
                readable = {k: v["value"] for k, v in result.vitals.items()}
                print(f"frame={frame_index} vitals={readable}")

                if display:
                    now = time.time()
                    fps = 1.0 / max(now - prev_time, 1e-6)
                    prev_time = now
                    output = frame.copy()
                    draw_vitals_panel(output, result.vitals)
                    draw_status_line(output, f"FPS: {fps:.1f}")
                    cv2.imshow(WINDOW_NAME, output)
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord("q"):
                        break
    finally:
        pipeline.close()
        if display:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
