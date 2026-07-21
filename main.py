# -*- coding: utf-8 -*-
"""
main.py
=======
Entry point: reads the configuration, sets up the backend, 
and runs the video/camera loop.

Usage on RK3576 (RKNN backend, headless / no display):
    python main.py --backend rknn --video 0 --no-display \
        --det-model models/det.rknn --rec-model models/rec.rknn \
        --char-dict models/ppocr_keys_v1.txt --save output.mp4

Keyboard controls (only meaningful when display=True):
    1-4   -> toggle color channels (green/yellow/white/red)
    space -> pause/resume
    q     -> quit
"""

import argparse
import time

import cv2

from config import OCRConfig, ACTIVE_CHANNELS_DEFAULT, KEY_TO_CHANNEL
from frame_prefetcher import FramePrefetcher
from ocr_backend import get_backend
from pipeline import OCRPipeline
from profiler import FrameProfiler
from video_source import VideoSource
from annotate import draw_status_overlay


def parse_args() -> OCRConfig:
    parser = argparse.ArgumentParser(description="Real-time OCR with detection and recognition, with color mask overlay.")
    parser.add_argument("--video", default=None, help="Video file, camera index, or RTSP URL")
    parser.add_argument("--backend", choices=["paddle", "rknn"], default=None)
    parser.add_argument("--no-display", action="store_true", help="Do not open GUI window (headless/SBC)")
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

def main() -> None:
    config = parse_args()

    print(f"OCR model loading (backend={config.backend})...")
    backend = get_backend(config)
    backend.warmup()

    # Attached after warmup() so the dummy warmup inference isn't counted.
    # blank_line_after just groups the printed report visually (Detection/
    # Recognition/merge stages), it doesn't affect what is measured.
    profiler = FrameProfiler(
        print_every_n_frames=1,
        blank_line_after=("Frame Capture", "Mask Combine", "Detection Postprocess",
                           "Crop Text Regions", "Recognition Decode", "OCR Result Merge"),
    )
    backend.attach_profiler(profiler)

    pipeline = OCRPipeline(backend)

    active_channels = dict(ACTIVE_CHANNELS_DEFAULT)
    paused = False
    frame_index = 0
    prev_time = time.time()
    writer = None

    with VideoSource(config.video_path) as video:
        if config.display:
            cv2.namedWindow(config.window_name, cv2.WINDOW_NORMAL)

        if config.save_output_path:
            w, h = video.frame_size
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(config.save_output_path, fourcc, video.fps or 25.0, (w, h))

        # Reads ahead + builds HSV masks on a background thread, one frame at
        # a time, so that CPU work for frame N+1 overlaps with frame N's
        # GPU-bound OCR inference instead of the two running strictly back
        # to back (see frame_prefetcher.py's module docstring - confirmed by
        # profiling that main()'s loop was previously fully sequential, GPU
        # idle during every CPU stage and vice versa). `lambda: paused`
        # always reads the *current* value of the outer `paused` variable
        # (Python closures capture the variable, not its value at lambda-
        # creation time), so the prefetcher's own read-loop mirrors the exact
        # same "don't read while paused" behavior main() had before.
        prefetcher = FramePrefetcher(video, active_channels, is_paused=lambda: paused).start()
        masks = None
        combined = None

        try:
            while True:
                if not paused:
                    with profiler.measure("Frame Capture"):
                        item = prefetcher.get()
                    if item is None:
                        print("Video finished or camera disconnected.")
                        break
                    frame, masks, combined = item
                    frame_index += 1

                if not paused and frame_index % config.process_every_n_frames == 0:
                    output, _ = pipeline.process_frame(frame, active_channels, profiler, masks=masks, combined=combined)
                else:
                    output = frame.copy()

                now = time.time()
                fps = 1.0 / max(now - prev_time, 1e-6)
                prev_time = now
                status = "PAUSED" if paused else f"FPS: {fps:.1f}"
                with profiler.measure("Visualization"):
                    draw_status_overlay(output, status, active_channels)

                with profiler.measure("Video Write"):
                    if writer is not None:
                        writer.write(output)

                if not paused:
                    profiler.end_frame()
                    # Additive only: backend.last_vitals is the clean
                    # {label: value} reading (see roi_merge.py), separate from
                    # the List[OCRResult] used above for the video overlay -
                    # printed here just to make it visible/verifiable.
                    if getattr(backend, "last_vitals", None):
                        print(f"Vitals: {backend.last_vitals}")

                if config.display:
                    cv2.imshow(config.window_name, output)
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord("q"):
                        break
                    elif key == ord(" "):
                        paused = not paused
                    elif key in KEY_TO_CHANNEL:
                        channel = KEY_TO_CHANNEL[key]
                        active_channels[channel] = not active_channels[channel]
        finally:
            prefetcher.stop()
            if writer is not None:
                writer.release()
            if config.display:
                cv2.destroyAllWindows()
            backend.close()
            profiler.print_summary()

if __name__ == "__main__":
    main()