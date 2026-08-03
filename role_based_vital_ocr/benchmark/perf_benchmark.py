# -*- coding: utf-8 -*-
"""
perf_benchmark.py
==================
Measures the pipeline's real-world throughput using the SAME threaded
producer/consumer architecture main.py runs (not the single-threaded,
seek-per-second sampling ocr_runner.py uses for the accuracy benchmarks -
that would only measure raw per-frame OCR speed, not the pipeline overlap
main.py actually gets, nor screen tracking's cross-frame state, which needs
real sequential decoding to mean anything - see ocr_runner.py's own
docstring for why it deliberately stays screen_tracking_enabled=False).

Runs the given video end to end (every frame, unless --every-n says
otherwise), headless - no display/save/keyboard, main.py's loop with the
GUI trimmed out.

Output (in benchmark/):
    perf_summary.csv           (--no-screen-tracking)  - baseline
    perf_summary_tracking.csv  (default)                - tracking enabled

Usage:
    python perf_benchmark.py --no-screen-tracking --summary perf_summary.csv
    python perf_benchmark.py --summary perf_summary_tracking.csv
"""
import argparse
import csv
import os
import queue
import sys
import threading
import time
import warnings

warnings.filterwarnings("ignore")

_NEW_METHOD_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _NEW_METHOD_ROOT)
sys.path.insert(0, os.path.join(_NEW_METHOD_ROOT, "core"))
sys.path.insert(0, os.path.join(_NEW_METHOD_ROOT, "core", "role_classifier"))

import cv2

from pipeline import VitalsPipeline, decide_frame_kind

_STOP = object()


def _producer_loop(cap, pipeline, process_every_n_frames, work_queue, max_frames=None):
    """Same shape as main.py's _producer_loop, trimmed of stop_event/pause
    handling - this is a fixed-length, headless batch run, nothing external
    can pause or quit it mid-run. `max_frames` caps the run's LENGTH (real
    per-frame work stays every-n=1-equivalent, unlike raising every-n, which
    would skew the FPS comparison by skipping more real work) - useful to
    keep a baseline-vs-tracking comparison practical without waiting for
    the always-full-detect baseline to grind through the entire video."""
    frame_index = 0
    while max_frames is None or frame_index < max_frames:
        ok, frame = cap.read()
        if not ok:
            break
        frame_index += 1

        if frame_index % process_every_n_frames == 0:
            kind = decide_frame_kind(pipeline.tracker_state)
            if kind in ("full", "verify"):
                pending = (kind, pipeline.detect(frame))
            else:  # "tracking"
                pending = (kind, None)
        else:
            pending = None
        work_queue.put((frame, pending))
    work_queue.put(_STOP)


def _run(video_path: str, process_every_n_frames: int, screen_tracking_enabled: bool, max_frames=None):
    pipeline = VitalsPipeline(screen_tracking_enabled=screen_tracking_enabled)
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Video acilamadi: {video_path}")

    work_queue = queue.Queue(maxsize=1)
    producer = threading.Thread(
        target=_producer_loop, args=(cap, pipeline, process_every_n_frames, work_queue, max_frames), daemon=True,
    )

    frame_count = 0
    run_start = time.time()
    producer.start()
    try:
        while True:
            item = work_queue.get()
            if item is _STOP:
                break
            frame, pending = item
            if pending is not None:
                kind, payload = pending
                if kind == "full":
                    pipeline.recognize_and_classify(frame, payload)
                elif kind == "tracking":
                    pipeline.handle_tracking_frame(frame)
                else:  # "verify"
                    pipeline.handle_verify_frame(frame, dt_boxes=payload)
            frame_count += 1
    finally:
        producer.join(timeout=5.0)
        cap.release()
        pipeline.close()

    return frame_count, time.time() - run_start


def _write_summary(summary_path: str, frame_count: int, elapsed: float) -> None:
    overall_fps = frame_count / elapsed if elapsed > 0 else 0.0
    with open(summary_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["frames_processed", "elapsed_s", "overall_fps"])
        writer.writeheader()
        writer.writerow({
            "frames_processed": frame_count, "elapsed_s": round(elapsed, 3), "overall_fps": round(overall_fps, 3),
        })


def parse_args() -> argparse.Namespace:
    here = os.path.dirname(os.path.abspath(__file__))
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--video", default=os.path.join(here, "..", "..", "media", "MH Vitals.mp4"))
    parser.add_argument("--every-n", type=int, default=1)
    parser.add_argument("--max-frames", type=int, default=None, help="Cap the run length (real per-frame work unchanged)")
    parser.add_argument("--summary", default=os.path.join(here, "perf_summary_tracking.csv"))
    parser.add_argument(
        "--no-screen-tracking", action="store_true",
        help="Measure the always-full-detect baseline instead of tracking",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    frame_count, elapsed = _run(
        args.video, args.every_n, screen_tracking_enabled=not args.no_screen_tracking, max_frames=args.max_frames,
    )
    _write_summary(args.summary, frame_count, elapsed)

    overall_fps = frame_count / elapsed if elapsed > 0 else 0.0
    mode = "BASELINE (no tracking)" if args.no_screen_tracking else "TRACKING"
    print(f"Mod          : {mode}")
    print(f"Islenen kare : {frame_count}")
    print(f"Toplam sure  : {elapsed:.2f} s")
    print(f"Ortalama FPS : {overall_fps:.2f}")
    print(f"\nOzet yazildi: {args.summary}")


if __name__ == "__main__":
    main()
