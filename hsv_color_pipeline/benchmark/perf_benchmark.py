# -*- coding: utf-8 -*-
"""
perf_benchmark.py
==================
Measures the PC (PaddleOCR) pipeline's real-world throughput - the same
producer (Detection) / consumer (Recognition) thread architecture main.py
runs, not the single-threaded, 1-frame-per-second sampling ocr_runner.py
uses for the accuracy benchmarks (that reuse would only measure raw OCR
speed, not the pipeline-parallelism overlap main.py actually gets in
production).

Runs the given video (default: the same media/MH Vitals.mp4 the accuracy
benchmarks use) end to end, every frame (unless --every-n says otherwise),
headless (no display/save/keyboard - this is main.py's loop with the
GUI/IO trimmed out, see _run() below), with two separate FrameProfiler
instances (producer/consumer) exactly like main.py's - see main.py's own
module for why they must stay separate (FrameProfiler's internal dicts
aren't thread-safe across threads).

Output (in benchmark/):
    perf_report.csv   - one row per (thread, stage): avg/min/max ms, count,
                        percent of that thread's Frame Total (same numbers
                        print_summary() would print, via
                        FrameProfiler.get_stage_summary())
    perf_summary.csv  - one row: frames_processed, elapsed_s, overall_fps,
                        producer_frame_total_avg_ms, consumer_frame_total_avg_ms
                        (the same numbers main.py prints in its
                        "===== TOPLAM ... =====" block at shutdown)

Usage:
    python benchmark/perf_benchmark.py
    python benchmark/perf_benchmark.py --video "media/MH Vitals.mp4" \
        --every-n 1 --report benchmark/perf_report.csv --summary benchmark/perf_summary.csv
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

_PIPELINE_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _PIPELINE_ROOT)  # app.py/cli.py live here
sys.path.insert(0, os.path.join(_PIPELINE_ROOT, "core"))  # config.py/pipeline.py/etc. live here

import cv2

from app import _decide_frame_kind, _maybe_build_reference, _recognize_tracking, _recognize_verify
from config import OCRConfig, ACTIVE_CHANNELS_DEFAULT
from ocr_backend import get_backend
from pipeline import OCRPipeline
from profiler import FrameProfiler
import screen_tracker

_STOP = object()


def _detection_producer_loop(
    cap, pipeline, active_channels, process_every_n_frames, profiler, work_queue,
    tracker_state, screen_change_check_interval_sec,
):
    """Same shape as app.py's _detection_producer_loop (2026-07-27: now
    including its screen-tracking dispatch, reused directly rather than
    reimplemented - see _decide_frame_kind()'s import), trimmed of
    pause/stop_event handling (this is a fixed-length, headless batch run,
    not an interactive session - nothing external can pause or quit it
    mid-run) and of active_channels_lock (this script never mutates
    active_channels after starting, so no cross-thread write race is
    possible to guard against)."""
    frame_index = 0
    while True:
        with profiler.measure("Frame Capture"):
            ok, frame = cap.read()
        if not ok:
            break
        frame_index += 1

        if frame_index % process_every_n_frames == 0:
            kind, tracking_reference = _decide_frame_kind(tracker_state, screen_change_check_interval_sec)
            if kind == "tracking":
                pending = ("tracking", tracking_reference)
            else:
                pending = (kind, pipeline.detect(frame, active_channels, profiler))
        else:
            pending = None
        profiler.end_frame()
        work_queue.put((frame, pending))
    work_queue.put(_STOP)


def _run(video_path: str, process_every_n_frames: int, screen_tracking_enabled: bool = True):
    config = OCRConfig()
    config.video_path = video_path
    config.screen_tracking_enabled = screen_tracking_enabled
    backend = get_backend(config)
    backend.warmup()

    producer_profiler = FrameProfiler(print_every_n_frames=10**9)
    consumer_profiler = FrameProfiler(print_every_n_frames=10**9)
    backend.attach_profilers(detect_profiler=producer_profiler, recognize_profiler=consumer_profiler)

    pipeline = OCRPipeline(backend)
    active_channels = dict(ACTIVE_CHANNELS_DEFAULT)
    tracker_state = screen_tracker.ScreenTrackerState() if config.screen_tracking_enabled else None

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Video acilamadi: {video_path}")

    work_queue = queue.Queue(maxsize=1)
    producer = threading.Thread(
        target=_detection_producer_loop,
        args=(cap, pipeline, active_channels, process_every_n_frames, producer_profiler, work_queue,
              tracker_state, config.screen_change_check_interval_sec),
        daemon=True,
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
                    pipeline.recognize(frame, payload, consumer_profiler)
                    if tracker_state is not None:
                        _maybe_build_reference(backend, tracker_state, config)
                elif kind == "tracking":
                    _recognize_tracking(backend, frame, payload, consumer_profiler)
                else:  # "verify"
                    _recognize_verify(backend, frame, payload, tracker_state, config, consumer_profiler)
            consumer_profiler.end_frame()
            frame_count += 1
    finally:
        producer.join(timeout=5.0)
        cap.release()
        backend.close()

    elapsed = time.time() - run_start
    return frame_count, elapsed, producer_profiler, consumer_profiler


def _write_stage_report(report_path: str, producer_profiler: FrameProfiler, consumer_profiler: FrameProfiler) -> None:
    """One row per (thread, stage): thread,stage,avg_ms,min_ms,max_ms,count,percent -
    percent is that stage's share of ITS OWN thread's Frame Total (matching
    what FrameProfiler.print_summary() would show for that thread alone)."""
    with open(report_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["thread", "stage", "avg_ms", "min_ms", "max_ms", "count", "percent"])
        writer.writeheader()
        for thread_name, profiler in (("producer", producer_profiler), ("consumer", consumer_profiler)):
            for row in profiler.get_stage_summary():
                writer.writerow({"thread": thread_name, **row})


def _write_summary_report(
    summary_path: str, frame_count: int, elapsed: float,
    producer_profiler: FrameProfiler, consumer_profiler: FrameProfiler,
) -> None:
    """One row: frames_processed,elapsed_s,overall_fps,producer_frame_total_avg_ms,
    consumer_frame_total_avg_ms - the same numbers main.py prints in its
    shutdown "===== TOPLAM ... =====" block, plus each thread's own
    Frame Total avg (from get_frame_total_summary())."""
    producer_ft = producer_profiler.get_frame_total_summary() or {}
    consumer_ft = consumer_profiler.get_frame_total_summary() or {}
    overall_fps = frame_count / elapsed if elapsed > 0 else 0.0

    with open(summary_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "frames_processed", "elapsed_s", "overall_fps",
            "producer_frame_total_avg_ms", "consumer_frame_total_avg_ms",
        ])
        writer.writeheader()
        writer.writerow({
            "frames_processed": frame_count,
            "elapsed_s": round(elapsed, 3),
            "overall_fps": round(overall_fps, 3),
            "producer_frame_total_avg_ms": round(producer_ft.get("avg_ms", 0.0), 3),
            "consumer_frame_total_avg_ms": round(consumer_ft.get("avg_ms", 0.0), 3),
        })


def parse_args() -> argparse.Namespace:
    here = os.path.dirname(os.path.abspath(__file__))
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--video", default=os.path.join(here, "..", "media", "MH Vitals.mp4"))
    parser.add_argument("--every-n", type=int, default=1, help="Process every Nth frame (default: 1, every frame)")
    parser.add_argument("--report", default=os.path.join(here, "perf_report.csv"))
    parser.add_argument("--summary", default=os.path.join(here, "perf_summary.csv"))
    parser.add_argument(
        "--no-screen-tracking", action="store_true",
        help="Disable OCR-based screen change detection (measures the always-full-detect baseline)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    frame_count, elapsed, producer_profiler, consumer_profiler = _run(
        args.video, args.every_n, screen_tracking_enabled=not args.no_screen_tracking
    )

    _write_stage_report(args.report, producer_profiler, consumer_profiler)
    _write_summary_report(args.summary, frame_count, elapsed, producer_profiler, consumer_profiler)

    overall_fps = frame_count / elapsed if elapsed > 0 else 0.0
    print(f"Islenen kare : {frame_count}")
    print(f"Toplam sure  : {elapsed:.2f} s")
    print(f"Ortalama FPS : {overall_fps:.2f}")
    print(f"\nDetayli stage raporu yazildi: {args.report}")
    print(f"Ozet yazildi: {args.summary}")


if __name__ == "__main__":
    main()
