# -*- coding: utf-8 -*-
"""
app.py
======
Producer/consumer video loop: detection runs on a background thread one
frame ahead of recognition on the main thread. run(config) is the pipeline's
entire body after argument parsing.
"""

import queue
import threading
import time

import cv2

from config import ACTIVE_CHANNELS_DEFAULT, KEY_TO_CHANNEL, OCRConfig
from ocr_backend import get_backend
from pipeline import OCRPipeline
from profiler import FrameProfiler
from video_source import VideoSource
from annotate import draw_status_overlay


_STOP = object()  # producer -> consumer sentinel: source ended or stopped, no more work.


def _put_or_stop(work_queue: "queue.Queue", item, stop_event: threading.Event) -> bool:
    """work_queue.put() without blocking forever - if the queue is full and
    the consumer has also stopped, checks stop_event every 0.5s instead of
    waiting indefinitely. Anti-deadlock safety net; normally succeeds
    immediately.

    Returns:
        True on success, False if stop_event fired and this gave up.
    """
    while not stop_event.is_set():
        try:
            work_queue.put(item, timeout=0.5)
            return True
        except queue.Full:
            continue
    return False


def _detection_producer_loop(
    video, pipeline, active_channels, active_channels_lock,
    process_every_n_frames, profiler, pause_event, stop_event, work_queue,
):
    """Background (producer) thread: captures frames and runs
    pipeline.detect() on frames matching process_every_n_frames, one frame
    ahead of the consumer's recognize(). work_queue's maxsize=1 caps the
    pipeline at "N+1 Detection, N Recognition" depth. A skipped frame queues
    pending=None so the consumer shows it raw, unrecognized.
    """
    frame_index = 0
    while not stop_event.is_set():
        if pause_event.is_set():
            time.sleep(0.01)
            continue
        with profiler.measure("Frame Capture"):
            ok, frame = video.read()
        if not ok:
            break
        frame_index += 1

        if frame_index % process_every_n_frames == 0:
            with active_channels_lock:
                channels_snapshot = dict(active_channels)
            pending = pipeline.detect(frame, channels_snapshot, profiler)
        else:
            pending = None
        profiler.end_frame()

        if not _put_or_stop(work_queue, (frame, pending), stop_event):
            return
    _put_or_stop(work_queue, _STOP, stop_event)


def run(config: OCRConfig) -> None:
    print(f"OCR model loading (backend={config.backend})...")
    backend = get_backend(config)
    backend.warmup()

    # Separate FrameProfiler per thread - sharing one would race on its dicts.
    producer_profiler = FrameProfiler(
        print_every_n_frames=1,
        blank_line_after=("Frame Capture", "Mask Combine", "Detection Postprocess", "Crop Text Regions"),
    )
    consumer_profiler = FrameProfiler(
        print_every_n_frames=1,
        blank_line_after=("Recognition Decode", "OCR Result Merge"),
    )
    # Attached after warmup() so the dummy warmup inference isn't counted.
    backend.attach_profilers(detect_profiler=producer_profiler, recognize_profiler=consumer_profiler)

    pipeline = OCRPipeline(backend)

    active_channels = dict(ACTIVE_CHANNELS_DEFAULT)
    active_channels_lock = threading.Lock()
    paused = False
    prev_time = time.time()
    frame_count = 0
    run_start = time.time()
    writer = None
    output = None

    pause_event = threading.Event()
    stop_event = threading.Event()
    work_queue = queue.Queue(maxsize=1)  # "N+1 Detection, N Recognition" depth, no deeper.

    with VideoSource(config.video_path) as video:
        if config.display:
            cv2.namedWindow(config.window_name, cv2.WINDOW_NORMAL)

        if config.save_output_path:
            w, h = video.frame_size
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(config.save_output_path, fourcc, video.fps or 25.0, (w, h))

        producer = threading.Thread(
            target=_detection_producer_loop,
            args=(video, pipeline, active_channels, active_channels_lock,
                  config.process_every_n_frames, producer_profiler,
                  pause_event, stop_event, work_queue),
            daemon=True,
        )
        producer.start()

        try:
            while True:
                if not paused:
                    item = work_queue.get()
                    if item is _STOP:
                        print("Video finished or camera disconnected.")
                        break
                    frame, pending = item

                    if pending is not None:
                        output, _results = pipeline.recognize(frame, pending, consumer_profiler)
                    else:
                        output = frame.copy()

                # Computed every iteration regardless of `paused` - only the
                # displayed string differs.
                now = time.time()
                fps = 1.0 / max(now - prev_time, 1e-6)
                prev_time = now
                status = "PAUSED" if paused else f"FPS: {fps:.1f}"
                with consumer_profiler.measure("Visualization"):
                    draw_status_overlay(output, status, active_channels)

                with consumer_profiler.measure("Video Write"):
                    if writer is not None:
                        writer.write(output)

                if not paused:
                    consumer_profiler.end_frame()
                    frame_count += 1
                    # last_vitals is the clean {label: value} reading (see roi_merge/), printed to verify it.
                    if getattr(backend, "last_vitals", None):
                        print(f"Vitals: {backend.last_vitals}")

                if config.display:
                    if output is not None:
                        cv2.imshow(config.window_name, output)
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord("q"):
                        stop_event.set()
                        break
                    elif key == ord(" "):
                        paused = not paused
                        if paused:
                            pause_event.set()
                        else:
                            pause_event.clear()
                    elif key in KEY_TO_CHANNEL:
                        channel = KEY_TO_CHANNEL[key]
                        with active_channels_lock:
                            active_channels[channel] = not active_channels[channel]
        finally:
            stop_event.set()
            # Producer may be blocked in put() if 'q' stopped the consumer first - drain once so it can exit.
            try:
                while True:
                    work_queue.get_nowait()
            except queue.Empty:
                pass
            producer.join(timeout=5.0)

            if writer is not None:
                writer.release()
            if config.display:
                cv2.destroyAllWindows()
            backend.close()

            elapsed = time.time() - run_start
            overall_fps = frame_count / elapsed if elapsed > 0 else 0.0
            print("\n===== TOPLAM (iki thread birlikte, gercek pipeline hizi) =====")
            print(f"Islenen kare        : {frame_count}")
            print(f"Toplam sure         : {elapsed:.2f} s")
            print(f"Ortalama FPS        : {overall_fps:.2f}")

            print("\n===== DETECTION THREAD (uretici) profili =====")
            producer_profiler.print_summary()
            print("\n===== RECOGNITION THREAD (tuketici) profili =====")
            consumer_profiler.print_summary()
