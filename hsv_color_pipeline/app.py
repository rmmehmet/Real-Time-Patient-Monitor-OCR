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
import numpy as np

from config import ACTIVE_CHANNELS_DEFAULT, KEY_TO_CHANNEL, OCRConfig
from ocr_backend import get_backend
from pipeline import OCRPipeline
from profiler import FrameProfiler
from video_source import VideoSource
from annotate import annotate_frame, draw_status_overlay
import screen_tracker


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


def _decide_frame_kind(tracker_state, interval_sec):
    """Returns (kind, tracking_reference) for the producer thread to act on
    this frame - "full" (today's unchanged full detect, tracker_state is
    None or mode=="cold"), "tracking" (fast value-only read, no detection),
    or "verify" (full detect, but recognize() will only re-check labels).
    tracking_reference is only non-None for kind=="tracking".
    """
    if tracker_state is None:
        return "full", None
    mode, reference, seconds_since_check = tracker_state.snapshot()
    if mode == "tracking" and reference is not None:
        if seconds_since_check >= interval_sec:
            return "verify", None
        return "tracking", reference
    return "full", None


def _maybe_build_reference(backend, frame, tracker_state, config):
    """Called after every full recognize() while tracking is enabled - a
    no-op unless backend.last_confident_boxes/.last_confident_pairs (this
    frame's full detect+recognize output) satisfy screen_tracker's
    reference-creation gate. Guarded on tracker_state still being "cold":
    the producer runs one frame ahead of the consumer, so a "full"-kind
    frame queued while cold can arrive here after a later frame already
    re-entered tracking mode - without this check it would rebuild+re-lock
    a reference anyway, resetting last_check_time earlier than the design's
    "only while state.mode == 'cold'" gate intends (finding 6).

    Passes backend/frame through to try_build_reference() so it can read
    each vital's alarm high_limit/low_limit once, right as the reference is
    built (see screen_tracker.py's _find_limits_between/_find_nbp_limits).
    """
    mode, _reference, _seconds_since_check = tracker_state.snapshot()
    if mode != "cold":
        return
    reference = screen_tracker.try_build_reference(
        backend.last_confident_boxes,
        backend.last_confident_pairs,
        config.expected_labels,
        config.label_similarity_threshold,
        backend=backend,
        frame=frame,
    )
    if reference is not None:
        tracker_state.set_tracking(reference)


def _check_alarms(tracker_state, backend):
    """Returns {label: "HIGH"|"LOW"} for the current frame - a no-op ({})
    if there's no reference yet, or no vitals have been read yet, or a
    given label's high_limit/low_limit were never successfully read (see
    try_build_reference). Simple threshold comparison - see
    screen_tracker.check_alarms()."""
    if tracker_state is None:
        return {}
    _mode, reference, _seconds_since_check = tracker_state.snapshot()
    if reference is None:
        return {}
    vitals = getattr(backend, "last_vitals", None)
    if not vitals:
        return {}
    return screen_tracker.check_alarms(reference, vitals)


def _current_limits(tracker_state):
    """Returns {label: (low_limit, high_limit)} from the current reference
    (empty dict if there's no reference yet) - printed every frame alongside
    Vitals so it's easy to see live whether alarm-limit extraction actually
    found the right numbers (see screen_tracker.try_build_reference's own
    one-time [alarm-limits] print at reference-build time for the same
    check)."""
    if tracker_state is None:
        return {}
    _mode, reference, _seconds_since_check = tracker_state.snapshot()
    if reference is None:
        return {}
    limits = {label: (entry.low_limit, entry.high_limit) for label, entry in reference.labels.items()}
    if reference.nbp.high_limit is not None or reference.nbp.low_limit is not None:
        limits["NBP"] = (reference.nbp.low_limit, reference.nbp.high_limit)
    return limits


def _draw_alarms(output, reference, alarms):
    """Draws a red rectangle around each alarmed label's tracked box -
    reference.labels[label].value_box for the 6 simple vitals, or
    reference.nbp.sys_box for NBP (its own geometric special case, see
    screen_tracker.NbpEntry)."""
    for label in alarms:
        if label == "NBP":
            box = reference.nbp.sys_box
        else:
            entry = reference.labels.get(label)
            box = entry.value_box if entry is not None else None
        if box is None:
            continue
        points = np.array(box, dtype=np.int32)
        cv2.polylines(output, [points], isClosed=True, color=(0, 0, 255), thickness=3)


def _recognize_tracking(backend, frame, reference, profiler):
    """Consumer-side handling for a "tracking"-kind pending: fast value-only
    read, no detection. Updates backend.last_vitals so app.py's existing
    "Vitals: ..." print keeps working unchanged."""
    with profiler.measure("Value-Only Recognition"):
        vitals, ocr_results = screen_tracker.read_tracking_frame(backend, frame, reference)
    backend.last_vitals = vitals
    output = frame.copy()
    annotate_frame(output, ocr_results)
    return output, ocr_results


def _recognize_verify(backend, frame, pending, tracker_state, config, profiler):
    """Consumer-side handling for a "verify"-kind pending: label-only
    recognition + comparison against the reference. Never re-reads values -
    this frame's displayed vitals stay whatever backend.last_vitals already
    held from the previous tracking-mode frame."""
    with profiler.measure("Label Verification"):
        with tracker_state.lock:
            reference = tracker_state.reference
        if reference is None:
            # A previous verify frame already judged the screen changed
            # (tracker_state.set_cold()) before this queued verify frame got
            # here - nothing to verify against. Treat like a no-op skip.
            return frame.copy(), []
        label_texts = backend.recognize_pending_labels_only(pending)
        unchanged = screen_tracker.verify_reference(
            reference, pending, label_texts,
            config.label_similarity_threshold,
            config.label_position_tolerance_px, config.label_match_quorum_ratio,
        )
    if unchanged:
        tracker_state.reset_check_timer()
    else:
        tracker_state.set_cold()
    output = frame.copy()
    return output, []


def _detection_producer_loop(
    video, pipeline, active_channels, active_channels_lock,
    process_every_n_frames, profiler, pause_event, stop_event, work_queue,
    tracker_state, screen_change_check_interval_sec,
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
            kind, tracking_reference = _decide_frame_kind(tracker_state, screen_change_check_interval_sec)
            if kind == "tracking":
                pending = ("tracking", tracking_reference)
            else:
                with active_channels_lock:
                    channels_snapshot = dict(active_channels)
                pending = (kind, pipeline.detect(frame, channels_snapshot, profiler))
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
    tracker_state = screen_tracker.ScreenTrackerState() if config.screen_tracking_enabled else None
    paused = False
    prev_time = time.time()
    frame_count = 0
    run_start = time.time()
    writer = None
    output = None
    alarms = {}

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
                  pause_event, stop_event, work_queue,
                  tracker_state, config.screen_change_check_interval_sec),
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
                        kind, payload = pending
                        if kind == "full":
                            output, _results = pipeline.recognize(frame, payload, consumer_profiler)
                            if tracker_state is not None:
                                _maybe_build_reference(backend, frame, tracker_state, config)
                        elif kind == "tracking":
                            output, _results = _recognize_tracking(backend, frame, payload, consumer_profiler)
                        else:  # "verify"
                            output, _results = _recognize_verify(
                                backend, frame, payload, tracker_state, config, consumer_profiler,
                            )
                    else:
                        output = frame.copy()

                    alarms = _check_alarms(tracker_state, backend)
                    if alarms and tracker_state is not None:
                        _mode, reference, _seconds_since_check = tracker_state.snapshot()
                        if reference is not None:
                            _draw_alarms(output, reference, alarms)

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
                    limits = _current_limits(tracker_state)
                    if limits:
                        print(f"Limits: {limits}")
                    if alarms:
                        print(f"Alarms: {alarms}")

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
