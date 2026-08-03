# -*- coding: utf-8 -*-
"""
main.py
=======
python main.py --video "path/to/video.mp4"

Faz B: producer/consumer threaded video loop (mirrors pc_pipeline/app.py's
own architecture, adapted for this project's simpler classify_frame model).
The producer thread reads frames and, for a "full" kind frame, runs JUST
detect() one frame ahead of the consumer - overlapping frame N+1's detect
with frame N's recognize+classify. A "tracking" kind frame has nothing to
detect (screen_tracker.read_tracking_frame skips detection entirely - the
real source of Faz B's speedup, not the threading itself), so the producer
does no OCR work for it at all; a "verify" kind frame's own recognize_rois
call happens entirely on the consumer side too. work_queue's maxsize=1 caps
the pipeline at "N+1, N" depth, same as pc_pipeline's.

Screen tracking is ON by default - pass --no-screen-tracking to force
today's Faz A always-full-detect behavior (debug/comparison kill-switch,
per the project brief).
"""
import argparse
import os
import queue
import sys
import threading
import time
import warnings

warnings.filterwarnings("ignore")

# See pytest.ini's comment (Task 1) for why BOTH of these are needed: every
# role_classifier/ submodule imports its siblings as bare absolute imports.
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, "core"))
sys.path.insert(0, os.path.join(_HERE, "core", "role_classifier"))

import cv2

from annotate import draw_alarm_and_llm_panel, draw_status_line, draw_vitals_panel
from pipeline import VitalsPipeline, decide_frame_kind
from video_source import VideoSource

WINDOW_NAME = "role_based_vital_ocr - Faz B"
_STOP = object()  # producer -> consumer sentinel: source ended.


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", required=True, help="Video file, camera index, or RTSP URL")
    parser.add_argument("--every-n", type=int, default=1, help="Process every N frames")
    parser.add_argument("--no-display", action="store_true", help="Headless: no GUI window, print only")
    parser.add_argument(
        "--no-screen-tracking", action="store_true",
        help="Kill-switch: always full-detect every frame (Faz A behavior, for debug/comparison)",
    )
    screen_state_backend = parser.add_mutually_exclusive_group()
    screen_state_backend.add_argument(
        "--screen-state-llm", default=None,
        help="Path to a HuggingFace model dir (e.g. models/Qwen2.5-0.5B-Instruct) to enable Faz C's "
             "screen-state classifier for real on PC/GPU (core/llm_engine.py, transformers-backed - "
             "NOT the RKLLM/board format). Off by default.",
    )
    screen_state_backend.add_argument(
        "--screen-state-vlm", default=None,
        help="Model id/path of a Florence-2 checkpoint (e.g. microsoft/Florence-2-base, the "
             "smallest one) to enable Faz C's screen-state classifier via an image-based VLM "
             "instead of the text-only LLM above (core/vlm_engine.py) - mutually exclusive with "
             "--screen-state-llm, pick exactly one backend. Weaker/experimental: Florence-2 has no "
             "free-form instruction-following, only fixed task tokens, so this maps a generated "
             "caption to a category via keyword heuristics rather than a direct answer - see "
             "core/vlm_engine.py's docstring. Off by default.",
    )
    parser.add_argument(
        "--persistent-loss-cycles", type=int, default=None,
        help="Override config/settings.py's persistent_loss_cycles (default 3, ~15s at the default "
             "verify_interval_sec=5.0) - how many CONSECUTIVE VERIFY-quorum failures before Faz C's "
             "screen-state LLM fires. Lower it (e.g. 1) to test the LLM path without waiting for a "
             "real 15s+ reference loss.",
    )
    return parser.parse_args()


def _put_or_stop(work_queue: "queue.Queue", item, stop_event: threading.Event) -> bool:
    while not stop_event.is_set():
        try:
            work_queue.put(item, timeout=0.5)
            return True
        except queue.Full:
            continue
    return False


def _producer_loop(video, pipeline, process_every_n_frames, stop_event, work_queue):
    frame_index = 0
    while not stop_event.is_set():
        ok, frame = video.read()
        if not ok:
            break
        frame_index += 1

        if frame_index % process_every_n_frames == 0:
            kind = decide_frame_kind(pipeline.tracker_state)
            if kind in ("full", "verify"):  # both need a real detect step
                dt_boxes = pipeline.detect(frame)
                pending = (kind, dt_boxes)
            else:  # "tracking" - no detect step on this thread at all
                pending = (kind, None)
        else:
            pending = None

        if not _put_or_stop(work_queue, (frame, pending), stop_event):
            return
    _put_or_stop(work_queue, _STOP, stop_event)


def main() -> None:
    args = parse_args()
    video_path = int(args.video) if str(args.video).isdigit() else args.video
    display = not args.no_display

    if display:
        cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)

    # Faz C: off by default - only constructed when the user opts into one
    # of the two PC-side backends (argparse's mutually_exclusive_group above
    # guarantees at most one of these is set): --screen-state-llm (real
    # HuggingFace text model, core/llm_engine.py) or --screen-state-vlm
    # (Florence-2 image model, core/vlm_engine.py - weaker/experimental, see
    # that module's docstring). See rk3576_deploy/new_method/main.py's
    # --screen-state-rkllm for the separate, RKLLM/board-format counterpart.
    llm_engine = None
    if args.screen_state_llm is not None:
        from llm_engine import TransformersLlmEngine
        llm_engine = TransformersLlmEngine(model_path=args.screen_state_llm)
    elif args.screen_state_vlm is not None:
        from vlm_engine import FlorenceVlmEngine
        llm_engine = FlorenceVlmEngine(model_path=args.screen_state_vlm)
    pipeline = VitalsPipeline(
        screen_tracking_enabled=not args.no_screen_tracking,
        llm_call=llm_engine,
        persistent_loss_cycles=args.persistent_loss_cycles,
    )
    frame_count = 0
    prev_time = time.time()
    stop_event = threading.Event()
    work_queue = queue.Queue(maxsize=1)

    try:
        with VideoSource(video_path) as video:
            producer = threading.Thread(
                target=_producer_loop,
                args=(video, pipeline, args.every_n, stop_event, work_queue),
                daemon=True,
            )
            producer.start()

            while True:
                item = work_queue.get()
                if item is _STOP:
                    print("Video finished or camera disconnected.")
                    break
                frame, pending = item
                frame_count += 1

                if pending is not None:
                    kind, payload = pending
                    if kind == "full":
                        result = pipeline.recognize_and_classify(frame, payload)
                    elif kind == "tracking":
                        result = pipeline.handle_tracking_frame(frame)
                    else:  # "verify"
                        result = pipeline.handle_verify_frame(frame, dt_boxes=payload)
                    readable = {k: v["value"] for k, v in result.vitals.items()}

                    # Faz C: ekranın güncel durumu (mode/paused her karede
                    # bilinen son değeri gösterir - "tracking" karelerinde
                    # classify_frame hiç çalışmadığı için chrome/unknown
                    # boş kalır, ama tracker_state.last_known_layout son
                    # full/verify karesinden kalan paused bilgisini saklar).
                    # alarm_banners/screen_change SADECE full/verify
                    # karelerinde tazelenir (bkz. FrameResult'ın kendi notu).
                    if pipeline.tracker_state is not None:
                        mode, _reference, _elapsed = pipeline.tracker_state.snapshot()
                        last_layout = pipeline.tracker_state.last_known_layout
                        paused = last_layout.paused if last_layout is not None else None
                    else:
                        mode, paused = "no-tracking", None
                    # Resolved alarm severity per vital (detect_alarm_severity's
                    # actual ALARM_HIGH/LOW verdict, same source
                    # draw_alarm_and_llm_panel's GUI "ALARMS: ..." line
                    # reads) - printed here too so the alarm module's real
                    # state is visible without the GUI window open.
                    active_alarms = [
                        f"{label} {info['status'].split('_', 1)[1]}"
                        for label, info in sorted(result.vitals.items())
                        if info.get("status") in ("ALARM_HIGH", "ALARM_LOW")
                    ]
                    line = f"frame={frame_count} kind={kind} mode={mode} paused={paused} vitals={readable}"
                    line += f" active_alarms={active_alarms if active_alarms else 'none'}"
                    if result.alarm_banners:
                        line += f" alarm_banners={[(b.vital, b.banner_text) for b in result.alarm_banners]}"
                    if result.screen_change is not None:
                        line += f" screen_change={result.screen_change}"
                    line += f" screen_mode_hint={pipeline.screen_mode_hint if pipeline.screen_mode_hint is not None else '-'}"
                    print(line)
                else:
                    result = None

                if display:
                    now = time.time()
                    fps = 1.0 / max(now - prev_time, 1e-6)
                    prev_time = now
                    output = frame.copy()
                    if result is not None:
                        draw_vitals_panel(output, result.vitals)
                        draw_alarm_and_llm_panel(output, result.vitals, pipeline.screen_mode_hint)
                    draw_status_line(output, f"FPS: {fps:.1f}")
                    cv2.imshow(WINDOW_NAME, output)
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord("q"):
                        stop_event.set()
                        break
    finally:
        stop_event.set()
        try:
            while True:
                work_queue.get_nowait()
        except queue.Empty:
            pass
        pipeline.close()
        if display:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
