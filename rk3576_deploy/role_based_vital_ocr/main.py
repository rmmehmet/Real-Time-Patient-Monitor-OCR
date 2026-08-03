# -*- coding: utf-8 -*-
"""
main.py
=======
RK3576/NPU entry point for this port of ../../new_method - identical
producer/consumer threaded video loop and CLI flags
(--every-n/--no-display/--no-screen-tracking), plus the RKNN-specific flags
(--engine/--det-model/--rec-model/--char-dict/--core) and the Faz C
screen-state RKLLM flag (--screen-state-rkllm, see core/rkllm_engine.py).
`pipeline.py`/`screen_tracker.py`/`annotate.py`/`video_source.py` are
UNCHANGED copies of the PC version - only `core/ocr_engine.py` differs
(RKNN backend via `core/engines.py`/`core/pp_ocr_pre_post.py`, both copied
in from rk3576_deploy/ - this new_method/ folder is fully self-contained,
takes nothing from outside itself, deployable on its own).

    python3 main.py --video "MH Vitals.mp4" --engine rknn-sim   # WSL/PC simulator
    python3 main.py --video 0 --no-display                      # real RK3576 board (--engine board is the default)

`--engine onnx`/`--engine rknn-sim` only work where onnxruntime/rknn-toolkit2
are installed (WSL/PC) - `--engine board` (the default) requires rknnlite
and only runs on the actual RK3576 device. `--det-model`/`--rec-model`/
`--char-dict` default to this folder's own `models/` (det_pp_en.rknn/
rec_pp_en.rknn/en_dict.txt).
"""
import argparse
import os
import queue
import sys
import threading
import time
import warnings

warnings.filterwarnings("ignore")

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, "core"))
sys.path.insert(0, os.path.join(_HERE, "core", "role_classifier"))

import cv2

from annotate import draw_alarm_and_llm_panel, draw_status_line, draw_vitals_panel
from ocr_engine import OCREngine
from pipeline import VitalsPipeline, decide_frame_kind
from profiler import FrameProfiler
from video_source import VideoSource

WINDOW_NAME = "new_method (RK3576) - Faz B"
_STOP = object()  # producer -> consumer sentinel: source ended.
_MODELS_DIR = os.path.join(_HERE, "models")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--video", required=True, help="Video file, camera index, or RTSP URL")
    parser.add_argument("--every-n", type=int, default=1, help="Process every N frames")
    parser.add_argument("--no-display", action="store_true", help="Headless: no GUI window, print only")
    parser.add_argument(
        "--no-screen-tracking", action="store_true",
        help="Kill-switch: always full-detect every frame (Faz A behavior, for debug/comparison)",
    )
    parser.add_argument(
        "--engine", choices=["onnx", "rknn-sim", "board"], default="board",
        help="onnx/rknn-sim: WSL/PC simulation only. board: real RK3576 NPU (default, needs rknnlite).",
    )
    parser.add_argument("--det-model", default=os.path.join(_MODELS_DIR, "det_pp_en.rknn"))
    parser.add_argument("--rec-model", default=os.path.join(_MODELS_DIR, "rec_pp_en.rknn"))
    parser.add_argument("--char-dict", default=os.path.join(_MODELS_DIR, "en_dict.txt"))
    parser.add_argument(
        "--core", choices=["auto", "0", "1", "2", "0_1", "0_1_2", "all"], default="auto",
        help="--engine board only: which RK3576 NPU core(s) to run on - see rk3576_deploy/README.md",
    )
    parser.add_argument(
        "--profile", action="store_true",
        help="Per-stage timing report (Detection Preprocess/Inference/Postprocess, "
             "Recognition Preprocess/Inference/Decode) printed every frame + a summary at shutdown",
    )
    parser.add_argument(
        "--debug", action="store_true",
        help="Print raw detect()/recognize() box counts + a text sample every frame, plus "
             "classify_frame's chrome/header/unknown counts - use this to diagnose "
             "'vitals={}' every frame (is detection finding nothing, or is OCR text just "
             "not matching any known label/pattern?)",
    )
    parser.add_argument(
        "--screen-state-rkllm", default=None,
        help="Path to a converted .rkllm model (see new_method/rkllm_conversion/) to enable "
             "Faz C's screen-state classifier for real (core/rkllm_engine.py, requires "
             "librkllmrt.so + the actual RK3576 NPU - off by default, same as --engine board's "
             "own hardware requirement).",
    )
    parser.add_argument(
        "--screen-state-rkllm-lib", default=None,
        help="Path to librkllmrt.so - only used with --screen-state-rkllm. Defaults to "
             "core/librkllmrt.so (see rkllm_engine.py's _default_lib_path).",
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


def _producer_loop(video, pipeline, process_every_n_frames, stop_event, work_queue, detect_profiler=None):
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
                if detect_profiler is not None:
                    detect_profiler.end_frame()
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

    # Two SEPARATE FrameProfiler instances, not one shared - detect() only
    # ever runs on the producer thread, recognize()/recognize_rois() only
    # ever on the consumer thread (see ocr_engine.OCREngine's own docstring
    # for why a single shared profiler would be unsafe here).
    detect_profiler = FrameProfiler() if args.profile else None
    recognize_profiler = FrameProfiler() if args.profile else None

    engine = OCREngine(
        engine_name=args.engine, det_model=args.det_model, rec_model=args.rec_model,
        char_dict_path=args.char_dict, core=args.core,
        detect_profiler=detect_profiler, recognize_profiler=recognize_profiler, debug=args.debug,
    )
    # Faz C: off by default (needs librkllmrt.so + the actual RK3576 NPU,
    # same hardware requirement as --engine board) - only constructed when
    # the user opts in with a real .rkllm path.
    rkllm_engine = None
    if args.screen_state_rkllm is not None:
        from rkllm_engine import RkllmScreenStateEngine
        rkllm_engine = RkllmScreenStateEngine(
            model_path=args.screen_state_rkllm, lib_path=args.screen_state_rkllm_lib,
        )
    pipeline = VitalsPipeline(
        engine=engine,
        screen_tracking_enabled=not args.no_screen_tracking,
        llm_call=rkllm_engine,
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
                args=(video, pipeline, args.every_n, stop_event, work_queue, detect_profiler),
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
                    if recognize_profiler is not None:
                        recognize_profiler.end_frame()
                    readable = {k: v["value"] for k, v in result.vitals.items()}

                    # Faz C: ekranın güncel durumu (mode/paused her karede
                    # bilinen son değeri gösterir - "tracking" karelerinde
                    # classify_frame hiç çalışmadığı için chrome/unknown
                    # boş kalır, ama tracker_state.last_known_layout son
                    # full/verify karesinden kalan paused bilgisini saklar).
                    # alarm_banners/screen_change SADECE full/verify
                    # karelerinde tazelenir (bkz. FrameResult'ın kendi notu).
                    if pipeline.tracker_state is not None:
                        mode_hint, _reference, _elapsed = pipeline.tracker_state.snapshot()
                        last_layout = pipeline.tracker_state.last_known_layout
                        paused = last_layout.paused if last_layout is not None else None
                    else:
                        mode_hint, paused = "no-tracking", None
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
                    line = f"frame={frame_count} kind={kind} mode={mode_hint} paused={paused} vitals={readable}"
                    line += f" active_alarms={active_alarms if active_alarms else 'none'}"
                    if result.alarm_banners:
                        line += f" alarm_banners={[(b.vital, b.banner_text) for b in result.alarm_banners]}"
                    if result.screen_change is not None:
                        line += f" screen_change={result.screen_change}"
                    line += f" screen_mode_hint={pipeline.screen_mode_hint if pipeline.screen_mode_hint is not None else '-'}"
                    if args.debug:
                        box_count = len(payload) if payload is not None else "-"
                        unknown_sample = [b.text for b in result.unknown[:10]]
                        line += (
                            f" | dt_boxes={box_count} chrome={len(result.chrome)}"
                            f" header={len(result.header)} unknown={len(result.unknown)}"
                            f" unknown_sample={unknown_sample}"
                        )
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
        if rkllm_engine is not None:
            rkllm_engine.close()
        if display:
            cv2.destroyAllWindows()
        if args.profile:
            print("\n===== DETECTION (producer thread) =====")
            detect_profiler.print_summary()
            print("\n===== RECOGNITION (consumer thread) =====")
            recognize_profiler.print_summary()


if __name__ == "__main__":
    main()
