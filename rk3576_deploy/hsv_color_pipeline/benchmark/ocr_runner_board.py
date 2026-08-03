# -*- coding: utf-8 -*-
"""
ocr_runner_board.py
====================
../pc_pipeline/benchmark/ocr_runner.py'nin kart karsiligi - videoyu SIRAYLA
(atlamadan) coder, main()'in gercek per-frame 3 yollu dispatch'ini
(_decide_frame_kind/_maybe_build_reference/_recognize_tracking_frame/
_recognize_verify_frame - infer_hsv_onnx_video.py'den DOGRUDAN tekrar
kullanilir, yeniden yazilmaz) uygular, ve saniye basina TEK bir ornek
(o an gecerli olan raw vitals sozlugu) dondurur.

Neden sirayla (atlamadan) - screen_tracker.py STATEFUL: tracking modunun
devreye girip girmedigi, ne zamandir tracking'te oldugu tamamen ONCEKI HER
karenin gecmisine bagli. Videoyu dogrudan bir saniyeye ATLAMAK (eski
benchmark_board.py'nin yaptigi gibi) her ornegi izole isler - tracking
acikken bu, sistemin hicbir zaman "tracking" moduna gececek gecmisi
biriktirememesi demek.

run_raw_vitals_per_second() TEK bir sonuc dondurur - hem value_benchmark
(benchmark_board.py, canonical alan adiyla sozlukten arar) hem de label_
benchmark (label_benchmark_board.py, HAM anahtarlarin kendisini - "HR" vs
"IR" - inceler) ayni {time_s: raw_vitals_dict} sozlugunu kullanir, boylece
ornekleme mantigi (hangi kare hangi saniyeyi temsil eder) ikisi arasinda
asla kaymaz - ../pc_pipeline/benchmark/ocr_runner.py'nin ayni gerekcesi.

NOT: tracking modunda `raw_vitals_dict`'in anahtarlari zaten CANONICAL isim
(orn. "HR") olur, cunku tracking bir kez kilitlenen referanstaki ismi tekrar
kullanir, OCR'i etiket icin YENIDEN calistirmaz - PC tarafinda da ayni
karakteristik gozlemlendi (label dogrulugu tracking'te epey yukseliyor,
cunku artik her karede yeniden tahmin edilmiyor).
"""
import os
import sys
import time

import cv2

_PIPELINE_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _PIPELINE_ROOT)  # infer_hsv_onnx_video.py lives here
sys.path.insert(0, os.path.join(_PIPELINE_ROOT, "core"))  # screen_tracker.py/profiler.py live here

import screen_tracker
from infer_hsv_onnx_video import (
    ACTIVE_CHANNELS_DEFAULT,
    EXPECTED_LABELS, LABEL_MATCH_QUORUM_RATIO, LABEL_POSITION_TOLERANCE_PX,
    LABEL_SIMILARITY_THRESHOLD, SCREEN_CHANGE_CHECK_INTERVAL_SEC,
    _decide_frame_kind, _maybe_build_reference, _recognize_tracking_frame, _recognize_verify_frame,
    detect_and_crop, recognize_and_merge,
)
from profiler import FrameProfiler


def _iter_raw_vitals(video_path, engine, char_dict, min_confidence, screen_tracking_enabled=True):
    """Yields (time_s, raw_vitals_dict) sequentially, one sample per second."""
    profiler = FrameProfiler(print_every_n_frames=10 ** 9)
    active_channels = dict(ACTIVE_CHANNELS_DEFAULT)
    tracker_state = screen_tracker.ScreenTrackerState() if screen_tracking_enabled else None

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Video acilamadi: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration_s = int(total_frames / fps) if fps else 0

    last_vitals = {}
    next_t = 0
    frame_index = -1  # bu turda okunan karenin 0-tabanli indeksi
    run_start = time.time()
    last_heartbeat = run_start
    try:
        while next_t <= duration_s:
            ok, frame = cap.read()
            if not ok:
                break
            frame_index += 1

            kind, tracking_reference = _decide_frame_kind(tracker_state, SCREEN_CHANGE_CHECK_INTERVAL_SEC)
            if kind == "tracking":
                _output, vitals = _recognize_tracking_frame(
                    frame, tracking_reference, engine, char_dict, min_confidence, profiler,
                )
                last_vitals = vitals
            else:
                pending = detect_and_crop(frame, engine, active_channels, profiler)
                if kind == "full":
                    _output, vitals, _texts = recognize_and_merge(
                        pending, engine, char_dict, min_confidence, profiler,
                    )
                    last_vitals = vitals
                    if tracker_state is not None:
                        _maybe_build_reference(tracker_state, EXPECTED_LABELS, LABEL_SIMILARITY_THRESHOLD)
                else:  # "verify"
                    _recognize_verify_frame(
                        pending, tracker_state, engine, char_dict, min_confidence,
                        LABEL_SIMILARITY_THRESHOLD, LABEL_POSITION_TOLERANCE_PX, LABEL_MATCH_QUORUM_RATIO,
                        profiler,
                    )

            target_frame_idx = int(round(next_t * fps)) if fps else 0
            while next_t <= duration_s and frame_index >= target_frame_idx:
                yield next_t, dict(last_vitals)
                next_t += 1
                target_frame_idx = int(round(next_t * fps)) if fps else 0

            # Bu dongu (benchmark_board.py/label_benchmark_board.py) tum
            # videoyu once SESSIZCE isleyip sonra hepsini tek seferde
            # karsilastirir/basar - kullaniciya "hala calisiyor mu, takildi
            # mi" belirsizligi yasatmamak icin her ~10 saniyede bir ilerleme
            # satiri (kare/toplam, gecen sure, anlik FPS) stderr'e yazilir.
            now = time.time()
            if now - last_heartbeat >= 10.0:
                elapsed = now - run_start
                current_fps = (frame_index + 1) / elapsed if elapsed > 0 else 0.0
                print(
                    f"  ... islendi: {frame_index + 1}/{total_frames} kare "
                    f"(t={next_t}/{duration_s}s), {elapsed:.0f}s gecti, ~{current_fps:.1f} FPS",
                    file=sys.stderr, flush=True,
                )
                last_heartbeat = now
    finally:
        cap.release()


def run_raw_vitals_per_second(video_path, engine, char_dict, min_confidence, screen_tracking_enabled=True):
    """Returns {time_s: raw_vitals_dict} for the whole video, one sample per
    second - shared by benchmark_board.py (value) and label_benchmark_board.py
    (label), see module docstring."""
    return dict(_iter_raw_vitals(video_path, engine, char_dict, min_confidence, screen_tracking_enabled))
