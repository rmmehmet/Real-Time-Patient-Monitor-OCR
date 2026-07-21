# -*- coding: utf-8 -*-
"""
frame_prefetcher.py
====================
Background-thread frame prefetcher for main.py's real-time loop.

Overlaps CPU-bound frame prep (video decode + HSV color mask + mask combine)
for frame N+1 with the GPU-bound OCR inference for frame N, instead of the
two happening strictly one after another on a single thread. Confirmed by
profiling: main.py's loop was previously 100% sequential (read -> mask ->
infer -> display), so the GPU sat idle during every CPU stage and vice versa
- this class is the CPU side of closing that gap.

Deliberately narrow in scope: it only prefetches raw frames + their HSV
masks (color_masks.build_all_masks/build_combined_mask) - genuinely
CPU-only, order-independent work. It does NOT touch OCR inference, ROI
merge, or recognition; those still run strictly in frame order on the main
thread (pipeline.py/main.py are unchanged in that respect), so which frame's
`last_vitals` gets printed/attributed never changes.

Pause semantics are preserved exactly: `is_paused()` is checked before every
read, mirroring main()'s previous `if not paused: video.read()` - no frame is
ever read while paused, so resuming behaves identically to the
non-prefetched loop (no frames are silently skipped or read ahead while the
GUI shows "PAUSED").

Note on --every-n: this prefetcher builds masks for every frame it reads,
even ones main.py's `process_every_n_frames` will end up skipping (display
only, no OCR) - the original loop never built masks for a skipped frame at
all, since mask-building lived inside pipeline.process_frame(), only called
for frames actually being processed. Building masks for skipped frames here
is a minor extra CPU cost, paid on a background thread, only when
--every-n > 1 is used (the non-default, deliberately-lower-thoroughness
mode) - it does not change what gets displayed, recognized, or printed.
"""

import queue
import threading
import time
from typing import Callable, Dict, Optional, Tuple

import numpy as np

from color_masks import build_all_masks, build_combined_mask
from video_source import VideoSource

FrameItem = Tuple[np.ndarray, Dict[str, np.ndarray], np.ndarray]

_SENTINEL = object()
_PAUSE_POLL_INTERVAL_S = 0.01


class FramePrefetcher:
    """Reads ahead and prepares (frame, masks, combined) tuples on a
    background thread. `maxsize` caps how far ahead it's allowed to get (1 =
    at most one frame ready-and-waiting - matching the "overlap the next
    frame's prep with the current frame's inference" goal, not an unbounded
    read-ahead buffer that would grow memory use or let the video position
    drift far from what's actually being displayed)."""

    def __init__(
        self,
        video: VideoSource,
        active_channels: Dict[str, bool],
        is_paused: Callable[[], bool],
        maxsize: int = 1,
    ):
        self._video = video
        self._active_channels = active_channels
        self._is_paused = is_paused
        self._queue: "queue.Queue" = queue.Queue(maxsize=maxsize)
        self._stop_event = threading.Event()
        self._thread = threading.Thread(target=self._run, name="FramePrefetcher", daemon=True)

    def start(self) -> "FramePrefetcher":
        self._thread.start()
        return self

    def get(self) -> Optional[FrameItem]:
        """Blocks until the next (frame, masks, combined) is ready, or
        returns None once the video has ended (matching VideoSource.read()'s
        `ok=False`)."""
        item = self._queue.get()
        return None if item is _SENTINEL else item

    def stop(self) -> None:
        """Signals the background thread to stop and waits for it to exit.
        Safe to call even if the video already ended on its own (get()
        already returned None) or if start() was never called to reach the
        main loop at all."""
        self._stop_event.set()
        # Unblock a thread stuck on a full queue.put() so it can observe the
        # stop event and exit, instead of blocking forever.
        try:
            while True:
                self._queue.get_nowait()
        except queue.Empty:
            pass
        if self._thread.is_alive():
            self._thread.join(timeout=2.0)

    def _run(self) -> None:
        while not self._stop_event.is_set():
            if self._is_paused():
                time.sleep(_PAUSE_POLL_INTERVAL_S)
                continue

            ok, frame = self._video.read()
            if not ok:
                self._put(_SENTINEL)
                return

            # Snapshot: active_channels can be toggled by the main thread's
            # keyboard handling at any moment - a plain dict copy avoids
            # reading it mid-toggle, at the cost of at most one frame's lag
            # on which frame a channel toggle visibly takes effect from (an
            # interactive display setting, not a correctness concern for the
            # OCR reading itself).
            active_channels_snapshot = dict(self._active_channels)
            masks = build_all_masks(frame, active_channels_snapshot)
            combined = build_combined_mask(frame, masks)
            self._put((frame, masks, combined))

    def _put(self, item) -> None:
        while not self._stop_event.is_set():
            try:
                self._queue.put(item, timeout=_PAUSE_POLL_INTERVAL_S)
                return
            except queue.Full:
                continue
