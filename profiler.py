# -*- coding: utf-8 -*-
"""
profiler.py
===========
Lightweight, dependency-free per-stage timing helper for the main.py real-time
loop. Wrap any block with `with profiler.measure("Stage Name"):` to time it in
milliseconds; call `profiler.end_frame()` once per processed frame to print
the per-frame report and roll the numbers into the running summary printed by
`profiler.print_summary()` at shutdown.

Uses time.perf_counter() (monotonic, high resolution). measure() times the
block inside a try/finally, so a stage that raises is still recorded before
the exception propagates - the profiler never swallows or hides an error.
"""

from collections import OrderedDict
from contextlib import contextmanager
import time


class FrameProfiler:
    def __init__(self, print_every_n_frames: int = 1):
        """
        Args:
            print_every_n_frames: print the per-frame stage report every N
                frames (1 = every frame). Stats for print_summary() are
                accumulated every frame regardless of this value.
        """
        self.print_every_n_frames = max(1, print_every_n_frames)
        self._frame_index = 0
        self._current = OrderedDict()  # stage name -> ms, for the frame in progress
        self._totals = OrderedDict()   # stage name -> {sum, min, max, count}

    @contextmanager
    def measure(self, stage_name: str):
        """Times the wrapped block and adds it to `stage_name` for the current
        frame. Safe to call more than once per frame with the same stage_name
        (e.g. two separate drawing steps both counted as "Visualization") -
        the durations accumulate."""
        start = time.perf_counter()
        try:
            yield
        finally:
            self._add(stage_name, (time.perf_counter() - start) * 1000.0)

    def _add(self, stage_name: str, elapsed_ms: float) -> None:
        self._current[stage_name] = self._current.get(stage_name, 0.0) + elapsed_ms
        stats = self._totals.setdefault(
            stage_name, {"sum": 0.0, "min": float("inf"), "max": 0.0, "count": 0}
        )
        stats["sum"] += elapsed_ms
        stats["min"] = min(stats["min"], elapsed_ms)
        stats["max"] = max(stats["max"], elapsed_ms)
        stats["count"] += 1

    def end_frame(self) -> None:
        """Call once per processed frame, after all measure() blocks for that
        frame have closed. Computes Frame Total / FPS, prints the report
        (respecting print_every_n_frames), then resets for the next frame."""
        self._frame_index += 1
        total_ms = sum(self._current.values())
        fps = 1000.0 / total_ms if total_ms > 0 else 0.0
        self._add("Frame Total", total_ms)

        if self._frame_index % self.print_every_n_frames == 0:
            self._print_frame_report(fps)

        self._current = OrderedDict()

    def _print_frame_report(self, fps: float) -> None:
        print(f"\nFrame: {self._frame_index}")
        for name, ms in self._current.items():
            print(f"{name:<22}: {ms:6.2f} ms")
        print(f"{'FPS':<22}: {fps:6.2f}")
        print("-" * 40)

    def print_summary(self) -> None:
        """Prints Avg/Min/Max/Percent per stage plus overall totals. Safe to
        call even if no frames were profiled."""
        if not self._totals:
            return

        print("\n===== PERFORMANCE SUMMARY =====\n")
        print(f"{'Stage':<22}{'Avg(ms)':>10}{'Min(ms)':>10}{'Max(ms)':>10}{'Percent':>10}")

        grand_total = self._totals.get("Frame Total", {}).get("sum", 0.0)
        for name, stats in self._totals.items():
            if name == "Frame Total":
                continue
            avg = stats["sum"] / stats["count"]
            pct = (stats["sum"] / grand_total * 100.0) if grand_total > 0 else 0.0
            print(f"{name:<22}{avg:>10.1f}{stats['min']:>10.1f}{stats['max']:>10.1f}{pct:>9.1f}%")

        ft = self._totals.get("Frame Total")
        if ft:
            avg = ft["sum"] / ft["count"]
            print(f"\nFrames profiled     : {ft['count']}")
            print(f"Total elapsed        : {ft['sum'] / 1000:.2f} s")
            print(f"Frame Total avg/min/max: {avg:.2f} / {ft['min']:.2f} / {ft['max']:.2f} ms")
