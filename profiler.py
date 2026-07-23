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

measure_roi() is the same idea but for a stage made of several real,
individually-timed items within one frame (e.g. one recognizer preprocessing
call per detected text region) - each item's duration is kept for a
per-item breakdown in the frame report, on top of the usual aggregate.
record_value()/peek() let a caller compose an exact derived total (a sum of
other already-measured real stages) without estimating anything - see
ocr_backend/paddle_backend.py's "Recognition Total" for the pattern.
"""

from collections import OrderedDict
from contextlib import contextmanager
from typing import Iterable, Optional
import time


class FrameProfiler:
    def __init__(self, print_every_n_frames: int = 1, blank_line_after: Optional[Iterable[str]] = None):
        """
        Args:
            print_every_n_frames: print the per-frame stage report every N
                frames (1 = every frame). Stats for print_summary() are
                accumulated every frame regardless of this value.
            blank_line_after: stage names after which the per-frame report
                prints a blank line, purely to visually group related stages
                (e.g. all "Detection *" stages together). Cosmetic only -
                does not affect measurement or print_summary().
        """
        self.print_every_n_frames = max(1, print_every_n_frames)
        self._blank_line_after = set(blank_line_after or ())
        self._frame_index = 0
        self._current = OrderedDict()      # stage name -> ms, for the frame in progress
        self._current_items = OrderedDict()  # stage name -> [ms, ms, ...] for measure_roi() stages, this frame
        self._totals = OrderedDict()       # stage name -> {sum, min, max, count} (every individual measurement)
        self._item_counts = OrderedDict()  # stage name -> {frames, items} across all frames, for measure_roi() stages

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

    @contextmanager
    def measure_roi(self, stage_name: str):
        """Like measure(), for a stage that is really N separate real calls
        within one frame (e.g. one recognizer preprocess call per detected
        text region). Each call's duration is kept in order for a per-item
        breakdown in the frame report, in addition to feeding the same
        aggregate stats measure() would (so Frame Total / print_summary()
        work identically either way)."""
        start = time.perf_counter()
        try:
            yield
        finally:
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            self._add(stage_name, elapsed_ms)
            self._current_items.setdefault(stage_name, []).append(elapsed_ms)

    def record_value(self, stage_name: str, elapsed_ms: float) -> None:
        """Directly records an already-known duration (ms) under `stage_name`
        for the current frame, as if measure() had wrapped a block that took
        exactly that long. For EXACT derived totals only (e.g. a sum of other
        real stages already measured this frame via peek()) - never for a
        guessed or estimated value."""
        self._add(stage_name, elapsed_ms)

    def peek(self, stage_name: str) -> float:
        """Returns the ms accumulated under `stage_name` so far in the frame
        currently being measured (0.0 if nothing recorded yet). Read-only."""
        return self._current.get(stage_name, 0.0)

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
        """Call once per processed frame, after all measure()/measure_roi()
        blocks for that frame have closed. Computes Frame Total / FPS, prints
        the report (respecting print_every_n_frames), then resets for the
        next frame."""
        self._frame_index += 1
        total_ms = sum(ms for name, ms in self._current.items())
        fps = 1000.0 / total_ms if total_ms > 0 else 0.0
        self._add("Frame Total", total_ms)

        for stage_name, items in self._current_items.items():
            counts = self._item_counts.setdefault(stage_name, {"frames": 0, "items": 0})
            counts["frames"] += 1
            counts["items"] += len(items)

        if self._frame_index % self.print_every_n_frames == 0:
            self._print_frame_report(fps)

        self._current = OrderedDict()
        self._current_items = OrderedDict()

    def _print_frame_report(self, fps: float) -> None:
        print(f"\nFrame: {self._frame_index}\n")
        for name, ms in self._current.items():
            if name == "Frame Total":
                continue
            if name in self._current_items:
                self._print_item_breakdown(name)
            else:
                print(f"{name:<25}: {ms:6.2f} ms")
            if name in self._blank_line_after:
                print()
        print(f"\n{'Frame Total':<25}: {self._current.get('Frame Total', 0.0):6.2f} ms")
        print(f"{'FPS':<25}: {fps:6.2f}")
        print("-" * 40)

    def _print_item_breakdown(self, stage_name: str) -> None:
        items = self._current_items[stage_name]
        print(f"{stage_name} ROI Count: {len(items)}")
        print()
        for i, ms in enumerate(items, start=1):
            print(f"ROI{i} {stage_name:<18}: {ms:6.2f} ms")
        print()
        print(f"{stage_name} Total     : {sum(items):6.2f} ms")
        print(f"Average ROI {stage_name}: {sum(items) / len(items):6.2f} ms")
        print(f"Fastest ROI {stage_name}: {min(items):6.2f} ms")
        print(f"Slowest ROI {stage_name}: {max(items):6.2f} ms")

    def get_stage_summary(self) -> list:
        """Structured counterpart to print_summary()'s per-stage table, for
        callers that want the numbers (e.g. benchmark/perf_benchmark.py
        writing a CSV report) instead of stdout text. Returns one dict per
        stage (excluding "Frame Total", same as print_summary()'s loop):
        {stage, avg_ms, min_ms, max_ms, count, percent}. Empty list if no
        frames were profiled yet."""
        if not self._totals:
            return []

        grand_total = self._totals.get("Frame Total", {}).get("sum", 0.0)
        rows = []
        for name, stats in self._totals.items():
            if name == "Frame Total":
                continue
            rows.append({
                "stage": name,
                "avg_ms": stats["sum"] / stats["count"],
                "min_ms": stats["min"],
                "max_ms": stats["max"],
                "count": stats["count"],
                "percent": (stats["sum"] / grand_total * 100.0) if grand_total > 0 else 0.0,
            })
        return rows

    def get_frame_total_summary(self) -> Optional[dict]:
        """Structured counterpart to print_summary()'s "Frame Total"/FPS
        block: {frames, total_elapsed_ms, avg_ms, min_ms, max_ms}, or None
        if no frames were profiled yet."""
        ft = self._totals.get("Frame Total")
        if not ft:
            return None
        return {
            "frames": ft["count"],
            "total_elapsed_ms": ft["sum"],
            "avg_ms": ft["sum"] / ft["count"],
            "min_ms": ft["min"],
            "max_ms": ft["max"],
        }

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

        for stage_name, counts in self._item_counts.items():
            item_stats = self._totals.get(stage_name)
            if not item_stats:
                continue
            print(f"\n{stage_name} Summary")
            print(f"Frames Processed          : {counts['frames']}")
            print(f"Average ROI Count         : {counts['items'] / counts['frames']:.2f}")
            related_total = self._totals.get(f"{stage_name.split()[0]} Total")
            if related_total:
                print(f"Average Recognition Time  : {related_total['sum'] / related_total['count']:.2f} ms")
            print(f"Average Per ROI           : {item_stats['sum'] / item_stats['count']:.2f} ms")
            print(f"Minimum ROI Time          : {item_stats['min']:.2f} ms")
            print(f"Maximum ROI Time          : {item_stats['max']:.2f} ms")
            print(f"Total ROI Processed       : {item_stats['count']}")
