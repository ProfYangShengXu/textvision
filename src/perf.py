"""Timing instrumentation: per-stage ms + end-to-end FPS + JSON report."""

from __future__ import annotations

import json
import time
from collections import defaultdict, deque
from contextlib import contextmanager
from typing import Deque, Dict


class Perf:
    """Accumulates named stage timings (milliseconds)."""

    def __init__(self, window: int = 30):
        self.total: Dict[str, float] = defaultdict(float)
        self.count: Dict[str, int] = defaultdict(int)
        self._t0: Dict[str, float] = {}
        self.rolling: Dict[str, Deque[float]] = defaultdict(lambda: deque(maxlen=window))
        self.frames = 0
        self.wall0 = time.perf_counter()
        self.wall_end: float | None = None

    # -- context manager: with perf.stage("detect"): ...
    @contextmanager
    def stage(self, name: str):
        t = time.perf_counter()
        try:
            yield
        finally:
            self.add(name, (time.perf_counter() - t) * 1000.0)

    def add(self, name: str, ms: float) -> None:
        self.total[name] += ms
        self.count[name] += 1
        self.rolling[name].append(ms)

    def tick(self, n: int = 1) -> None:
        self.frames += n

    def avg(self, name: str) -> float:
        c = self.count.get(name, 0)
        return self.total[name] / c if c else 0.0

    def roll_avg(self, name: str) -> float:
        d = self.rolling.get(name)
        return (sum(d) / len(d)) if d else 0.0

    @property
    def wall(self) -> float:
        return (self.wall_end or time.perf_counter()) - self.wall0

    @property
    def fps(self) -> float:
        w = self.wall
        return self.frames / w if w > 0 else 0.0

    def finish(self) -> None:
        self.wall_end = time.perf_counter()

    def summary(self) -> dict:
        self.finish()
        return {
            "frames": self.frames,
            "wall_s": round(self.wall, 3),
            "e2e_fps": round(self.fps, 2),
            "stages_avg_ms": {k: round(self.avg(k), 2) for k in sorted(self.total)},
            "stages_total_ms": {k: round(v, 1) for k, v in sorted(self.total.items())},
            "stages_calls": {k: self.count[k] for k in sorted(self.count)},
        }

    def dump(self, path: str) -> dict:
        s = self.summary()
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(s, fh, indent=2, ensure_ascii=False)
        return s

    def line(self) -> str:
        parts = [f"{k}={self.roll_avg(k):5.1f}ms" for k in ("detect", "render", "decode", "write")
                 if self.count.get(k)]
        return f"fps={self.fps:5.1f} " + " ".join(parts)


class FpsMeter:
    """Simple sliding-window FPS for live/camera mode."""

    def __init__(self, window: int = 30):
        self.dq: Deque[float] = deque(maxlen=window)
        self.last: float | None = None

    def tick(self) -> float:
        now = time.perf_counter()
        if self.last is not None:
            self.dq.append(now - self.last)
        self.last = now
        if not self.dq:
            return 0.0
        avg = sum(self.dq) / len(self.dq)
        return 1.0 / avg if avg > 0 else 0.0

    def reset(self) -> None:
        self.dq.clear()
        self.last = None
