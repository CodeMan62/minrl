"""Profiling, switched on by environment variables like tinygrad's.

    DEBUG=1    one line per training step: phases, tokens/s, TFLOPS, generation
    DEBUG=2    also one line per rollout group as it finishes
    PROFILE=1  record a timeline of trainer phases, rollout groups, vLLM requests and
               weight pushes; written to PROFILE_PATH (minrl_profile.json) at exit,
               open it in https://ui.perfetto.dev

``with timer("name"):`` or ``@timer`` adds a phase: it is summed into ``perf/*``
and the end-of-run table, and shows on the PROFILE timeline.
"""
from __future__ import annotations

import atexit
import functools
import itertools
import json
import os
import threading
import time
from contextlib import contextmanager
from typing import Any, Callable, Dict, Iterator, List, Tuple, Union

DEBUG = int(os.getenv("DEBUG", "0"))
PROFILE = int(os.getenv("PROFILE", "0"))
PROFILE_PATH = os.getenv("PROFILE_PATH", "minrl_profile.json")

# ---- timeline -------------------------------------------------------------

LANES = ("trainer", "rollouts", "vllm")  # one Perfetto process each
_events: List[Dict[str, Any]] = []
_ids = itertools.count()
_T0 = time.perf_counter_ns()


def _us() -> float:
    return (time.perf_counter_ns() - _T0) / 1e3


@contextmanager
def span(name: str, lane: str = "trainer", **args) -> Iterator[Dict[str, Any]]:
    """A timeline range; overlapping spans in a lane get their own rows. Yields its args to fill in."""
    if not PROFILE:
        yield args
        return
    start = _us()
    try:
        yield args
    finally:
        pid, sid = LANES.index(lane), next(_ids)
        base = {"name": name, "cat": lane, "id": sid, "pid": pid, "tid": 0}
        _events.append({**base, "ph": "b", "ts": start, "args": args})
        _events.append({**base, "ph": "e", "ts": _us()})


def marker(name: str, lane: str = "trainer") -> None:
    """A point on the timeline, e.g. a weight push."""
    if PROFILE:
        _events.append({"name": name, "ph": "i", "s": "g", "ts": _us(), "pid": LANES.index(lane), "tid": 0})


def write_profile(path: str = PROFILE_PATH) -> None:
    if not _events:
        return
    names = [{"name": "process_name", "ph": "M", "pid": i, "args": {"name": lane}} for i, lane in enumerate(LANES)]
    with open(path, "w") as f:
        json.dump({"traceEvents": names + _events, "displayTimeUnit": "ms"}, f)
    print(f"PROFILE: {len(_events) // 2} events -> {path} (open in https://ui.perfetto.dev)")


if PROFILE and os.getenv("RANK", "0") == "0":
    atexit.register(write_profile)

# ---- phase timers ---------------------------------------------------------


class Timer:
    """Wall-clock seconds per name, per step and for the whole run."""

    def __init__(self):
        self._lock = threading.Lock()
        self._step: Dict[str, float] = {}
        self._run: Dict[str, float] = {}

    @contextmanager
    def __call__(self, name: str) -> Iterator[None]:
        start = time.perf_counter()
        try:
            with span(name):
                yield
        finally:
            self.add(name, time.perf_counter() - start)

    def add(self, name: str, seconds: float) -> None:
        with self._lock:
            self._step[name] = self._step.get(name, 0.0) + seconds
            self._run[name] = self._run.get(name, 0.0) + seconds

    def pop_step(self) -> Dict[str, float]:
        """Seconds per name since the last call."""
        with self._lock:
            step, self._step = self._step, {}
        return step

    def totals(self) -> Dict[str, float]:
        with self._lock:
            return dict(self._run)

    def reset(self) -> None:
        with self._lock:
            self._step, self._run = {}, {}

    def summary(self, wall: float, phases: Tuple[str, ...]) -> str:
        """Run time by phase as a table; time no phase covers is ``other``."""
        totals = self.totals()
        rows = [(name, totals.get(name, 0.0)) for name in phases]
        rows.append(("other", max(wall - sum(s for _, s in rows), 0.0)))
        rows += sorted((n, s) for n, s in totals.items() if n not in phases)
        width = max(len(n) for n, _ in rows)
        lines = [f"  {'phase':<{width}}  {'total':>9}  {'share':>6}"]
        for name, seconds in rows:
            share = seconds / wall if wall > 0 else 0.0
            lines.append(f"  {name:<{width}}  {format_seconds(seconds):>9}  {share:>6.1%}")
        lines.append(f"  {'wall':<{width}}  {format_seconds(wall):>9}")
        return "\n".join(lines)


TIMER = Timer()


def timer(name_or_func: Union[str, Callable]):
    """``with timer("name"):`` or ``@timer``."""
    if isinstance(name_or_func, str):
        return TIMER(name_or_func)
    func = name_or_func

    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        with TIMER(func.__name__):
            return func(*args, **kwargs)

    return wrapper


def format_seconds(seconds: float) -> str:
    m, s = divmod(int(round(seconds)), 60)
    h, m = divmod(m, 60)
    return f"{h}h{m:02d}m{s:02d}s" if h else f"{m}m{s:02d}s" if m else f"{seconds:.1f}s"
