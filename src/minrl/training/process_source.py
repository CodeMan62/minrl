"""Run a batch source in its own process, so rollout work never competes with the trainer for the GIL."""
from __future__ import annotations

import multiprocessing as mp
import traceback
from typing import Any, Callable, Dict, Tuple

from minrl.types import Batch, BatchSource


def _serve(conn, build: Callable[..., BatchSource], args: tuple, kwargs: dict) -> None:
    """Child process: build the source, then answer ``(method, args, kwargs)`` requests until ``close``."""
    try:
        source = build(*args, **kwargs)
    except BaseException:
        conn.send(("err", traceback.format_exc()))
        return
    conn.send(("ok", None))
    while True:
        name, a, kw = conn.recv()
        try:
            fn = getattr(source, name, None)
            result = fn(*a, **kw) if fn is not None else None
            conn.send(("ok", result))
        except BaseException:
            conn.send(("err", traceback.format_exc()))
        if name == "close":
            return


class ProcessSource(BatchSource):
    """A :class:`BatchSource` built by ``build(*args, **kwargs)`` in a child process; calls go over a pipe.

    ``build`` must be picklable (a module-level function). The child never touches CUDA.
    """

    def __init__(self, build: Callable[..., BatchSource], *args, **kwargs):
        ctx = mp.get_context("spawn")
        self._conn, child = ctx.Pipe()
        self._proc = ctx.Process(target=_serve, args=(child, build, args, kwargs), daemon=True)
        self._proc.start()
        child.close()
        self._result()  # wait until the source is built

    def _call(self, name: str, *args, **kwargs) -> Any:
        self._conn.send((name, args, kwargs))
        return self._result()

    def _result(self) -> Any:
        try:
            status, value = self._conn.recv()
        except EOFError:
            raise RuntimeError(f"rollout process exited (code {self._proc.exitcode})") from None
        if status == "err":
            raise RuntimeError(f"rollout process failed:\n{value}")
        return value

    def next_batch(self) -> Batch:
        return self._call("next_batch")

    def prefetch(self) -> None:
        self._call("prefetch")

    def on_policy_update(self, version: int) -> None:
        self._call("on_policy_update", version)

    def rollout_report(self) -> Tuple[str, Dict[str, float]]:
        return self._call("rollout_report")

    def state_dict(self) -> Dict[str, Any]:
        return self._call("state_dict")

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        self._call("load_state_dict", state)

    def close(self) -> None:
        if self._proc.is_alive():
            self._call("close")
            self._proc.join(timeout=30)
        self._conn.close()
