"""Fully-async rollouts: generation runs ahead of the trainer by at most ``max_staleness`` policy versions.

Select it with ``--rollout-source-path minrl.training.fully_async.FullyAsyncRolloutSource``.
Versions are optimizer steps; the trainer reports each weight push through
:meth:`FullyAsyncRolloutSource.on_policy_update`. Batch ``n`` is trained on by
version ``n``, so a group started under version ``v`` is ``n - v`` versions
stale when trained on. Admission, drop-on-arrival and cancellation keep that
within ``max_staleness``. ``max_staleness=0`` is synchronous on-policy RL.
"""
from __future__ import annotations

import asyncio
import time
import uuid
from dataclasses import dataclass
from typing import Callable, Dict, List

from minrl.rollout_engine import Actor, RolloutEngine
from minrl.training.sources import RolloutSource, _varies
from minrl.types import Batch, Rollout, RolloutRequest


@dataclass(frozen=True)
class VersionedGroup:
    request_id: str
    rollouts: List[Rollout]
    version_start: int
    version_end: int


class FullyAsyncEngine(RolloutEngine):
    """A :class:`RolloutEngine` whose admission is bounded by policy version, not queue size."""

    def __init__(
        self,
        make: Callable[[], Actor],
        *,
        max_staleness: int,
        groups_per_batch: int,
        **kwargs,
    ):
        super().__init__(make, **kwargs)
        if max_staleness < 0:
            raise ValueError("max_staleness must be non-negative")
        self.max_staleness = max_staleness
        self.groups_per_batch = groups_per_batch
        self.version = 0
        self.served = 0
        self.taken = 0
        self._starts: Dict[str, int] = {}
        self._held = False
        self._queue = asyncio.Queue()

    # ---- admission -------------------------------------------------------

    def _limit(self) -> int:
        return (self.version + self.max_staleness + 1) * self.groups_per_batch

    def _top_up(self) -> None:
        while (
            not self._closed and not self._held
            and len(self._requests) < self.concurrency
            and self.taken + len(self._requests) + self._queue.qsize() < self._limit()
        ):
            self._submit()

    def set_version(self, version: int) -> None:
        self.version, self._held = version, False
        self._top_up()

    def release(self) -> None:
        self.taken -= 1
        self._top_up()

    def cancel_stale(self) -> int:
        stale = [rid for rid, v in self._starts.items() if self.served - v > self.max_staleness]
        for rid in stale:
            self._starts.pop(rid)
            self.cancel(rid)
        return len(stale)

    # ---- scheduling ------------------------------------------------------

    async def __aenter__(self) -> "FullyAsyncEngine":
        self._top_up()
        return self

    def _submit(self) -> str:
        request_id, seed = uuid.uuid4().hex, self.next_seed
        self.next_seed += 1
        requests = [RolloutRequest(*self.make(), seed=seed) for _ in range(self.group_size)]
        task = asyncio.ensure_future(self._play(request_id, requests, self.version))
        self._requests[request_id] = task
        self._starts[request_id] = self.version
        task.add_done_callback(lambda _t, rid=request_id: self._on_done(rid))
        return request_id

    async def _play(self, request_id: str, requests: List[RolloutRequest], started: int) -> None:
        try:
            rollouts = await self.generate_rollout(requests)
        except Exception as e:  # noqa: BLE001 -- handed to the consumer, not swallowed
            self._queue.put_nowait(e)
            return
        self._queue.put_nowait(VersionedGroup(request_id, rollouts, started, self.version))

    def _on_done(self, request_id: str) -> None:
        self._requests.pop(request_id, None)
        self._starts.pop(request_id, None)
        self._top_up()

    async def generate(self) -> VersionedGroup:
        while self._queue.empty():
            self._top_up()
            if not self._requests:
                raise RuntimeError(
                    "no rollouts in flight and none may start: the runtime is still at "
                    f"version {self.version} while batch {self.served} is due. Push weights "
                    "every step, or raise max_staleness to at least sync_every - 1."
                )
            await asyncio.wait(list(self._requests.values()), return_when=asyncio.FIRST_COMPLETED)
        item = self._queue.get_nowait()
        if isinstance(item, BaseException):
            raise item
        self.taken += 1
        return item

    async def aclose(self) -> None:
        await super().aclose()
        self._starts.clear()

    # ---- checkpointing ---------------------------------------------------

    def state_dict(self) -> Dict[str, int]:
        return {"next_seed": self.next_seed, "served": self.served}

    async def restore(self, state: Dict[str, int]) -> None:
        await self.aclose()
        while not self._queue.empty():
            self._queue.get_nowait()
        self.next_seed, self.served = state["next_seed"], state["served"]
        self.taken = self.served * self.groups_per_batch
        self.version, self._held, self._closed = self.served, True, False


class FullyAsyncRolloutSource(RolloutSource):
    """:class:`RolloutSource` with policy-version staleness control.

    ``meta`` adds ``stale_dropped``, ``version_span``, ``wait_s``, ``in_flight``
    and ``queued``; ``staleness`` is in policy versions.
    """

    def __init__(self, make: Callable[[], Actor], *, max_staleness: int = 1, **kwargs):
        self.max_staleness = max_staleness
        super().__init__(make, **kwargs)

    def _engine(self, make: Callable[[], Actor], **kwargs) -> FullyAsyncEngine:
        kwargs.pop("max_queued", None)
        return FullyAsyncEngine(
            make, max_staleness=self.max_staleness, groups_per_batch=self.groups_per_batch, **kwargs,
        )

    async def _batch(self) -> Batch:
        engine, n = self.engine, self.groups_per_batch
        engine.cancel_stale()
        kept: List[VersionedGroup] = []
        uniform: List[VersionedGroup] = []
        stale = draws = 0
        while len(kept) < n and draws < n * self.max_redraws:
            group = await engine.generate()
            if engine.served - group.version_start > self.max_staleness:
                engine.release()
                stale += 1
                continue
            draws += 1
            if not self.drop_uniform or _varies(group):
                kept.append(group)
            else:
                engine.release()
                uniform.append(group)
        short = n - len(kept)
        groups, dropped = kept + uniform[:short], uniform[short:]
        engine.taken += short

        staleness = [engine.served - g.version_start for g in groups]
        span = [g.version_end - g.version_start for g in groups]
        drawn = [r.total_reward for g in groups + dropped for r in g.rollouts]
        engine.served += 1
        return Batch(
            rollouts=[r for g in groups for r in g.rollouts],
            meta={
                "staleness": sum(staleness) / len(staleness),
                "staleness_max": float(max(staleness)),
                "version_span": sum(span) / len(span),
                "dropped_groups": float(len(dropped)),
                "stale_dropped": float(stale),
                "sampled_return": sum(drawn) / len(drawn),
                "in_flight": float(len(engine._requests)),
                "queued": float(engine._queue.qsize()),
            },
        )

    def prefetch(self) -> None:
        if self._prefetched is None:
            self._prefetched = self._call(self._batch())

    def next_batch(self) -> Batch:
        if self._prefetched is not None:
            batch, self._prefetched = self._prefetched, None
            batch.meta["wait_s"] = 0.0
            return batch
        start = time.monotonic()
        batch = self._call(self._batch())
        batch.meta["wait_s"] = time.monotonic() - start
        return batch

    async def _set_version(self, version: int) -> None:
        self.engine.set_version(version)

    def on_policy_update(self, version: int) -> None:
        """Called by the trainer once the runtime serves the policy after ``version`` steps."""
        self._call(self._set_version(version))
