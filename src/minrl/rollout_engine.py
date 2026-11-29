"""RolloutEngine: plays rollouts, and schedules many of them at once."""
from __future__ import annotations

import asyncio
import time
import uuid
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

from minrl import profiling
from minrl.agents.agent import BaseAgent
from minrl.envs.env import env
from minrl.types import Rollout, Step, RolloutRequest, Group

Actor = Tuple[BaseAgent, env]  # one fresh, stateful (agent, env) pair

_COUNTS = ("busy_s", "groups", "rollouts", "tokens", "latency_s")


class RolloutStats:
    """Generation time and volume, per step and for the run.

    ``busy_s`` is wall-clock time with at least one group generating, including
    time vLLM is paused for a weight sync; ``latency_s`` sums each group's own time.
    """

    def __init__(self):
        self.step = dict.fromkeys(_COUNTS, 0.0)
        self.run = dict.fromkeys(_COUNTS, 0.0)
        self.step_max = self.run_max = 0.0  # slowest group's latency
        self._active = 0
        self._since = 0.0

    def started(self) -> None:
        if not self._active:
            self._since = time.perf_counter()
        self._active += 1

    def finished(self, rollouts: Optional[List[Rollout]], latency: float) -> None:
        self._active -= 1
        if not self._active:
            self._add("busy_s", time.perf_counter() - self._since)
        if rollouts is None:  # cancelled or failed
            return
        self._add("groups", 1)
        self._add("rollouts", len(rollouts))
        self._add("tokens", sum(_sampled_tokens(r) for r in rollouts))
        self._add("latency_s", latency)
        self.step_max, self.run_max = max(self.step_max, latency), max(self.run_max, latency)

    def _add(self, key: str, value: float) -> None:
        self.step[key] += value
        self.run[key] += value

    def _flush(self) -> None:
        """Count the busy stretch still running up to now."""
        if self._active:
            now = time.perf_counter()
            self._add("busy_s", now - self._since)
            self._since = now

    def pop_step(self) -> Dict[str, float]:
        self._flush()
        step = {**self.step, "latency_max": self.step_max}
        self.step, self.step_max = dict.fromkeys(_COUNTS, 0.0), 0.0
        return step

    def totals(self) -> Dict[str, float]:
        self._flush()
        return {**self.run, "latency_max": self.run_max}


def _sampled_tokens(r: Rollout) -> int:
    masks = [r.action_mask] if r.action_mask is not None else [s.action_mask for s in r.steps]
    return sum(sum(m) for m in masks if m)


class RolloutEngine:
    """Plays ``make()``-built (agent, env) pairs, ``concurrency`` requests at once.

    A request is ``group_size`` rollouts under one shared seed. It carries a
    unique id, can be cancelled while in flight, and is replaced the moment it
    ends, so generation never idles waiting on a consumer.
    """

    def __init__(
        self,
        make: Callable[[], Actor],
        *,
        max_steps: int = 100,
        group_size: int = 1,
        concurrency: int = 1,
        max_queued: Optional[int] = None,
        seed: int = 0,
    ):
        if min(max_steps, group_size, concurrency) <= 0:
            raise ValueError("max_steps, group_size and concurrency must be positive")
        self.make = make
        self.max_steps = max_steps
        self.group_size = group_size
        self.concurrency = concurrency
        self.tick = 0
        self.next_seed = seed
        self._queue: "asyncio.Queue[tuple]" = asyncio.Queue(maxsize=max_queued or concurrency)
        self._requests: Dict[str, asyncio.Task] = {}
        self._closed = False
        self.stats = RolloutStats()

    # ---- playing ---------------------------------------------------------

    async def one_rollout(self, request: RolloutRequest) -> Rollout:
        """Act/step until the env ends, the agent runs out of context, or ``max_steps``."""
        agent, environment = request.agent, request.env
        agent.reset()
        r = Rollout(index=0, steps=[], total_reward=0.0, terminated=False, truncated=False, info={})
        obs, _ = await environment.env_reset(seed=request.seed)
        for step in range(self.max_steps):
            action = await agent.act(obs)
            out = await environment.env_step(action)
            span = getattr(agent, "last_span", None)
            r.steps.append(Step(
                index=step,
                prev_obs=obs,
                action=action,
                next_obs=out.obs,
                reward=out.reward,
                terminated=out.terminated,
                truncated=out.truncated,
                info=out.info,
                token_ids=None if span else getattr(agent, "last_token_ids", None),
                logprobs=None if span else getattr(agent, "last_logprobs", None),
                action_mask=None if span else getattr(agent, "last_action_mask", None),
                span=span,
                finish_reason=getattr(agent, "last_finish_reason", None)))
            r.total_reward += out.reward
            r.terminated = out.terminated
            r.truncated = out.truncated
            r.info = out.info
            obs = out.obs
            if out.terminated or out.truncated:
                break
            if getattr(agent, "truncated", False):
                r.truncated = True
                break
        r.index = len(r.steps)
        if r.steps and r.steps[-1].span is not None:
            r.token_ids = list(agent.last_token_ids)
            r.logprobs = list(agent.last_logprobs)
            r.action_mask = list(agent.last_action_mask)
        return r

    async def generate_rollout(self, requests: List[RolloutRequest]) -> List[Rollout]:
        """Play every request concurrently."""
        return list(await asyncio.gather(*(self.one_rollout(r) for r in requests)))

    # ---- scheduling ------------------------------------------------------

    async def __aenter__(self) -> "RolloutEngine":
        for _ in range(self.concurrency):
            self._submit()
        return self

    async def __aexit__(self, *_) -> None:
        await self.aclose()

    def _submit(self) -> str:
        """Launch one request; returns its id without waiting for it."""
        request_id, seed = uuid.uuid4().hex, self.next_seed
        self.next_seed += 1
        requests = [RolloutRequest(*self.make(), seed=seed) for _ in range(self.group_size)]
        task = asyncio.ensure_future(self._play(request_id, requests, self.tick))
        self._requests[request_id] = task
        # A done callback, not a try/finally inside _play: a task cancelled
        # before its first step never runs its own body, but this always fires.
        task.add_done_callback(lambda _t, rid=request_id: self._on_done(rid))
        return request_id

    async def _play(self, request_id: str, requests: List[RolloutRequest], started: int) -> None:
        """Play one request and queue its result; the put is what applies backpressure."""
        t0 = time.perf_counter()
        self.stats.started()
        rollouts = error = None
        with profiling.span(f"group {request_id[:6]}", "rollouts", seed=requests[0].seed) as args:
            try:
                rollouts = await self.generate_rollout(requests)
            except Exception as e:  # noqa: BLE001 -- handed to the consumer, not swallowed
                error = e
            finally:
                latency = time.perf_counter() - t0
                self.stats.finished(rollouts, latency)
            if rollouts is not None:
                tokens = sum(_sampled_tokens(r) for r in rollouts)
                args.update(tokens=tokens, reward=sum(r.total_reward for r in rollouts) / len(rollouts))
                if profiling.DEBUG >= 2:
                    print(f"  rollout {request_id[:6]} {len(rollouts):3d} rollouts {tokens:7d} tok "
                          f"{latency:6.2f}s {tokens / latency:6.0f} tok/s  reward {args['reward']:+.2f}")
        await self._queue.put((request_id, started, rollouts, error))

    def _on_done(self, request_id: str) -> None:
        """Drop a finished request and start its replacement."""
        self._requests.pop(request_id, None)
        if not self._closed:
            self._submit()

    def cancel(self, request_id: str) -> bool:
        """Cancel an in-flight request; ``False`` if it already finished."""
        task = self._requests.get(request_id)
        if task is None:
            return False
        task.cancel()
        return True

    async def generate(self) -> Group:
        """The oldest finished request, blocking until one is ready."""
        request_id, started, rollouts, error = await self._queue.get()
        if error is not None:
            raise error
        staleness = self.tick - started
        self.tick += 1
        return Group(request_id, rollouts, staleness)

    async def aclose(self) -> None:
        """Cancel every in-flight request and stop replacing them."""
        self._closed = True
        tasks = list(self._requests.values())
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

    # ---- checkpointing ---------------------------------------------------

    def state_dict(self) -> Dict[str, int]:
        """The seed cursor and clock. Requests in flight or queued at save time
        are not replayed on restore; their prompts simply come round again."""
        return {"next_seed": self.next_seed, "tick": self.tick}

    async def restore(self, state: Dict[str, int]) -> None:
        """Drop everything in flight and continue from ``state``'s cursor."""
        await self.aclose()
        while not self._queue.empty():
            self._queue.get_nowait()
        self.next_seed, self.tick = state["next_seed"], state["tick"]
        self._closed = False
        await self.__aenter__()
