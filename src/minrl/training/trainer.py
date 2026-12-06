"""The one update loop."""
from __future__ import annotations

import contextlib
import os
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
from typing import Dict, Iterator, Optional
import torch
import torch.optim as optim
from torch import nn
from vllm.distributed.device_communicators.pynccl import PyNcclCommunicator
from vllm.distributed.utils import StatelessProcessGroup
from minrl.utils import profiling
from minrl.inference.vllm_client import VLLMClient
from minrl.loggers import Logger
from minrl.utils.profiling import TIMER, timer
from minrl.training import checkpoint, dist
from minrl.training.algorithms import Algorithm
from minrl.training.config import TrainerConfig
from minrl.types import Batch, BatchSource

#: timed phases of a step; ``eval`` is timed by the caller
PHASES = ("wait", "train", "sync", "ckpt", "eval")


def _perf(seconds: Dict[str, float], step_s: float, n_tokens: float) -> Dict[str, float]:
    perf = {f"perf/{k}_time": v for k, v in seconds.items()}
    perf["perf/step_time"] = step_s
    perf["perf/wait_time_ratio"] = seconds.get("wait", 0.0) / step_s if step_s > 0 else 0.0
    perf["perf/tok_per_s"] = n_tokens / step_s if step_s > 0 else 0.0
    if seconds.get("train"):
        perf["perf/train_tok_per_s"] = n_tokens / seconds["train"]
    return perf


def _debug_line(step: int, s: Dict[str, float]) -> str:
    """DEBUG=1: one step at a glance."""
    line = (
        f"*** step {step:>5} {s['perf/step_time']:7.2f}s | "
        f"wait {s.get('perf/wait_time', 0):6.2f}s  train {s.get('perf/train_time', 0):6.2f}s  "
        f"sync {s.get('perf/sync_time', 0):5.2f}s | "
        f"{s.get('perf/train_tok_per_s', 0):7.0f} tok/s  {s.get('perf/train_tflops', 0):5.1f} TFLOPS"
    )
    return line


def _item_len(it) -> int:
    """Longest sequence in an item (DPO items are (chosen, rejected) pairs)."""
    return max(len(s.token_ids) for s in (it if isinstance(it, tuple) else (it,)))


def _forwarded_tokens(items) -> int:
    """Tokens the model runs over this step; DPO items are (chosen, rejected) pairs."""
    return sum(len(s.token_ids) for it in items for s in (it if isinstance(it, tuple) else (it,)))


def _chunks(items, max_seqs: int, max_tokens: int):
    """Pack length-sorted items into micro-batches within max_seqs and max_tokens padded tokens."""
    if max_tokens <= 0:
        return [items[i : i + max_seqs] for i in range(0, len(items), max_seqs)]
    out, cur, longest = [], [], 0
    for it in items:
        n = _item_len(it)
        longest = max(longest, n)
        if cur and ((len(cur) + 1) * longest > max_tokens or len(cur) >= max_seqs):
            out.append(cur)
            cur, longest = [], n
        cur.append(it)
    if cur:
        out.append(cur)
    return out


def padded(chunk) -> int:
    """Tokens a micro-batch costs: every row is padded to its longest."""
    return len(chunk) * max(_item_len(it) for it in chunk)

def balanced_chunks(items, max_seqs: int, max_tokens: int):
    """This rank's micro-batches after pooling every rank's items and dealing near-equal padded-token load."""
    world, rank = dist.world_size(), dist.rank()
    pooled = [None] * world
    torch.distributed.all_gather_object(pooled, items)
    every = sorted((it for part in pooled for it in part), key=_item_len)  # stable: same on every rank
    chunks = _chunks(every, max_seqs, max_tokens)
    if len(chunks) < world:
        return None  # too few to deal; each rank keeps its own
    cap = -(-len(chunks) // world)
    load, mine = [0] * world, [[] for _ in range(world)]
    # Longest-first greedy onto the least-loaded rank that still has room (ties -> lowest rank).
    for i in sorted(range(len(chunks)), key=lambda i: -padded(chunks[i])):
        r = min((r for r in range(world) if len(mine[r]) < cap), key=lambda r: (load[r], r))
        mine[r].append(i)
        load[r] += padded(chunks[i])
    # Ascending length on each rank: the longest micro-batch runs last, so its backward is the
    # longest window for the reduce-scatter that follows it to overlap with.
    return [chunks[i] for i in sorted(mine[rank])]


def _zero_adv(it):
    """Copy of an item with advantage 0: forward-only filler."""
    if isinstance(it, tuple):
        return tuple(_zero_adv(x) for x in it)
    return replace(it, advantages=0.0)


def _split_n(chunks, n: int):
    """Grow chunks to n (split the largest, else zero-advantage filler) so FSDP ranks match."""
    while len(chunks) < n:
        splittable = [i for i, c in enumerate(chunks) if len(c) > 1]
        if not splittable:
            filler = min((c[0] for c in chunks), key=_item_len)
            chunks.append([_zero_adv(filler)])
            continue
        i = max(splittable, key=lambda j: len(chunks[j]) * _item_len(chunks[j][-1]))
        c = chunks.pop(i)
        mid = len(c) // 2
        chunks[i:i] = [c[:mid], c[mid:]]
    return chunks


def buckets(params, dtype: Optional[torch.dtype], max_bytes: int):
    """Group ``(name, param)`` in order into ``(name, param, send dtype)`` buckets of one dtype, up to ``max_bytes``."""
    out, size = [], 0
    for name, p in params:
        dt = dtype or p.dtype
        nbytes = p.numel() * dt.itemsize
        if not out or out[-1][0][2] != dt or (size + nbytes > max_bytes and out[-1]):
            out.append([])
            size = 0
        out[-1].append((name, p, dt))
        size += nbytes
    return out

class Trainer:
    """Trainer of minrl"""
    def __init__(
        self,
        model: nn.Module,
        *,
        algorithm: Algorithm,
        source: BatchSource,
        config: TrainerConfig,
        logger: Optional[Logger] = None,
        ref_model: Optional[nn.Module] = None,
        runtime: Optional[VLLMClient] = None,  # where the policy is served; pushed to after each step
    ):
        self.algorithm = algorithm
        self.source = source
        self.cfg = config
        self.logger = logger
        self.runtime = runtime
        self._runtime_link: Optional[PyNcclCommunicator] = None  # rank 0's NCCL group, opened on first push
        self._runtime_dtype: Optional[torch.dtype] = None  # what the runtime serves in; set with the link
        self._dtype_shared = False  # _runtime_dtype sent to every rank (they cut the same sync buckets)
        self._push_exe = ThreadPoolExecutor(max_workers=1)  # background pushes, one at a time
        self._push = None  # the in-flight background push (rank 0)
        self._in_flight: Optional[int] = None  # its version (every rank)
        self.step = 0
        self.tokens = 0  # action tokens trained on so far, across every rank
        self.sequences = 0

        if config.activation_checkpointing:
            model.gradient_checkpointing_enable()
        low = [n for n, p in model.named_parameters() if p.requires_grad and p.dtype != torch.float32]
        if low and dist.is_main():
            # AdamW's second moment (g**2 * (1 - beta2), ~1e-9 for RL gradients)
            # underflows to zero in fp16, so every step silently becomes
            # lr * m / eps -- not Adam -- and small updates round away.
            warnings.warn(
                f"{len(low)} trainable parameters are {model.get_parameter(low[0]).dtype}, not "
                "float32; the optimizer state will lose precision. Load the model in float32 "
                "and let `mixed_precision` pick the compute dtype.",
                stacklevel=2,
            )
        self._n_params = sum(p.numel() for p in model.parameters())  # for perf/train_tflops
        self._fwd_tokens = 0
        # gather(params) and reduce(grads) once
        self.model = self._shard(model, keep_gathered=True)
        # FSDP applies `mixed_precision` itself; unsharded, autocast does it.
        sharded = dist.will_shard(config.strategy)
        device = next(model.parameters()).device
        amp = dist.DTYPES[config.mixed_precision]
        self._amp_dtype = amp if (not sharded and device.type == "cuda" and amp != torch.float32) else None
        # fp16 has no headroom for small gradients; scale the loss so they survive backward.
        self._scaler = (
            torch.amp.GradScaler("cuda") if self._amp_dtype == torch.float16 and not low else None
        )
        self.ref_model = ref_model
        if ref_model is not None:
            # Frozen once here, not re-frozen on every step.
            ref_model.eval()
            for p in ref_model.parameters():
                p.requires_grad_(False)
            # No backward ever follows a ref forward: reshard its root too.
            self.ref_model = self._shard(ref_model, reshard_after_forward=True)
        self.optimizer = self.initialize_optimizer()

    def _shard(self, model: nn.Module, **kwargs) -> nn.Module:
        return dist.shard(
            model,
            strategy=self.cfg.strategy,
            mixed_precision=self.cfg.mixed_precision,
            cpu_offload=self.cfg.cpu_offload,
            **kwargs,
        )

    def initialize_optimizer(self) -> optim.Optimizer:
        return optim.AdamW(
            self.model.parameters(),
            lr=self.cfg.lr,
            weight_decay=self.cfg.weight_decay,
            betas=self.cfg.betas,
            eps=self.cfg.eps,
        )

    def train_step(self) -> Dict[str, float]:
        if self.cfg.prefetch_params:
            # Start this step's parameter all-gather now, so it overlaps waiting for the batch.
            for m in self.model.modules():
                if isinstance(m, dist.FSDPModule):
                    m.unshard(async_op=True)
        # 1. collect experience -- fresh rollouts, or the next slice of a dataset
        with timer("wait"):
            batch = self.source.next_batch()
        cuda = torch.cuda.is_available()
        if cuda:
            torch.cuda.reset_peak_memory_stats()

        with timer("train"):
            algo = self.algorithm
            # 2. credit assignment -- rewards become the weight each token carries
            items, metrics = algo.estimator(batch)
            metrics = {**{k: float(v) for k, v in batch.meta.items() if isinstance(v, (int, float))}, **metrics}

            # Counts over the whole step, across every rank.
            world = dist.world_size()
            n_seqs, n_tokens, n_live = dist.sum_all(
                len(items), metrics["n_tokens"], metrics.get("n_live", len(items))
            )
            metrics["n_tokens"], metrics["n_seqs"] = n_tokens, n_seqs
            self._fwd_tokens = 0
            if not n_live:
                # Nothing to learn from: an all-zero-advantage batch. Stepping
                # anyway would still drift the weights via momentum/weight decay.
                stats = {**metrics, "loss": 0.0, "grad_norm": 0.0, "skipped": 1.0}
                if cuda:
                    stats["perf/peak_mem_gb"] = torch.cuda.max_memory_allocated() / 2**30
                return stats
            if not items:
                raise RuntimeError(
                    f"rank {dist.rank()} has no trainable sequences while others do; "
                    "every rank must forward under FSDP"
                )

            # 3. loss + backward, one micro-batch at a time.  FSDP *averages*
            #    gradients across ranks, so each rank normalizes by its 1/world
            #    share of the global counts: the average then equals the gradient
            #    of one loss over every sequence on every GPU.
            self.model.train()
            self.optimizer.zero_grad(set_to_none=True)

            total_loss = 0.0
            aux: Dict[str, float] = {}
            size = self.cfg.micro_batch_size
            chunks = None
            if world > 1 and self.cfg.balance_ranks:
                with timer("balance"):
                    chunks = balanced_chunks(items, size, self.cfg.micro_batch_tokens)
            if chunks is None:
                # Length-sorted: less padding, same step-wide gradient.
                chunks = _chunks(sorted(items, key=_item_len), size, self.cfg.micro_batch_tokens)
            self._fwd_tokens = sum(_forwarded_tokens(c) for c in chunks)
            if len(chunks) < (n := int(dist.max_all(len(chunks)))):  # FSDP ranks must match
                chunks = _split_n(chunks, n)
            scaler = self._scaler
            for i, chunk in enumerate(chunks):
                with self._autocast():
                    # only true for i = 63 false for 0..62
                    dist.accumulate(self.model, last=i == len(chunks) - 1)
                    loss, extra = algo.loss(
                        self.model, chunk,
                        n_seqs=n_seqs / world, n_tokens=n_tokens / world,
                        ref_model=self.ref_model,
                    )
                (scaler.scale(loss) if scaler else loss).backward()
                total_loss += loss.item()
                # Every metric is already divided by a step-wide count, so summing
                # over micro-batches gives its value for the whole step.
                for k, v in extra.items():
                    aux[k] = aux.get(k, 0.0) + v

            # 4. update the policy
            if scaler:
                scaler.unscale_(self.optimizer)  # clip the true gradients, not the scaled ones
            grad_norm = torch.nn.utils.clip_grad_norm_(
                self.model.parameters(), self.cfg.max_grad_norm
            )
            if scaler:
                scaler.step(self.optimizer)  # skips the step if any gradient overflowed
                scaler.update()
            else:
                self.optimizer.step()

            stats = {
                **metrics,
                **dist.mean_all({**aux, "loss": total_loss}),
                "grad_norm": float(grad_norm),
                "skipped": 0.0,
            }

        if cuda:
            stats["perf/peak_mem_gb"] = torch.cuda.max_memory_allocated() / 2**30
        return stats

    def _autocast(self):
        if self._amp_dtype is None:
            return contextlib.nullcontext()
        return torch.autocast("cuda", dtype=self._amp_dtype)

    def train(self, num_steps: int) -> Iterator[Dict[str, float]]:
        """Run until ``self.step == num_steps``; resumes from a loaded checkpoint.

        Each step also reports ``perf/*`` timings; at the end rank 0 prints the time by phase.
        """
        cfg = self.cfg
        first = self.step
        TIMER.reset()
        start = last = time.perf_counter()
        while self.step < num_steps:
            self.step += 1
            stats = self.train_step()
            self.tokens += int(stats["n_tokens"])
            self.sequences += int(stats["n_seqs"])
            if self.runtime is not None and cfg.sync_every and self.step % cfg.sync_every == 0:
                # in the background the previous push is the newest one known to be served
                served = self._in_flight if cfg.sync_async else self.step
                with timer("sync"):
                    self.push_weights_to_runtime(background=cfg.sync_async)
                self._in_flight = self.step if cfg.sync_async else None
                dist.barrier()  # all ranks label the new policy version together
                if served is not None:
                    self.policy_update(served)
                profiling.marker(f"weights v{self.step}")
            if cfg.ckpt_every and self.step % cfg.ckpt_every == 0:
                with timer("ckpt"):
                    self.save()
            now = time.perf_counter()
            perf = _perf(TIMER.pop_step(), now - last, stats["n_tokens"])
            last = now
            if "perf/train_time" in perf:
                perf["perf/train_tflops"] = 6 * self._n_params * self._fwd_tokens / perf["perf/train_time"] / 1e12
            stats = {**stats, **perf, "step": float(self.step), "tokens": float(self.tokens)}
            if profiling.DEBUG and dist.is_main():
                print(_debug_line(self.step, stats))
            if self.logger and dist.is_main() and cfg.log_every and self.step % cfg.log_every == 0:
                self.logger.log(
                    {(k if k.startswith("perf/") else f"{cfg.log_prefix}/{k}"): v
                     for k, v in stats.items() if k != "step"},
                    step=self.step,
                )
            yield stats
        self.wait_for_push()
        if dist.is_main() and self.step > first:
            self._report_time(time.perf_counter() - start, first)

    def _report_time(self, wall: float, first: int) -> None:
        print(f"\n==== time by phase (rank 0, steps {first + 1}-{self.step}) ====")
        print(TIMER.summary(wall, PHASES))
        if self.logger:
            totals = TIMER.totals()
            self.logger.log_summary({
                "perf/total_wall_time": wall,
                **{f"perf/total_{k}_time": v for k, v in totals.items()},
                **{f"perf/total_{k}_share": totals.get(k, 0.0) / wall for k in PHASES},
            })

    # ---- weight sync ----------------------------------------------------

    def push_weights_to_runtime(self, background: bool = False) -> None:
        """Send the weights to the runtime; ``background`` returns once they are copied out."""
        if self.runtime is None:
            return
        params = list(self.model.named_parameters())
        main = dist.is_main()
        if main:
            self.wait_for_push()
            if self._runtime_link is None:
                self._runtime_link = self._open_runtime_link()
        if not self._dtype_shared:
            # every rank must cut the same buckets; only rank 0 has asked the runtime its dtype
            self._runtime_dtype = dist.broadcast_object(self._runtime_dtype)
            self._dtype_shared = True
        cfg = self.cfg
        device = torch.device("cuda", torch.cuda.current_device())
        # Send in the runtime's own dtype: fp32 master weights would double the
        # traffic only for vLLM to cast them down on arrival.
        grouped = buckets(params, self._runtime_dtype, cfg.sync_bucket_mb * 2**20)

        def gathered():
            """Each bucket, flat, as it lands on rank 0: one gather per bucket, cast before the wire."""
            with torch.no_grad():
                for b in grouped:
                    yield dist.gather_flat([p for _, p, _ in b], b[0][2], device)

        if not main:
            for _ in gathered():
                pass
            return
        meta = [[(name, str(dt).removeprefix("torch."), list(p.shape)) for name, p, dt in b]
                for b in grouped]
        if background:
            flats = list(gathered())
            copied = torch.cuda.current_stream(device).record_event()
            self._push = self._push_exe.submit(self.send, flats, meta, str(self.step), copied)
        else:
            # gather bucket k+1 while bucket k is broadcast to the runtime
            self.send(gathered(), meta, str(self.step))

    def send(self, flats, meta, version: str, copied: Optional[torch.cuda.Event] = None) -> None:
        """Broadcast ``flats`` to the runtime. ``copied`` marks a ready list; without it each flat
        is waited on as it is produced, so a generator's gathers overlap earlier broadcasts."""
        cfg, link = self.cfg, self._runtime_link
        if cfg.sync_pause:
            self.runtime.pause(cfg.sync_pause)
        # The workers sit in receive_weights until the last broadcast lands,
        # so that request runs on a thread while we broadcast. If a broadcast
        # fails they stay stuck in NCCL, so never join the thread on the way out.
        exe = ThreadPoolExecutor(max_workers=1)
        try:
            future = exe.submit(self.runtime.update_weights, meta, version)
            stream = self._sync_stream
            with torch.cuda.device(link.device):
                if copied is not None:
                    stream.wait_event(copied)
                sent = []  # keep each flat alive until its broadcast has run
                for flat in flats:
                    if copied is None:
                        stream.wait_event(torch.cuda.current_stream(link.device).record_event())
                    link.broadcast(flat, src=0, stream=stream)
                    sent.append(flat)
                stream.synchronize()
            future.result()
        finally:
            exe.shutdown(wait=False)
        if cfg.sync_pause:
            self.runtime.resume()

    def wait_for_push(self) -> None:
        """Block until a background push has landed in the runtime (rank 0; a no-op elsewhere)."""
        if self._push is not None:
            push, self._push = self._push, None
            push.result()

    def policy_update(self, version: Optional[int] = None) -> None:
        update = getattr(self.source, "on_policy_update", None)
        if update is not None:
            update(self.step if version is None else version)

    def _open_runtime_link(self) -> PyNcclCommunicator:
        """Rank 0 forms one NCCL group with the runtime's workers: itself as rank 0, them after."""
        cfg = self.cfg
        health = self.runtime.wait_ready()
        world_size = 1 + int(health["world_size"])
        served = getattr(torch, str(health.get("dtype", "")).removeprefix("torch."), None)
        self._runtime_dtype = served if isinstance(served, torch.dtype) else None
        device = torch.device("cuda", torch.cuda.current_device())
        # The workers block inside init_weight_sync until rank 0 joins the
        # rendezvous, so the request runs on a thread while we join it.
        with ThreadPoolExecutor(max_workers=1) as exe:
            future = exe.submit(self.runtime.init_weight_sync, cfg.sync_host, cfg.sync_port, world_size)
            pg = StatelessProcessGroup.create(
                host=cfg.sync_host, port=cfg.sync_port, rank=0, world_size=world_size
            )
            link = PyNcclCommunicator(pg, device=device)
            future.result()
        self._sync_stream = torch.cuda.Stream(device)
        return link

    def close(self) -> None:
        """Release the batch source and the runtime link."""
        self.wait_for_push()
        close = getattr(self.source, "close", None)
        if close is not None:
            close()
        self._runtime_link = None

    # ---- checkpointing --------------------------------------------------

    def save(self, path: Optional[str] = None) -> None:
        """Checkpoint everything a bit-exact resume needs. Every rank must call it."""
        path = path or os.path.join(self.cfg.ckpt_dir or "ckpts", f"step_{self.step:08d}")
        model_state, optim_state = dist.full_state(self.model, self.optimizer)
        checkpoint.save(
            path,
            model_state=model_state,
            optim_state=optim_state,
            trainer_state={
                "step": self.step,
                "tokens": self.tokens,
                "sequences": self.sequences,
                "algorithm": self.algorithm.name,
                "config": asdict(self.cfg),
                "topology": {
                    "world_size": dist.world_size(),
                    "strategy": self.cfg.strategy,
                    "mixed_precision": self.cfg.mixed_precision,
                    "cpu_offload": self.cfg.cpu_offload,
                },
                "torch": torch.__version__,
            },
            rank_state={"rng": checkpoint.rng_state(), "source": self.source.state_dict()},
            keep_last=self.cfg.keep_last,
        )

    def load(self, path: str, *, strict: bool = True) -> None:
        """Resume from ``path``: one checkpoint, or a ckpt_dir whose ``latest`` picks one."""
        ck = checkpoint.load(path, strict=strict)
        saved = ck.trainer
        if saved["algorithm"] != self.algorithm.name:
            raise ValueError(
                f"checkpoint trained {saved['algorithm']!r}, this trainer runs "
                f"{self.algorithm.name!r}; optimizer state would be meaningless"
            )
        changed = {k: (v, asdict(self.cfg).get(k)) for k, v in saved["config"].items()
                   if asdict(self.cfg).get(k) != v}
        if changed and dist.is_main():
            warnings.warn(f"config differs from the checkpoint's: {changed}", stacklevel=2)
        dist.load_state(self.model, self.optimizer, ck.model, ck.optimizer)
        self.step, self.tokens, self.sequences = saved["step"], saved["tokens"], saved["sequences"]
        if "rng" in ck.rank:
            checkpoint.set_rng_state(ck.rank["rng"])
        if "source" in ck.rank:
            self.source.load_state_dict(ck.rank["source"])
        # The runtime still holds the base weights; serve the resumed policy.
        if self.runtime is not None:
            self.push_weights_to_runtime()
            self.policy_update()
