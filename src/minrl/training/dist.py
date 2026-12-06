"""for distributed training"""
from __future__ import annotations

import math
import os
from typing import Dict, Optional

import torch
import torch.distributed as dist
from torch import nn
from torch.distributed.checkpoint.state_dict import (
    StateDictOptions,
    get_model_state_dict,
    get_optimizer_state_dict,
    set_model_state_dict,
    set_optimizer_state_dict,
)
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import DTensor
from torch.distributed.fsdp import CPUOffloadPolicy, MixedPrecisionPolicy, fully_shard, FSDPModule

DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}


def setup(backend: Optional[str] = None) -> torch.device:
    if int(os.environ.get("WORLD_SIZE", "1")) > 1 and not dist.is_initialized():
        dist.init_process_group(backend or ("nccl" if torch.cuda.is_available() else "gloo"))
    if not torch.cuda.is_available():
        return torch.device("cpu")
    device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", "0")))
    torch.cuda.set_device(device)
    return device

def teardown() -> None:
    if dist.is_initialized():
        dist.destroy_process_group()

def rank() -> int:
    return dist.get_rank() if dist.is_initialized() else 0

def world_size() -> int:
    return dist.get_world_size() if dist.is_initialized() else 1

def is_main() -> bool:
    return rank() == 0

# --------------------------------------------------------------------------
# sharding
# --------------------------------------------------------------------------

def will_shard(strategy: str) -> bool:
    """Whether :func:`shard` wraps the model in FSDP under ``strategy``."""
    return not (strategy == "none" or (strategy == "auto" and world_size() == 1))


def shard(
    model: nn.Module,
    *,
    strategy: str = "auto",
    mixed_precision: str = "bf16",
    cpu_offload: bool = False,
    reshard_after_forward: Optional[bool] = None,
    keep_gathered: bool = False,
) -> nn.Module:
    if not will_shard(strategy):
        return model
    if strategy not in ("auto", "fsdp"):
        raise ValueError(f"unknown strategy {strategy!r}; use auto | none | fsdp")
    if world_size() == 1:
        raise ValueError("strategy='fsdp' needs more than one rank; launch with torchrun")

    device = next(model.parameters()).device
    kwargs = dict(
        mesh=init_device_mesh(device.type, (world_size(),)),
        mp_policy=MixedPrecisionPolicy(
            param_dtype=DTYPES[mixed_precision], reduce_dtype=torch.float32
        ),
    )
    if cpu_offload:
        kwargs["offload_policy"] = CPUOffloadPolicy()
    if keep_gathered:
        kwargs["reshard_after_forward"] = False

    # Per-block sharding helps big models but adds a collective per layer; at
    # 0.5B that overhead dominates. MINRL_FSDP_FLAT shards the whole model once.
    blocks = () if os.environ.get("MINRL_FSDP_FLAT") else set(
        getattr(model, "_no_split_modules", None) or ()
    )
    for module in model.modules():
        if type(module).__name__ in blocks:
            fully_shard(module, **kwargs)
    if reshard_after_forward is not None:
        kwargs["reshard_after_forward"] = reshard_after_forward
    fully_shard(model, **kwargs)
    return model

def accumulate(model: nn.Module, last: bool) -> None:
    """Gradient accumulation under FSDP2: reduce grads and free the gathered params only after
    the step's last micro-batch, so each step gathers once and reduces once. No-op unsharded."""
    if isinstance(model, FSDPModule):
        model.set_requires_gradient_sync(last)
        model.set_reshard_after_backward(last)

# --------------------------------------------------------------------------
# collectives
# --------------------------------------------------------------------------
def _metric_device() -> torch.device:
    """Collectives under NCCL need a CUDA tensor; gloo is happy on CPU."""
    if not dist.is_initialized() or not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device("cuda", torch.cuda.current_device())


def sum_all(*values: float) -> list[float]:
    if not dist.is_initialized():
        return list(values)
    t = torch.tensor(values, dtype=torch.float32, device=_metric_device())
    dist.all_reduce(t, op=dist.ReduceOp.SUM)
    return t.tolist()

def mean_all(metrics: Dict[str, float]) -> Dict[str, float]:
    if not dist.is_initialized():
        return metrics
    keys = sorted(metrics)
    t = torch.tensor([metrics[k] for k in keys], dtype=torch.float32, device=_metric_device())
    dist.all_reduce(t, op=dist.ReduceOp.AVG)
    return dict(zip(keys, t.tolist()))

def max_all(value: float) -> float:
    """Largest ``value`` on any rank (used to agree on a micro-batch count)."""
    if not dist.is_initialized():
        return value
    t = torch.tensor([value], dtype=torch.float32, device=_metric_device())
    dist.all_reduce(t, op=dist.ReduceOp.MAX)
    return t.item()

def barrier() -> None:
    if dist.is_initialized():
        dist.barrier()

def full_tensor(p: torch.Tensor) -> torch.Tensor:
    """The whole parameter; for an FSDP shard this all-gathers, on every rank."""
    return p.full_tensor() if isinstance(p, DTensor) else p.data

def broadcast_object(obj, src: int = 0):
    """``obj`` from rank ``src`` on every rank (pickled; for small metadata)."""
    if not dist.is_initialized():
        return obj
    box = [obj]
    dist.broadcast_object_list(box, src=src)
    return box[0]

@torch.no_grad()
def gather_flat(params, dtype: torch.dtype, device: torch.device) -> Optional[torch.Tensor]:
    """Every param of ``params`` as one flat ``dtype`` tensor gathered to rank 0 (``None`` elsewhere)."""
    w, main = world_size(), is_main()
    # FSDP2 shards dim 0 like torch.chunk: ceil(rows / w) rows per rank, short or empty at the end.
    span = [math.ceil(p.shape[0] / w) * (p.numel() // p.shape[0]) if isinstance(p, DTensor) and p.numel() else 0
            for p in params]
    n = sum(span)
    out = torch.empty(sum(p.numel() for p in params), dtype=dtype, device=device) if main else None
    if n:
        send = torch.empty(n, dtype=dtype, device=device)
        for p, piece in zip(params, send.split(span)):
            if piece.numel():
                local = p.to_local().reshape(-1)
                piece[: local.numel()].copy_(local)  # casts; the tail stays padding
        recv = torch.empty(w, n, dtype=dtype, device=device) if main else None
        dist.gather(send, list(recv.unbind(0)) if main else None, dst=0)
    if not main:
        return None
    off = 0
    for p, k, dst in zip(params, span, out.split([p.numel() for p in params])):
        if k:  # rank r's rows sit at r * k in the full param, padding only after the last real row
            for r in range(w):
                m = min(k, p.numel() - r * k)
                if m > 0:
                    dst[r * k : r * k + m].copy_(recv[r, off : off + m])
            off += k
        else:
            dst.copy_(p.data.reshape(-1))
    return out

# --------------------------------------------------------------------------
# checkpoint state: full (unsharded) on rank 0, whatever the wrapping
# --------------------------------------------------------------------------
def full_state(model: nn.Module, optimizer: torch.optim.Optimizer):
    options = StateDictOptions(full_state_dict=True, cpu_offload=True)
    return (
        get_model_state_dict(model, options=options),
        get_optimizer_state_dict(model, optimizer, options=options),
    )

def load_state(model: nn.Module, optimizer: torch.optim.Optimizer, model_state, optim_state) -> None:
    options = StateDictOptions(
        full_state_dict=True, broadcast_from_rank0=dist.is_initialized()
    )
    set_model_state_dict(model, model_state, options=options)
    set_optimizer_state_dict(model, optimizer, optim_state, options=options)
