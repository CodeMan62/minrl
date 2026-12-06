"""Chunked LM head that never materializes [tokens, vocab] logits.

The loss is a sum of per-token terms, so each chunk's dL/dlogp is known in forward:
dh and dW are computed there and backward only scales them (no logit recompute).
"""
from __future__ import annotations

import math
from contextlib import contextmanager
from typing import Callable, Optional, Tuple

import torch
import triton
import triton.language as tl

#: hidden rows per chunk
CHUNK = 2048
VOCAB_BLOCK = 4096


@triton.jit
def stats_kernel(Z, stride_z, Y, LOGP, ENT, LSE, ARGMAX, V, BLOCK: tl.constexpr):
    """Per row: lse, logp of the target, entropy and argmax, in one online pass over V."""
    row = tl.program_id(0).to(tl.int64)
    z_row = Z + row * stride_z
    m = float("-inf")
    s = 0.0  # sum exp(z - m)
    t = 0.0  # sum exp(z - m) * z
    best = 0
    for start in range(0, V, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        ok = offs < V
        z = tl.load(z_row + offs, mask=ok, other=float("-inf")).to(tl.float32)
        bmax = tl.max(z, 0)
        barg = tl.argmax(z, 0)
        best = tl.where(bmax > m, start + barg, best)
        m_new = tl.maximum(m, bmax)
        a = tl.exp(m - m_new)
        e = tl.exp(z - m_new)
        s = s * a + tl.sum(e, 0)
        t = t * a + tl.sum(tl.where(ok, e * z, 0.0), 0)
        m = m_new
    lse = m + tl.log(s)
    zy = tl.load(z_row + tl.load(Y + row)).to(tl.float32)
    tl.store(LOGP + row, zy - lse)
    tl.store(ENT + row, lse - t / s)
    tl.store(LSE + row, lse)
    tl.store(ARGMAX + row, best)


@triton.jit
def grad_kernel(Z, stride_z, Y, LSE, ENT, GL, GE, scale, V,
                 HAS_ENT: tl.constexpr, BLOCK: tl.constexpr):
    """In place, z <- scale * dL/dz = scale * (gl * (onehot - p) - ge * p * (log p + H))."""
    row = tl.program_id(0).to(tl.int64)
    z_row = Z + row * stride_z
    lse = tl.load(LSE + row)
    gl = tl.load(GL + row) * scale
    y = tl.load(Y + row)
    if HAS_ENT:
        ge = tl.load(GE + row) * scale
        h = tl.load(ENT + row)
    for start in range(0, V, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        ok = offs < V
        logp = tl.load(z_row + offs, mask=ok, other=0.0).to(tl.float32) - lse
        p = tl.exp(logp)
        dz = tl.where(offs == y, gl, 0.0) - gl * p
        if HAS_ENT:
            dz -= ge * p * (logp + h)
        tl.store(z_row + offs, dz.to(Z.dtype.element_ty), mask=ok)


def row_stats(z: torch.Tensor, y: torch.Tensor):
    n, v = z.shape
    logp, ent, lse = (torch.empty(n, device=z.device, dtype=torch.float32) for _ in range(3))
    argmax = torch.empty(n, device=z.device, dtype=torch.int64)
    if n:
        stats_kernel[(n,)](z, z.stride(0), y, logp, ent, lse, argmax, v, BLOCK=VOCAB_BLOCK, num_warps=8)
    return logp, ent, lse, argmax


def chunk_slices(n: int, chunk: int):
    """``ceil(n / chunk)`` near-equal slices: no small tail chunk."""
    k = max(1, -(-n // chunk))
    step = -(-n // k)
    return [slice(s, min(s + step, n)) for s in range(0, n, step)]


def compute_dtype(w: torch.Tensor) -> torch.dtype:
    """Autocast dtype if enabled, else the weight's."""
    if torch.is_autocast_enabled("cuda"):
        return torch.get_autocast_dtype("cuda")
    return w.dtype


#: ``loss_fn(logp [N], ent [N]) -> scalar``, a sum of per-token terms
TokenLoss = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]


class FusedHeadLoss(torch.autograd.Function):
    @staticmethod
    def forward(ctx, h, w, y, loss_fn: TokenLoss, ent_grad: bool, chunk: int):
        dtype = compute_dtype(w)
        n, d = h.shape
        dev = h.device
        with torch.autocast("cuda", enabled=False):
            hc, wc = h.to(dtype), w.to(dtype)
            logp = torch.zeros(n, device=dev, dtype=torch.float32)
            ent = torch.zeros(n, device=dev, dtype=torch.float32)
            argmax = torch.empty(n, device=dev, dtype=torch.int64)
            dh = torch.empty(n, d, device=dev, dtype=torch.float32)
            dw = torch.zeros(w.shape, device=dev, dtype=torch.float32)
            for sl in chunk_slices(n, chunk):
                z = hc[sl] @ wc.T  # [c, V]
                lp, en, lse, am = row_stats(z, y[sl])
                logp[sl], ent[sl], argmax[sl] = lp, en, am
                # separable loss: this chunk's grads are exact though later logp are still 0
                with torch.enable_grad():
                    lp_leaf = logp.detach().requires_grad_()
                    en_leaf = ent.detach().requires_grad_(ent_grad)
                    out = loss_fn(lp_leaf, en_leaf)
                    grads = torch.autograd.grad(out, [lp_leaf, en_leaf] if ent_grad else [lp_leaf],
                                                allow_unused=True)
                gl = zero_if_none(grads[0], lp_leaf)[sl].contiguous()
                ge = zero_if_none(grads[1], en_leaf)[sl].contiguous() if ent_grad else gl
                # scale dz to ~1 so it does not underflow in fp16
                gmax = (torch.maximum(gl.abs().max(), ge.abs().max()) if ent_grad else gl.abs().max()).item()
                if not math.isfinite(gmax):
                    raise FloatingPointError(f"non-finite loss gradient {gmax}")
                if gmax == 0.0:  # e.g. a zero-advantage filler chunk
                    dh[sl] = 0
                    continue
                scale = 2.0 ** -math.ceil(math.log2(gmax))
                grad_kernel[(z.shape[0],)](z, z.stride(0), y[sl], lse, en, gl, ge, scale, z.shape[1],
                                            HAS_ENT=ent_grad, BLOCK=VOCAB_BLOCK, num_warps=8)
                torch.mm(z, wc, out_dtype=torch.float32, out=dh[sl]).mul_(1.0 / scale)
                torch.addmm(dw, z.T, hc[sl], out_dtype=torch.float32, alpha=1.0 / scale, out=dw)
                del z
            loss = loss_fn(logp, ent).detach()
            if w.dtype != torch.float32:
                # Backward returns dw in w's dtype anyway; cast now so a [V, D] fp32 buffer (~0.9 GB
                # at 150k vocab) is not held into backward. Bit-identical when the incoming grad is
                # 1 (FSDP: no loss scaling); a scaled grad would be applied after this rounding.
                dw = dw.to(w.dtype)
        ctx.save_for_backward(dh, dw)
        ctx.dtypes = (h.dtype, w.dtype)
        ctx.mark_non_differentiable(logp, ent, argmax)
        return loss, logp, ent, argmax

    @staticmethod
    def backward(ctx, g, *_):
        dh, dw = ctx.saved_tensors
        h_dtype, w_dtype = ctx.dtypes
        # In place: dw is [V, D] float32 (~0.9 GB at 150k vocab) and is not needed after this,
        # so an out-of-place `dw * g` would hold a second copy at the step's memory peak.
        return dh.mul_(g).to(h_dtype), dw.mul_(g).to(w_dtype), None, None, None, None


def zero_if_none(g: Optional[torch.Tensor], like: torch.Tensor) -> torch.Tensor:
    return torch.zeros_like(like) if g is None else g


def fused_loss(
    h: torch.Tensor, w: torch.Tensor, y: torch.Tensor, loss_fn: TokenLoss,
    *, ent_grad: bool = False, chunk: int = CHUNK,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """``(loss, logp, entropy, argmax)`` for ``h [N, D]``, ``w [V, D]``; only ``loss`` has grad."""
    return FusedHeadLoss.apply(h, w, y, loss_fn, ent_grad, chunk)


@torch.no_grad()
def logprobs(h: torch.Tensor, w: torch.Tensor, y: torch.Tensor, *, chunk: int = CHUNK):
    """``(logp, entropy, argmax)`` of hidden rows ``h [N, D]``, no gradient."""
    dtype = compute_dtype(w)
    with torch.autocast("cuda", enabled=False):
        hc, wc = h.to(dtype), w.to(dtype)
        out = [row_stats(hc[sl] @ wc.T, y[sl]) for sl in chunk_slices(h.shape[0], chunk)]
    if not out:
        z = h.new_zeros(0, dtype=torch.float32)
        return z, z, z.long()
    return tuple(torch.cat([o[i] for o in out]) for i in (0, 1, 3))


@contextmanager
def hidden_states(model):
    """Make ``model(...).logits`` the final hidden states; yields a getter for the head weight."""
    head = model.get_output_embeddings()
    head.forward = lambda x: x
    try:
        yield lambda: head.weight
    finally:
        del head.forward
