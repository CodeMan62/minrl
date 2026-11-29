"""Losses: ``loss(model, items, *, n_seqs, n_tokens, ref_model) -> (loss, aux)``, normalized by step-wide counts."""
from __future__ import annotations

import torch
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence as Seq, Tuple
import torch.nn.functional as F
from minrl.training.estim import Sequence

Aux = Dict[str, float]
#: action-token rows per entropy chunk
ENTROPY_CHUNK = 256

@dataclass
class Packed:
    """A micro-batch as padded tensors; ``[B, T-1]`` fields describe token ``t+1``."""

    ids: torch.Tensor       # [B, T]    token ids
    attn: torch.Tensor      # [B, T]    1 on real tokens
    targets: torch.Tensor   # [B, T-1]  ids shifted left
    mask: torch.Tensor      # [B, T-1]  1.0 on generated tokens
    old_logp: torch.Tensor  # [B, T-1]  behaviour-policy logprobs
    adv: torch.Tensor       # [B, T-1]  weight of each target token

def pack(seqs: Seq[Sequence], device: torch.device) -> Packed:
    """Turn a list of sequences into :class:`Packed` tensors on ``device``."""
    max_len = max(len(s.token_ids) for s in seqs)
    ids = _pad([s.token_ids for s in seqs], max_len, 0, torch.long, device)
    mask = _pad([s.action_mask for s in seqs], max_len, 0, torch.float32, device)
    # ``logprobs=None`` (offline data) pads up from empty; those positions are masked.
    old = _pad([s.logprobs or [] for s in seqs], max_len, 0.0, torch.float32, device)
    attn = _pad([[1] * len(s.token_ids) for s in seqs], max_len, 0, torch.long, device)
    # A scalar advantage broadcasts over the sequence; a list is one per token.
    adv = _pad(
        [s.advantages if isinstance(s.advantages, list) else [s.advantages] * len(s.token_ids)
         for s in seqs],
        max_len, 0.0, torch.float32, device,
    )
    return Packed(ids=ids, attn=attn, targets=ids[:, 1:], mask=mask[:, 1:],
                  old_logp=old[:, 1:], adv=adv[:, 1:])

def forward(model, p: Packed) -> Tuple[torch.Tensor, torch.Tensor]:
    """Run the model -> ``(logits [B, T-1, V], logprob of each target [B, T-1])``."""
    logits = model(input_ids=p.ids, attention_mask=p.attn).logits[:, :-1]
    # -cross_entropy is the realized token's logprob, without a [B, T, V] log_softmax.
    return logits, -F.cross_entropy(logits.float().transpose(1, 2), p.targets, reduction="none")

def entropy(logits: torch.Tensor) -> torch.Tensor:
    """Per-row entropy in nats."""
    logits = logits.float()
    return logits.logsumexp(-1) - (logits.softmax(-1) * logits).sum(-1)

def reduce(
    per_token: torch.Tensor, mask: torch.Tensor, *, agg: str,
    n_seqs: float, n_tokens: float, max_tokens: Optional[int] = None,
) -> torch.Tensor:
    """Masked per-token values -> this micro-batch's share of the step loss (seq-mean | token-mean | seq-sum | budget)."""
    x = per_token * mask
    if agg == "seq-mean":
        return x.sum(dim=1).div(mask.sum(dim=1).clamp(min=1.0)).sum() / n_seqs
    if agg == "token-mean":
        return x.sum() / n_tokens
    if agg == "seq-sum":
        return x.sum() / n_seqs
    if agg == "budget":
        if not max_tokens:
            raise ValueError('agg="budget" needs max_tokens')
        return x.sum() / (n_seqs * max_tokens)
    raise ValueError(f"unknown aggregation {agg!r}")

# --------------------------------------------------------------------------
# policy gradient
# --------------------------------------------------------------------------
class PolicyLoss:
    """Policy-gradient loss ``-reduce(w * objective - kl_coef * KL + ent_coef * H)``; subclasses write :meth:`objective`."""

    agg: str = "token-mean"

    def __init__(
        self, *, agg: Optional[str] = None, max_tokens: Optional[int] = None,
        tis: bool = False, icepop: bool = False, kl_coef: float = 0.0, ent_coef: float = 0.0,
        tis_cap: float = 2.0, icepop_low: float = 0.5, icepop_high: float = 5.0,
    ):
        if agg is not None:
            self.agg = agg
        if self.agg == "budget" and not max_tokens:
            raise ValueError('agg="budget" needs max_tokens')
        self.max_tokens = max_tokens
        self.tis, self.icepop = tis, icepop
        self.kl_coef, self.ent_coef = kl_coef, ent_coef
        self.tis_cap, self.icepop_low, self.icepop_high = tis_cap, icepop_low, icepop_high

    def objective(
        self, logp: torch.Tensor, ratio: torch.Tensor, p: Packed, n_tokens: float, aux: Aux,
    ) -> torch.Tensor:
        """Per-token term to maximize, ``[B, T-1]``."""
        raise NotImplementedError

    def __call__(
        self, model, seqs: Seq[Sequence], *, n_seqs: float, n_tokens: float, ref_model=None, **_,
    ) -> Tuple[torch.Tensor, Aux]:
        p = pack(seqs, next(model.parameters()).device)
        logits, logp = forward(model, p)
        corrected = self.tis or self.icepop
        ratio = torch.exp(logp - (logp.detach() if corrected else p.old_logp))
        aux: Aux = {}
        surrogate = self.objective(logp, ratio, p, n_tokens, aux)

        # tis / icepop: detached weight pi_old / pi_rollout for the trainer/sampler mismatch
        if corrected:
            iw = torch.exp(logp - p.old_logp).detach()
            if self.tis:
                surrogate = surrogate * iw.clamp(max=self.tis_cap)
                aux["tis"] = _masked_mean(iw, p.mask, n_tokens)
                aux["tis_frac"] = _masked_mean((iw > self.tis_cap).float(), p.mask, n_tokens)
                aux["tis_mean"] = _masked_mean((iw - 1).abs(), p.mask, n_tokens)
            if self.icepop:
                keep = (iw >= self.icepop_low) & (iw <= self.icepop_high)
                surrogate = surrogate * torch.where(keep, iw, 0.0)
                aux["icepop"] = _masked_mean(iw, p.mask, n_tokens)
                aux["icepop_frac"] = _masked_mean((~keep).float(), p.mask, n_tokens)
                aux["icepop_mean"] = _masked_mean((iw - 1).abs(), p.mask, n_tokens)

        # entropy: a metric always, a bonus with ent_coef; only action tokens are scored
        sel = p.mask.bool()
        ent = torch.zeros_like(p.mask)
        if self.ent_coef:
            ent[sel] = entropy(logits[sel])
            surrogate = surrogate + self.ent_coef * ent
        else:
            with torch.no_grad():
                ent[sel] = torch.cat([entropy(c) for c in logits[sel].split(ENTROPY_CHUNK)])
        aux["entropy"] = _masked_mean(ent, p.mask, n_tokens)

        if self.kl_coef:
            if ref_model is None:
                raise ValueError("kl_coef > 0 needs ref_model=<frozen policy>")
            with torch.no_grad():
                ref_logp = forward(ref_model, p)[1]
            # Schulman's k3: unbiased and non-negative per sample, unlike the naive -d.
            d = ref_logp - logp
            kl = torch.exp(d) - d - 1.0
            surrogate = surrogate - self.kl_coef * kl
            aux["kl"] = _masked_mean(kl, p.mask, n_tokens)

        loss = -reduce(surrogate, p.mask, agg=self.agg, n_seqs=n_seqs, n_tokens=n_tokens,
                       max_tokens=self.max_tokens)
        return loss, aux

class PPOClip(PolicyLoss):
    """PPO clip ``min(rho * A, clip(rho, 1-eps, 1+eps) * A)``, for GRPO and Dr. GRPO."""

    agg = "seq-mean"

    def __init__(self, *, clip_eps: float = 0.2, **kwargs):
        super().__init__(**kwargs)
        self.clip_eps = clip_eps

    def objective(self, logp, ratio, p, n_tokens, aux):
        a, eps = p.adv, self.clip_eps
        aux["clip_frac"] = _clip_frac(ratio, p.mask, n_tokens, eps, eps)
        return torch.minimum(ratio * a, ratio.clamp(1 - eps, 1 + eps) * a)

class CISPO(PolicyLoss):
    """CISPO ``sg(clip(rho, 1-eps_low, 1+eps_high)) * A * log pi``: clips the weight, keeps every gradient."""

    agg = "token-mean"

    def __init__(self, *, eps_low: float = 0.2, eps_high: float = 4.0, **kwargs):
        super().__init__(**kwargs)
        self.eps_low, self.eps_high = eps_low, eps_high

    def objective(self, logp, ratio, p, n_tokens, aux):
        aux["clip_frac"] = _clip_frac(ratio, p.mask, n_tokens, self.eps_low, self.eps_high)
        return ratio.clamp(1 - self.eps_low, 1 + self.eps_high).detach() * p.adv * logp

class ScoreFunction(PolicyLoss):
    """REINFORCE ``A * log pi``."""
    agg = "seq-sum"
    def objective(self, logp, ratio, p, n_tokens, aux):
        return p.adv * logp

# --------------------------------------------------------------------------
# offline
# --------------------------------------------------------------------------
class CrossEntropy:
    """SFT: maximize ``log pi`` of the demonstration tokens."""

    def __init__(self, *, agg: str = "token-mean"):
        self.agg = agg

    def __call__(self, model, seqs, *, n_seqs: float, n_tokens: float, **_) -> Tuple[torch.Tensor, Aux]:
        p = pack(seqs, next(model.parameters()).device)
        logits, logp = forward(model, p)
        with torch.no_grad():
            hits = (logits.argmax(dim=-1) == p.targets).float()
            aux = {"token_acc": _masked_mean(hits, p.mask, n_tokens),
                   "entropy": _masked_mean(entropy(logits), p.mask, n_tokens)}
        return -reduce(logp, p.mask, agg=self.agg, n_seqs=n_seqs, n_tokens=n_tokens), aux


class DPO:
    """DPO ``-log sigmoid(beta * (margin(chosen) - margin(rejected)))``, margin = policy - ref logp."""

    def __init__(self, *, beta: float = 0.1):
        self.beta = beta

    def __call__(
        self, model, pairs: List[Tuple[Sequence, Sequence]], *, n_seqs: float, ref_model=None, **_,
    ) -> Tuple[torch.Tensor, Aux]:
        if ref_model is None:
            raise ValueError("dpo needs ref_model=<the checkpoint the policy started from>")
        device = next(model.parameters()).device
        chosen = pack([c for c, _ in pairs], device)
        rejected = pack([r for _, r in pairs], device)

        def margin(m) -> torch.Tensor:
            return _seq_logp(m, chosen) - _seq_logp(m, rejected)

        policy = margin(model)
        with torch.no_grad():
            reference = margin(ref_model)
        logits = self.beta * (policy - reference)
        # Sum over the step-wide pair count, not mean, so micro-batching stays exact.
        loss = -F.logsigmoid(logits).sum() / n_seqs
        with torch.no_grad():
            aux = {"accuracy": (logits > 0).float().sum().item() / n_seqs,
                   "margin": logits.sum().item() / n_seqs}
        return loss, aux


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def _seq_logp(model, p: Packed) -> torch.Tensor:
    return (forward(model, p)[1] * p.mask).sum(dim=1)

def _clip_frac(ratio: torch.Tensor, mask: torch.Tensor, n_tokens: float, low: float, high: float) -> float:
    """Fraction of action tokens with ratio outside ``[1-low, 1+high]``."""
    with torch.no_grad():
        strayed = ((ratio < 1 - low) | (ratio > 1 + high)).float()
    return _masked_mean(strayed, mask, n_tokens)

def _masked_mean(x: torch.Tensor, mask: torch.Tensor, n_tokens: float) -> float:
    """Mean over the step's action tokens."""
    return (x * mask).sum().item() / max(n_tokens, 1)

def _pad(rows, max_len: int, value, dtype, device) -> torch.Tensor:
    """Right-pad ``rows`` to ``max_len`` as one tensor."""
    return torch.tensor(
        [list(row) + [value] * (max_len - len(row)) for row in rows], dtype=dtype, device=device,
    )

