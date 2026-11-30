"""Algorithms in minrl"""
from __future__ import annotations

import torch
from dataclasses import dataclass
from functools import partial
from typing import Callable, Dict, List, Optional, Tuple
from minrl.training import estim, loss
from minrl.types import Batch

Estimator = Callable[[Batch], Tuple[List, Dict[str, float]]]
#: called as ``loss(model, items, *, n_seqs, n_tokens, ref_model)``; see :mod:`minrl.training.loss`
Loss = Callable[..., Tuple[torch.Tensor, Dict[str, float]]]

@dataclass(frozen=True)
class Algorithm:
    """A name, an estimator (batch -> training items with their advantages) and a loss."""
    name: str
    estimator: Estimator
    loss: Loss

# GRPO
def grpo(
    *,
    clip_eps: float = 0.2,
    kl_coef: float = 0.0,
    ent_coef: float = 0.0,
    group_size: Optional[int] = None,
    tis: bool = False,
    icepop: bool = False,
    fused_head: bool = True,
) -> Algorithm:
    """GRPO (arXiv:2402.03300): group-normalized advantages, PPO clip, per-sequence mean."""
    return Algorithm(
        name="grpo",
        estimator=partial(estim.group_relative, group_size=group_size),
        loss=loss.PPOClip(clip_eps=clip_eps, kl_coef=kl_coef, ent_coef=ent_coef,
                          tis=tis, icepop=icepop, fused_head=fused_head),
    )

# Dr. GRPO
def dr_grpo(
    *,
    max_tokens: int,
    clip_eps: float = 0.2,
    kl_coef: float = 0.0,
    ent_coef: float = 0.0,
    group_size: Optional[int] = None,
    tis: bool = False,
    icepop: bool = False,
    fused_head: bool = True,
) -> Algorithm:
    """Dr. GRPO (arXiv:2503.20783): no std normalization, constant ``max_tokens`` denominator."""
    return Algorithm(
        name="dr_grpo",
        estimator=partial(estim.group_relative, group_size=group_size, std=False),
        loss=loss.PPOClip(agg="budget", max_tokens=max_tokens, clip_eps=clip_eps,
                          kl_coef=kl_coef, ent_coef=ent_coef, tis=tis, icepop=icepop, fused_head=fused_head),
    )

# CISPO
def cispo(
    *,
    eps_low: float = 0.2,
    eps_high: float = 4.0,
    ent_coef: float = 0.0,
    group_size: Optional[int] = None,
    tis: bool = False,
    icepop: bool = False,
    fused_head: bool = True,
) -> Algorithm:
    """CISPO (MiniMax-M1, arXiv:2506.13585): clipped detached IS weight, token mean."""
    return Algorithm(
        name="cispo",
        estimator=partial(estim.group_relative, group_size=group_size),
        loss=loss.CISPO(eps_low=eps_low, eps_high=eps_high, ent_coef=ent_coef,
                        tis=tis, icepop=icepop, fused_head=fused_head),
    )

# Reinforce
def reinforce(
    *, gamma: float = 1.0, baseline: bool = True, ent_coef: float = 0.0,
    tis: bool = False, icepop: bool = False, fused_head: bool = True,
) -> Algorithm:
    """REINFORCE: Monte-Carlo returns minus a mean baseline, score-function loss."""
    return Algorithm(
        name="reinforce",
        estimator=partial(estim.monte_carlo, gamma=gamma, baseline=baseline),
        loss=loss.ScoreFunction(ent_coef=ent_coef, tis=tis, icepop=icepop, fused_head=fused_head),
    )

# SFT
def sft(*, fused_head: bool = True) -> Algorithm:
    """Supervised fine-tuning on demonstrations."""
    return Algorithm(
        name="sft",
        estimator=estim.demonstrations,
        loss=loss.CrossEntropy(fused_head=fused_head),
    )

# DPO
def dpo(*, beta: float = 0.1) -> Algorithm:
    """DPO (arXiv:2305.18290) on chosen/rejected pairs."""
    return Algorithm(
        name="dpo",
        estimator=estim.preferences,
        loss=loss.DPO(beta=beta),
    )

