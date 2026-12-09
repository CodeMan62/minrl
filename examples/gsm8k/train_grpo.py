"""
Start the server on GPU 0 first::

    CUDA_VISIBLE_DEVICES=0 vllm_server Qwen/Qwen2.5-0.5B-Instruct \\
        --gpu-memory-utilization 0.7
Use --data-parallel-size=n for n number of gpus(n>2)

Then train on GPU 1::

    CUDA_VISIBLE_DEVICES=1 python examples/gsm8k/train_grpo.py

or on GPUs 1-3 with FSDP2 (one rank per GPU, each collecting its own group)::

    CUDA_VISIBLE_DEVICES=1,2,3 torchrun --nproc_per_node=3 examples/gsm8k/train_grpo.py

After every optimizer step the trainer broadcasts its weights to vLLM, so the
next group is sampled from the updated policy.

To use fully async, swap the rollout source and do this
    CUDA_VISIBLE_DEVICES=1 python examples/gsm8k/train_grpo.py \\
        --rollout-source-path minrl.training.fully_async.FullyAsyncRolloutSource
"""

import argparse
import json
import os
import random
import sys
import time

# Rollout lengths vary every step, which fragments the CUDA cache; must be set before torch.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer

from minrl.agents.llm_agent import LLMAgent
from minrl.eval import Eval, EvalConfig
from minrl.inference.chat_template import HFChatTemplate
from minrl.inference.parser import TextParser
from minrl.inference.vllm_client import VLLMClient
from minrl.loggers import make_logger
from minrl.training import dist
from minrl.training.algorithms import grpo
from minrl.training.config import TrainerConfig
from minrl.training.process_source import ProcessSource
from minrl.training.trainer import Trainer
from minrl.utils.profiling import timer
from minrl.utils.utils import load_path

# ``enviornments`` lives at the repo root and is not an installed package.
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from enviornments.gsm8k import GSM8K, GSM8K_SYSTEM_PROMPT, load_pairs  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    p.add_argument("--vllm-url", default="http://127.0.0.1:8000",
                   help="vLLM server URL without /v1")
    p.add_argument("--weight-transfer-host", default="127.0.0.1")
    p.add_argument("--weight-transfer-port", type=int, default=29501)
    p.add_argument("--iterations", type=int, default=100)
    p.add_argument("--group-size", type=int, default=8)
    p.add_argument("--groups-per-step", type=int, default=8,
                   help="questions per optimizer step; one group of --group-size answers each")
    p.add_argument("--keep-uniform", dest="drop_uniform", action="store_false",
                   help="keep groups whose answers all scored the same (zero advantage)")
    p.add_argument("--lr", type=float, default=3e-6)
    p.add_argument("--adam-eps", type=float, default=1e-8)
    p.add_argument("--max-new-tokens", type=int, default=1024)
    p.add_argument("--micro-batch-size", type=int, default=8,
                   help="memory knob only; the step's gradient is the same at any size")
    p.add_argument("--micro-batch-tokens", type=int, default=0,
                   help="also cap padded tokens per micro-batch (0 = count only)")
    p.add_argument("--no-fused-head", dest="fused_head", action="store_false",
                   help="materialize full [B, T, V] logits instead of the chunked fused LM head")
    p.add_argument("--activation-checkpointing", action="store_true",
                   help="trade compute for memory on small training GPUs")
    p.add_argument("--max-grad-norm", type=float, default=1.0)
    p.add_argument("--clip-eps", type=float, default=0.2)
    p.add_argument("--concurrency", type=int, default=16,
                   help="groups generating at once while the trainer steps")
    p.add_argument("--rollout-source-path", default="minrl.training.sources.RolloutSource",
                   help="dotted path to the BatchSource class that feeds the trainer; "
                        "minrl.training.fully_async.FullyAsyncRolloutSource goes fully async")
    p.add_argument("--max-staleness", type=int, default=None,
                   help="fully-async only: policy versions a group may lag the trainer "
                        "by when it is trained on (the source's default if unset)")
    p.add_argument("--eval-every", type=int, default=20)
    p.add_argument("--eval-samples", type=int, default=None,
                   help="test questions per eval; default is all 1319 (fewer is noisy: "
                        "200 has a ~3.5-point standard error)")
    p.add_argument("--eval-concurrency", type=int, default=64)
    p.add_argument("--eval-dump", default=None, help="dir for per-rollout jsonl dumps")
    p.add_argument("--train-limit", type=int, default=None)
    p.add_argument("--train-split", default="train", choices=["train", "test"])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--ckpt-dir", default="ckpts/gsm8k")
    p.add_argument("--ckpt-every", type=int, default=0, help="0 = only at the end")
    p.add_argument("--resume", default=None, help="checkpoint dir to continue from")
    p.add_argument("--metrics-jsonl", default=None,
                   help="append one JSON line per training step (benchmarking)")
    p.add_argument("--summary-json", default=None,
                   help="write eval accuracy and train wall time as JSON at the end (benchmarking)")
    p.add_argument("--wandb", dest="no_wandb", action="store_false")
    p.add_argument("--no-wandb", dest="no_wandb", action="store_true")
    p.add_argument("--wandb-project", default="minrl-gsm8k")
    p.add_argument("--wandb-run-name", default=None)
    p.add_argument("--rollout-thread", action="store_true",
                   help="run rollouts in a thread of the trainer process instead of their own process")
    p.set_defaults(no_wandb=True)
    return p.parse_args()


def make_actor(args, client, template, temperature: float, make_env):
    """Factory of fresh (agent, env) pairs: both are stateful, and a group's rollouts run concurrently."""
    def make():
        agent = LLMAgent(
            client, template, TextParser(), system_prompt=GSM8K_SYSTEM_PROMPT,
            max_tokens=args.max_new_tokens, temperature=temperature,
        )
        return agent, make_env()
    return make


def build_train_source(args, rank: int):
    """This rank's rollout source; module-level so a child process can build it too."""
    client = VLLMClient(args.vllm_url, args.model)
    template = HFChatTemplate(AutoTokenizer.from_pretrained(args.model))
    # Shuffled per rank; reset(seed) serves question seed % len, so one group answers one question.
    # T=1.0 so behaviour logprobs match the raw policy.
    make_train = make_actor(args, client, template, 1.0, lambda: GSM8K(
        split=args.train_split, limit=args.train_limit, shuffle=True, seed=args.seed + rank,
    ))
    # group_size answers per question; groups that all scored the same are swapped for fresh ones.
    source_kwargs = dict(
        batch_size=args.groups_per_step * args.group_size, max_steps=1,
        group_size=args.group_size, concurrency=args.concurrency,
        drop_uniform=args.drop_uniform,
    )
    if args.max_staleness is not None:
        source_kwargs["max_staleness"] = args.max_staleness
    return load_path(args.rollout_source_path)(make_train, **source_kwargs)


def main() -> None:
    args = parse_args()
    device = dist.setup()
    if device.type != "cuda":
        raise SystemExit("This example needs a CUDA training GPU.")
    rank, main = dist.rank(), dist.is_main()
    # Per-rank seed: each GPU walks the questions in its own order, so ranks
    # train on different prompts instead of the same one in lockstep.
    torch.manual_seed(args.seed + rank)
    random.seed(args.seed + rank)

    if main:
        print(f"loading {args.model} on {dist.world_size()} GPU(s) (float32 weights, fp16 compute) ...")
    # Master weights and AdamW state must be float32: in fp16 Adam's second
    # moment underflows and the update stops being Adam. fp16 is only the
    # compute dtype, applied by the trainer (autocast or FSDP).
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32)
    model.to(device)
    model.config.use_cache = False
    tokenizer = AutoTokenizer.from_pretrained(args.model)

    client = VLLMClient(args.vllm_url, args.model)
    template = HFChatTemplate(tokenizer)

    # Load both splits now, so the first rollout does not wait on a download.
    load_pairs(args.train_split, args.train_limit)
    load_pairs("test")

    # Eval decodes greedily (T=0) on the test split.
    make_eval = make_actor(args, client, template, 0.0, lambda: GSM8K(split="test"))

    # Evaluate the model vLLM serves *before* any rollout engine exists, so the
    # baseline is not perturbed by concurrent generation (and a fresh run must
    # have restarted the server on the base weights; see the initial push below).
    logger = make_logger(args) if main else None
    evaluator = Eval(
        EvalConfig(model=args.model, num_episodes=args.eval_samples or len(load_pairs("test")),
                   max_steps=1,
                   concurrency=args.eval_concurrency, dump_dir=args.eval_dump),
        make_eval, logger=logger,
    ) if main else None
    evals = [evaluator.evaluate_sync(step=0)] if main else []

    # By default rollouts run in their own process, so they never slow the trainer down.
    source = (build_train_source(args, rank) if args.rollout_thread
              else ProcessSource(build_train_source, args, rank))

    trainer = Trainer(
        model,
        algorithm=grpo(clip_eps=args.clip_eps, group_size=args.group_size,
                       fused_head=args.fused_head),
        source=source,
        config=TrainerConfig(
            lr=args.lr,
            eps=args.adam_eps,
            micro_batch_size=args.micro_batch_size,
            micro_batch_tokens=args.micro_batch_tokens,
            activation_checkpointing=args.activation_checkpointing,
            max_grad_norm=args.max_grad_norm,
            mixed_precision="fp16",
            ckpt_dir=args.ckpt_dir,
            ckpt_every=args.ckpt_every,
            sync_host=args.weight_transfer_host,
            sync_port=args.weight_transfer_port,
        ),
        logger=logger,
        runtime=client,  # after every step the new weights are pushed into vLLM
    )

    if args.resume:
        trainer.load(args.resume)
    else:
        # The server may still serve an older run's weights: push this process's
        # freshly loaded policy before step 1, so the first batch is on-policy.
        trainer.push_weights_to_runtime()

    # Eval is rank 0's job: it talks to vLLM, which already holds the synced
    # policy, and the other ranks just wait at their next collective.

    # Train success rate over the last 20 steps, counting dropped groups too:
    # a far steadier learning signal than one step or a small eval.
    recent = []
    warmup = getattr(source, "prefetch", None)
    if warmup is not None:
        t0 = time.perf_counter()
        warmup()
        if main:
            print(f"rollout warmup: {time.perf_counter() - t0:.1f}s", flush=True)
    train_start = time.perf_counter()
    for metrics in trainer.train(num_steps=args.iterations):
        step = int(metrics["step"])
        if not main:
            continue
        if args.metrics_jsonl:
            with open(args.metrics_jsonl, "a") as f:
                f.write(json.dumps({"step": step, "t_wall": time.time(),
                                    **{k: float(v) for k, v in metrics.items()
                                       if isinstance(v, (int, float))}}) + "\n")
        recent = (recent + [metrics.get("sampled_return", metrics.get("mean_return", 0.0))])[-20:]
        print(
            f"[iter {step:>4}/{args.iterations}] "
            f"return={metrics.get('mean_return', float('nan')):+.2f} "
            f"solved@20={sum(recent) / len(recent):.1%} "
            f"loss={metrics.get('loss', float('nan')):+.4f} "
            f"grad={metrics.get('grad_norm', 0):.3f} "
            f"dropped={metrics.get('dropped_groups', 0):.0f} "
            f"tokens={metrics.get('n_tokens', 0):.0f} "
            f"time={metrics['perf/step_time']:.1f}s (waiting {metrics['perf/wait_time_ratio']:.0%}) "
            f"train={metrics.get('perf/train_time', 0):.2f}s "
            f"peak_mem={metrics.get('perf/peak_mem_gb', 0):.2f}GB"
        )
        if step % args.eval_every == 0 and step < args.iterations:
            with timer("eval"):
                evals.append(evaluator.evaluate_sync(step=step))

    train_wall = time.perf_counter() - train_start
    trainer.save(os.path.join(args.ckpt_dir, "final"))
    trainer.close()  # stops the rollout engine and drops the NCCL link to vLLM
    if main:
        evals.append(evaluator.evaluate_sync(step=trainer.step))
        baseline, final = evals[0], evals[-1]
        print("\n==== GSM8K accuracy on test split ====")
        for e in evals:
            print(f"  step {e.step:>4}: {e.success:.1%} (truncated {e.truncated:.0%})")
        delta = final.success - baseline.success
        print(f"accuracy change: {baseline.success:.1%} -> {final.success:.1%} ({delta:+.1%})")
        if args.summary_json:
            with open(args.summary_json, "w") as f:
                json.dump({
                    "steps": trainer.step, "train_wall_s": train_wall,
                    "accuracy_before": baseline.success, "accuracy_after": final.success,
                    "accuracy_delta": delta,
                    "evals": [{"step": e.step, "success": e.success} for e in evals],
                    "config": {"model": args.model, "group_size": args.group_size,
                               "groups_per_step": args.groups_per_step, "lr": args.lr,
                               "max_new_tokens": args.max_new_tokens,
                               "micro_batch_size": args.micro_batch_size,
                               "micro_batch_tokens": args.micro_batch_tokens,
                               "concurrency": args.concurrency,
                               "rollout_source_path": args.rollout_source_path,
                               "max_staleness": args.max_staleness,
                               "seed": args.seed, "eval_samples": args.eval_samples},
                }, f, indent=2)

    if logger:
        logger.log_summary({
            "accuracy_before": baseline.success,
            "accuracy_after": final.success,
            "accuracy_delta": delta,
        })
        url = logger.url
        logger.finish()
        print(f"W&B logs: {url}")
    dist.teardown()


if __name__ == "__main__":
    main()
