"""Phase timers add up per step and per run; the Trainer reports them as ``perf/*``."""
import threading
import time
from types import SimpleNamespace

import torch
from torch import nn

from minrl import profiling
from minrl.profiling import Timer
from minrl.training.algorithms import sft
from minrl.training.config import TrainerConfig
from minrl.training.sources import DatasetSource
from minrl.training.trainer import Trainer


def test_timer_sums_per_step_and_per_run():
    t = Timer()
    with t("a"):
        time.sleep(0.01)
    with t("a"):
        time.sleep(0.01)
    step = t.pop_step()
    assert step["a"] >= 0.02 and t.pop_step() == {}
    with t("b"):
        pass
    assert set(t.totals()) == {"a", "b"} and t.totals()["a"] == step["a"]


def test_timer_counts_a_phase_that_raises():
    t = Timer()
    try:
        with t("boom"):
            raise ValueError
    except ValueError:
        pass
    assert "boom" in t.pop_step()


def test_timer_is_thread_safe():
    t = Timer()
    threads = [threading.Thread(target=lambda: [t.add("x", 1.0) for _ in range(1000)]) for _ in range(8)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    assert t.totals()["x"] == 8000.0


def test_summary_puts_the_rest_under_other():
    t = Timer()
    t.add("wait", 30.0)
    t.add("train", 60.0)
    table = t.summary(100.0, ("wait", "train"))
    assert "30.0%" in table and "60.0%" in table
    assert [line.split()[0] for line in table.splitlines()[1:]] == ["wait", "train", "other", "wall"]


class TinyLM(nn.Module):
    def __init__(self, vocab=11, dim=8):
        super().__init__()
        self.emb, self.out = nn.Embedding(vocab, dim), nn.Linear(dim, vocab)

    def forward(self, input_ids, attention_mask=None):
        return SimpleNamespace(logits=self.out(self.emb(input_ids)))


def _trainer(tmp_path, **cfg):
    examples = [{"token_ids": [1, 2, 3, 4], "action_mask": [0, 0, 1, 1]}] * 4
    return Trainer(
        TinyLM(), algorithm=sft(), source=DatasetSource(examples, batch_size=2),
        config=TrainerConfig(ckpt_every=0, strategy="none", mixed_precision="fp32",
                             ckpt_dir=str(tmp_path), **cfg),
    )


def test_trainer_reports_time_by_phase(tmp_path, capsys):
    stats = list(_trainer(tmp_path).train(num_steps=3))
    for s in stats:
        assert {"perf/wait_time", "perf/train_time", "perf/step_time", "perf/tok_per_s"} <= set(s)
        assert s["perf/wait_time"] + s["perf/train_time"] <= s["perf/step_time"] + 1e-6
        assert 0.0 <= s["perf/wait_time_ratio"] <= 1.0
    out = capsys.readouterr().out
    assert "time by phase" in out and "train" in out and "other" in out


def test_debug_prints_one_line_per_step(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(profiling, "DEBUG", 1)
    list(_trainer(tmp_path).train(num_steps=2))
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("*** step")]
    assert len(lines) == 2 and "TFLOPS" in lines[0]


def test_profile_writes_a_perfetto_timeline(tmp_path, monkeypatch):
    import json
    monkeypatch.setattr(profiling, "PROFILE", 1)
    monkeypatch.setattr(profiling, "_events", [])
    list(_trainer(tmp_path).train(num_steps=2))
    with profiling.span("generate", "vllm") as args:
        args["tokens"] = 7
    path = tmp_path / "profile.json"
    profiling.write_profile(str(path))
    events = json.loads(path.read_text())["traceEvents"]
    begins = [e for e in events if e["ph"] == "b"]
    assert {e["name"] for e in begins} >= {"wait", "train", "generate"}
    assert len(begins) == sum(e["ph"] == "e" for e in events)
    assert {e["args"]["name"] for e in events if e["ph"] == "M"} == set(profiling.LANES)


def test_rollout_busy_time_is_the_union_of_overlapping_groups():
    from minrl.rollout_engine import RolloutStats
    s = RolloutStats()
    s.started()
    time.sleep(0.02)
    s.started()  # a second group overlaps the first
    time.sleep(0.02)
    s.finished([], 0.02)
    s.finished([], 0.04)
    step = s.pop_step()
    assert 0.04 <= step["busy_s"] < 0.06  # not 0.06, the sum of latencies
    assert step["groups"] == 2 and step["latency_max"] == 0.04
    assert s.pop_step()["busy_s"] == 0.0


def test_rollout_source_reports_generation_time():
    import asyncio
    import random
    from minrl.agents.agent import BaseAgent
    from minrl.envs.env import env
    from minrl.training.sources import RolloutSource
    from minrl.types import StepOutPut

    class SlowAgent(BaseAgent):
        last_action_mask = [0, 1, 1]  # two sampled tokens per act

        async def act(self, obs):
            await asyncio.sleep(0.01)
            return random.randint(0, 1)

    class OneShot(env):
        async def env_reset(self, seed):
            return "q", {}

        async def env_step(self, action):
            return StepOutPut(obs="", reward=float(action), terminated=True, truncated=False, info={})

        def get_obs(self):
            return ""

        def sys_prompt(self):
            return ""

    with RolloutSource(lambda: (SlowAgent(), OneShot()), batch_size=4, group_size=2,
                       max_steps=1, concurrency=2) as src:
        metas = [src.next_batch().meta for _ in range(3)]
        text, summary = src.rollout_report()
    assert all(m["perf/rollout_time"] > 0 and m["perf/rollout_tokens"] > 0 for m in metas)
    assert "generating" in text and summary["perf/total_rollout_time"] > 0
