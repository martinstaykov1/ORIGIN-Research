"""P2 - persistent-agent acquisition, retention, adaptation and transfer.

One agent lives through phases on fresh world instances:
  A acquire (up to `max_acquire` episodes) -> retain A -> adapt B (new rules) ->
  transfer C (new task family).
Conditions differ only in learning controls.  See V3_PROTOCOL.md.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from .config import OriginConfig
from .evaluator import run_episode
from .language import InstructionParser
from .unified import GenericFeaturizer, UnifiedAgent
from .utils import JsonlWriter, mean, save_json
from .worlds import make_world

CONDITIONS: dict[str, set[str]] = {
    "frozen": {"online", "memory"},
    "online": set(),
    "online_no_replay": {"no_replay"},
}
PHASES = ["acquire", "retain_A", "adapt_B", "transfer_C"]


def _new_agent(cfg: OriginConfig, parser: InstructionParser | None, world, ablations: set[str]) -> UnifiedAgent:
    return UnifiedAgent(cfg, parser, GenericFeaturizer(), list(world.action_space),
                        ablations=ablations, seed=0)


def run_p2(cfg: OriginConfig, parser: InstructionParser | None, seeds: list[int],
           out_dir: str | Path = "artifacts", max_steps: int = 80,
           max_acquire: int = 3) -> dict[str, Any]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    protocol = {"experiment": "P2", "seeds": seeds, "conditions": list(CONDITIONS),
                "phases": PHASES, "max_steps": max_steps, "max_acquire": max_acquire}
    save_json(out / "p2_protocol.json", protocol)
    raw_path = out / "p2_raw.jsonl"
    if raw_path.exists():
        raw_path.unlink()
    rows: list[dict[str, Any]] = []
    with JsonlWriter(raw_path) as writer:
        for seed in seeds:
            task_seeds = {"A": seed * 100 + 0, "B": seed * 100 + 1, "C": seed * 100 + 2}
            for cond, abl in CONDITIONS.items():
                world_a = make_world("causal_v2", task_seeds["A"])
                agent = _new_agent(cfg, parser, world_a, abl)
                # acquire A (up to max_acquire attempts, stop at first success)
                acquired = False
                for attempt in range(max_acquire):
                    res = run_episode(world_a, agent, max_steps=max_steps)
                    writer.write({**res.to_dict(), "condition": cond, "seed": seed,
                                  "phase": "acquire", "attempt": attempt})
                    rows.append({"condition": cond, "seed": seed, "phase": "acquire",
                                 "success": res.success, "steps": res.steps})
                    if res.success:
                        acquired = True
                        break
                # retain A on a fresh instance with the same rules
                world_a2 = make_world("causal_v2", task_seeds["A"])
                res = run_episode(world_a2, agent, max_steps=max_steps)
                writer.write({**res.to_dict(), "condition": cond, "seed": seed, "phase": "retain_A"})
                rows.append({"condition": cond, "seed": seed, "phase": "retain_A",
                             "success": res.success, "steps": res.steps})
                # adapt to changed rules B
                world_b = make_world("causal_v2", task_seeds["B"])
                res = run_episode(world_b, agent, max_steps=max_steps)
                writer.write({**res.to_dict(), "condition": cond, "seed": seed, "phase": "adapt_B"})
                rows.append({"condition": cond, "seed": seed, "phase": "adapt_B",
                             "success": res.success, "steps": res.steps})
                # transfer to a different task family C
                world_c = make_world("gridnav_v2", task_seeds["C"])
                res = run_episode(world_c, agent, max_steps=max_steps)
                writer.write({**res.to_dict(), "condition": cond, "seed": seed, "phase": "transfer_C"})
                rows.append({"condition": cond, "seed": seed, "phase": "transfer_C",
                             "success": res.success, "steps": res.steps})
    summary: dict[str, Any] = {}
    for cond in CONDITIONS:
        entry = {}
        for phase in PHASES:
            vals = [float(r["success"]) for r in rows if r["condition"] == cond and r["phase"] == phase]
            entry[f"{phase}_success"] = mean(vals)
        summary[cond] = entry
    save_json(out / "p2_summary.json", {"protocol": protocol, "summary": summary})
    for cond, entry in summary.items():
        print(cond, {k: round(v, 2) for k, v in entry.items()})
    return summary
