"""P1 - planning vs matched baselines on the v2 task suite.

Preregistered design: PREREGISTRATION.md, experiment P1.  Conditions are mapped
onto the unified engine so that the only difference is the cognitive resource:

    random            -> RandomAgent
    reactive          -> ReactiveAgent (language keyword parse, no memory)
    memory_only       -> UnifiedAgent without the learned world model
    model_1step       -> UnifiedAgent with the model, greedy one-step action
    model_multistep   -> UnifiedAgent with bounded multi-step rollouts

Protocol amendment (documented): planning forward passes are measured and
reported rather than hard-capped at 2x the one-step condition, because the cap
would change the engine under test.  Environment steps, world-model update
cadence and seeds are matched.
"""
from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

from .config import OriginConfig
from .evaluator import build_agent, run_episode
from .language import InstructionParser
from .utils import JsonlWriter, mean, save_json, stderr
from .worlds import make_world

CONDITION_MAP = {
    "random": "random",
    "reactive": "reactive",
    "memory_only": "unified_no_world_model",
    "model_1step": "unified_no_imagination",
    "model_multistep": "unified",
}
TASKS = ["gridnav_v2", "multistep_v2", "causal_v2"]


def run_p1(cfg: OriginConfig, parser: InstructionParser | None,
           seeds: list[int], out_dir: str | Path = "artifacts",
           tasks: list[str] | None = None, max_steps: int = 80) -> dict[str, Any]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tasks = tasks or TASKS
    protocol = {
        "experiment": "P1",
        "seeds": seeds,
        "tasks": tasks,
        "conditions": list(CONDITION_MAP),
        "max_steps": max_steps,
        "amendment": "planner forward passes measured, not hard-capped at 2x; env steps, updates and seeds matched",
    }
    save_json(out / "p1_protocol.json", protocol)
    raw_path = out / "p1_raw.jsonl"
    if raw_path.exists():
        raw_path.unlink()
    rows: list[dict[str, Any]] = []
    with JsonlWriter(raw_path) as writer:
        for task in tasks:
            for seed in seeds:
                for label, engine_condition in CONDITION_MAP.items():
                    world = make_world(task, seed)
                    agent = build_agent(engine_condition, cfg, world, parser, 0)
                    res = run_episode(world, agent, max_steps=max_steps)
                    row = res.to_dict()
                    row.update({"condition": label, "task": task, "seed": seed,
                                "energy_remaining": res.energy_remaining})
                    writer.write(row)
                    rows.append(row)
    agg = _aggregate(rows, ["task", "condition"])
    save_json(out / "p1_aggregate.json", {"protocol": protocol, "aggregate": agg})
    with (out / "p1_aggregate.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(agg[0].keys()))
        w.writeheader()
        w.writerows(agg)
    _print_table(agg)
    return {"aggregate": agg, "n_episodes": len(rows)}


def _aggregate(rows: list[dict[str, Any]], keys: list[str]) -> list[dict[str, Any]]:
    groups: dict[tuple, list[dict[str, Any]]] = {}
    for r in rows:
        groups.setdefault(tuple(r[k] for k in keys), []).append(r)
    out = []
    for key, rs in sorted(groups.items()):
        entry = dict(zip(keys, key))
        for metric in ["success", "steps", "prediction_error", "wm_updates",
                       "planner_rollouts", "parse_ok", "energy_remaining", "latency_s"]:
            vals = [float(r.get(metric, 0) or 0) for r in rs]
            entry[f"{metric}_mean"] = mean(vals)
            entry[f"{metric}_se"] = stderr(vals)
        entry["n"] = len(rs)
        out.append(entry)
    return out


def _print_table(agg: list[dict[str, Any]]) -> None:
    print(f"{'task':14s} {'condition':16s} {'success':>8s} {'steps':>7s} {'energy':>7s} "
          f"{'pred_err':>9s} {'rollouts':>9s}")
    for r in agg:
        print(f"{r['task']:14s} {r['condition']:16s} {r['success_mean']:8.2f} "
              f"{r['steps_mean']:7.1f} {r['energy_remaining_mean']:7.2f} "
              f"{r['prediction_error_mean']:9.3f} {r['planner_rollouts_mean']:9.1f}")
