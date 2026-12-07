"""Experiment runner: cold-start, continual learning, calibration, ablations.

Every run writes configs, seeds, raw per-episode metrics, aggregates, plots and
failure cases.  Nothing is cherry-picked: all seeds and conditions in the frozen
protocol are reported.
"""
from __future__ import annotations

import csv
import json
import math
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable

import numpy as np

from .config import OriginConfig
from .evaluator import (ABLATION_MAP, CONDITIONS, EpisodeResult, build_agent, freeze_protocol,
                        run_continual, run_episode)
from .language import InstructionParser
from .utils import JsonlWriter, expected_calibration_error, mean, save_json, stderr
from .worlds import make_world

WORLD_NAMES = ["gridnav", "relations", "causal", "multistep"]


def load_parser(cfg: OriginConfig) -> InstructionParser | None:
    path = Path(cfg.lm_checkpoint)
    if path.exists():
        return InstructionParser(path, Path(path).parent / "vocab.json", constrained=True)
    return None


def _aggregate(rows: list[dict[str, Any]], keys: list[str]) -> list[dict[str, Any]]:
    groups: dict[tuple, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        groups[tuple(r[k] for k in keys)].append(r)
    out = []
    for key, rs in sorted(groups.items()):
        entry = dict(zip(keys, key))
        for metric in ["success", "steps", "confidence", "latency_s", "prediction_error",
                       "wm_updates", "memory_items", "planner_rollouts", "lava_death", "parse_ok",
                       "energy_remaining"]:
            vals = [float(r.get(metric, 0) or 0) for r in rs]
            entry[f"{metric}_mean"] = mean(vals)
            entry[f"{metric}_se"] = stderr(vals)
        conf = [float(r["confidence"]) for r in rs]
        succ = [int(bool(r["success"])) for r in rs]
        entry["ece"] = expected_calibration_error(conf, succ)
        entry["n"] = len(rs)
        out.append(entry)
    return out


def _plot_bars(agg: list[dict[str, Any]], path: Path, metric: str = "success_mean") -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    worlds = sorted({a["world"] for a in agg})
    conds = [c for c in CONDITIONS if any(a["condition"] == c for a in agg)]
    fig, ax = plt.subplots(figsize=(10, 4.5))
    width = 0.8 / max(1, len(conds))
    for i, c in enumerate(conds):
        vals = []
        errs = []
        for w in worlds:
            row = next((a for a in agg if a["world"] == w and a["condition"] == c), None)
            vals.append(row[metric] if row else 0.0)
            errs.append(row[f"{metric.replace('_mean', '_se')}"] if row else 0.0)
        xs = np.arange(len(worlds)) + i * width
        ax.bar(xs, vals, width, yerr=errs, label=c)
    ax.set_xticks(np.arange(len(worlds)) + 0.4)
    ax.set_xticklabels(worlds)
    ax.set_ylabel(metric)
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=7, ncol=2)
    ax.set_title("ORIGIN v1 - held-out evaluation")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def _plot_continual(rows: list[dict[str, Any]], path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 4))
    for world in sorted({r["world"] for r in rows}):
        for cond in ["origin", "origin_no_memory", "origin_no_online"]:
            rs = [r for r in rows if r["world"] == world and r["condition"] == cond]
            if not rs:
                continue
            by_phase: dict[int, list[float]] = defaultdict(list)
            for r in rs:
                by_phase[r["phase"]].append(float(r["success"]))
            xs = sorted(by_phase)
            ax.plot(xs, [mean(by_phase[x]) for x in xs], marker="o",
                    label=f"{world}/{cond}")
    ax.set_xlabel("task phase (0..3, 4 = retention re-test of phase 0)")
    ax.set_ylabel("success rate")
    ax.set_ylim(-0.05, 1.05)
    ax.legend(fontsize=6, ncol=2)
    ax.set_title("Continual learning / retention")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def run_coldstart(cfg: OriginConfig, out_dir: str | Path, parser: InstructionParser | None,
                  worlds: list[str] | None = None, conditions: list[str] | None = None,
                  seeds: list[int] | None = None, max_steps: int | None = None,
                  tag: str = "coldstart", save_checkpoints: bool = True) -> dict[str, Any]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    worlds = worlds or cfg.experiment.worlds
    conditions = conditions or cfg.experiment.conditions
    seeds = seeds or cfg.experiment.seeds
    max_steps = max_steps or cfg.experiment.max_steps
    protocol = freeze_protocol(cfg, out / f"protocol_{tag}.json",
                               {"worlds": worlds, "conditions": conditions, "seeds": seeds,
                                "max_steps": max_steps})
    rows: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    t0 = time.perf_counter()
    raw_path = out / f"raw_{tag}.jsonl"
    if raw_path.exists():
        raw_path.unlink()
    with JsonlWriter(raw_path) as writer:
        for world_name in worlds:
            for seed in seeds:
                for condition in conditions:
                    world = make_world(world_name, seed)
                    agent = build_agent(condition, cfg, world, parser, seed)
                    res = run_episode(world, agent, max_steps=max_steps)
                    res.condition = condition
                    row = res.to_dict()
                    row["actions"] = row.get("actions")
                    writer.write(row)
                    rows.append(row)
                    if save_checkpoints and condition in ABLATION_MAP:
                        ckpt = out / "checkpoints" / tag / world_name / condition / str(seed)
                        agent.save(ckpt)
                    if not res.success:
                        failures.append({"world": world_name, "seed": seed, "condition": condition,
                                         "steps": res.steps,
                                         "actions": row.get("actions", "")[:2000]})
    agg = _aggregate(rows, ["world", "condition"])
    save_json(out / f"aggregate_{tag}.json", {"protocol": protocol, "aggregate": agg,
                                              "seconds": time.perf_counter() - t0})
    with (out / f"aggregate_{tag}.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(agg[0].keys()))
        writer.writeheader()
        writer.writerows(agg)
    save_json(out / f"failures_{tag}.json", failures[:200])
    _plot_bars(agg, out / f"plot_{tag}.png")
    return {"aggregate": agg, "failures": failures, "seconds": time.perf_counter() - t0}


def run_continual_experiment(cfg: OriginConfig, out_dir: str | Path, parser: InstructionParser | None,
                            worlds: list[str] | None = None,
                            conditions: list[str] | None = None,
                            seeds: list[int] | None = None, n_tasks: int = 4,
                            max_steps: int | None = None) -> dict[str, Any]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    worlds = worlds or cfg.experiment.worlds
    conditions = conditions or ["random", "language_only", "origin", "origin_no_memory",
                                 "origin_no_online", "origin_no_world_model"]
    seeds = seeds or cfg.experiment.seeds
    max_steps = max_steps or cfg.experiment.max_steps
    freeze_protocol(cfg, out / "protocol_continual.json",
                    {"worlds": worlds, "conditions": conditions, "seeds": seeds,
                     "n_tasks": n_tasks, "max_steps": max_steps})
    rows: list[dict[str, Any]] = []
    raw_path = out / "raw_continual.jsonl"
    if raw_path.exists():
        raw_path.unlink()
    with JsonlWriter(raw_path) as writer:
        for world_name in worlds:
            for seed in seeds:
                for condition in conditions:
                    results = run_continual(world_name, cfg, parser, seed, condition=condition,
                                            n_tasks=n_tasks, max_steps=max_steps,
                                            checkpoint_dir=out / "checkpoints_continual" / world_name / condition / str(seed)
                                            if condition in ABLATION_MAP else None)
                    for phase, res in enumerate(results):
                        row = res.to_dict()
                        row["condition"] = condition
                        row["phase"] = phase
                        writer.write(row)
                        rows.append(row)
    agg = _aggregate(rows, ["world", "condition", "phase"])
    save_json(out / "aggregate_continual.json", {"aggregate": agg})
    _plot_continual(rows, out / "plot_continual.png")
    # transfer / forgetting summary
    summary: dict[str, Any] = {}
    for world_name in worlds:
        for condition in conditions:
            phases = [a for a in agg if a["world"] == world_name and a["condition"] == condition]
            if not phases:
                continue
            first = next((p for p in phases if p["phase"] == 0), None)
            last_learning = next((p for p in phases if p["phase"] == n_tasks - 1), None)
            retention = next((p for p in phases if p["phase"] == n_tasks), None)
            summary[f"{world_name}/{condition}"] = {
                "phase0": first["success_mean"] if first else 0.0,
                "last_phase": last_learning["success_mean"] if last_learning else 0.0,
                "retention": retention["success_mean"] if retention else 0.0,
                "forgetting": (first["success_mean"] - retention["success_mean"]) if (first and retention) else 0.0,
                "transfer": (last_learning["success_mean"] - first["success_mean"]) if (first and last_learning) else 0.0,
            }
    save_json(out / "continual_summary.json", summary)
    return {"aggregate": agg, "summary": summary}


def calibration_report(agg: list[dict[str, Any]], out_dir: str | Path) -> dict[str, Any]:
    out = Path(out_dir)
    report: dict[str, Any] = {}
    for row in agg:
        key = f"{row['world']}/{row['condition']}"
        report[key] = {"ece": row["ece"], "confidence": row["confidence_mean"],
                       "accuracy": row["success_mean"], "brier_proxy": (row["confidence_mean"] - row["success_mean"]) ** 2}
    save_json(out / "calibration.json", report)
    return report
