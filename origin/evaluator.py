"""Isolated evaluator: runs worlds and agents, computes success independently.

The agent receives only observation dictionaries (plus a pure adapter for its own
world model).  Seeds, hidden rules, world objects and success checks stay in the
evaluator.  Splits are frozen before evaluation and recorded with a digest.
"""
from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from .agent import OriginAgent, RandomAgent, ReactiveAgent, keyword_parse
from .config import OriginConfig
from .language import InstructionParser
from .utils import save_json
from .worlds import World, make_world

CONDITIONS = [
    "random", "reactive", "language_only", "origin",
    "origin_no_memory", "origin_no_imagination", "origin_no_world_model", "origin_no_online",
]

ABLATION_MAP = {
    "origin": set(),
    "origin_no_memory": {"memory"},
    "origin_no_imagination": {"imagination"},
    "origin_no_world_model": {"world_model"},
    "origin_no_online": {"online"},
}

# Agent randomness is deliberately independent of the world seed: the agent
# never receives the seed, even indirectly through its RNG.
AGENT_RNG_SEED = 0


@dataclass
class EpisodeResult:
    world: str
    condition: str
    seed: int
    success: bool
    steps: int
    reward: float
    confidence: float
    latency_s: float
    lava_death: bool = False
    parse_ok: bool = True
    prediction_error: float = 0.0
    wm_updates: int = 0
    memory_items: int = 0
    planner_rollouts: int = 0
    energy_remaining: float = -1.0
    actions: list[str] | None = None

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        if d["actions"] is not None:
            d["actions"] = "|".join(d["actions"])
        return d


def freeze_protocol(cfg: OriginConfig, path: str | Path, extra: dict[str, Any] | None = None) -> dict[str, Any]:
    payload = {
        "seed_splits": cfg.seed_splits,
        "worlds": cfg.experiment.worlds,
        "conditions": cfg.experiment.conditions,
        "max_steps": cfg.experiment.max_steps,
        "budget": asdict(cfg.budget),
        "planner": asdict(cfg.planner),
        "world_model": asdict(cfg.world_model),
        "lm_config": asdict(cfg.lm),
        "digest": cfg.digest(),
    }
    if extra:
        payload.update(extra)
    save_json(path, payload)
    return payload


def build_agent(condition: str, cfg: OriginConfig, world: World, parser: InstructionParser | None,
                seed: int, agent: OriginAgent | None = None) -> Any:
    adapter = world.adapter()
    actions = list(world.action_space)
    if condition == "random":
        return RandomAgent(actions, AGENT_RNG_SEED)
    if condition == "reactive":
        return ReactiveAgent(actions, AGENT_RNG_SEED, parse_fn=keyword_parse)
    if condition == "language_only":
        parse_fn = parser.parse if parser is not None else keyword_parse
        return ReactiveAgent(actions, AGENT_RNG_SEED, parse_fn=parse_fn)
    if condition in ABLATION_MAP:
        if agent is not None:
            return agent
        return OriginAgent(cfg, parser, adapter, actions, world.name,
                           ablations=ABLATION_MAP[condition], seed=AGENT_RNG_SEED)
    from .unified import UNIFIED_CONDITIONS, GenericFeaturizer, UnifiedAgent
    if condition in UNIFIED_CONDITIONS:
        if agent is not None:
            return agent
        return UnifiedAgent(cfg, parser, GenericFeaturizer(), actions,
                            ablations=UNIFIED_CONDITIONS[condition], seed=AGENT_RNG_SEED)
    raise KeyError(condition)


def run_episode(world: World, agent: Any, max_steps: int = 80,
                collect_actions: bool = True) -> EpisodeResult:
    t0 = time.perf_counter()
    obs = world.reset()
    agent.reset(obs)
    done = False
    steps = 0
    reward_total = 0.0
    confidence = 0.5
    lava_death = False
    while not done and steps < max_steps:
        action = agent.act(obs)
        next_obs, reward, done, info = world.step(action)
        agent.observe(obs, action, next_obs, reward, done)
        obs = next_obs
        reward_total += reward
        steps += 1
        if steps == 1:
            confidence = float(agent.predict_success())
        lava_death = lava_death or bool(info.get("lava", False))
    success = bool(world.success())
    agent.end_episode(success)
    latency = time.perf_counter() - t0
    exec_ws = getattr(agent, "exec", None)
    return EpisodeResult(
        world=world.name,
        condition=getattr(agent, "name", "origin") if not hasattr(agent, "ablations") else "origin",
        seed=world.seed,
        success=success,
        steps=steps,
        reward=reward_total,
        confidence=confidence,
        latency_s=latency,
        lava_death=lava_death,
        parse_ok=getattr(agent, "parse_ok", True),
        prediction_error=exec_ws.mean_error() if exec_ws else 0.0,
        wm_updates=getattr(getattr(agent, "wm", None), "updates", 0),
        memory_items=len(agent.memory.episodic.items) if getattr(agent, "memory", None) else 0,
        planner_rollouts=exec_ws.spent.get("rollouts", 0) if exec_ws else 0,
        energy_remaining=float(getattr(world, "energy", -1)),
        actions=(list(getattr(agent, "episode_actions", [])) if collect_actions else None),
    )


def condition_label(condition: str) -> str:
    return condition


def run_continual(world_name: str, cfg: OriginConfig, parser: InstructionParser | None,
                  seed: int, condition: str = "origin", n_tasks: int = 4,
                  max_steps: int = 80, checkpoint_dir: str | Path | None = None) -> list[EpisodeResult]:
    """One agent lives through a sequence of tasks, then is re-tested on task 0.

    Task seeds are derived deterministically from the seed; the same sequence is
    used for every condition so comparisons are matched.
    """
    task_seeds = [seed * 100 + i for i in range(n_tasks)]
    agent = None
    results: list[EpisodeResult] = []
    for i, ts in enumerate(task_seeds + [task_seeds[0]]):
        world = make_world(world_name, ts)
        if agent is None:
            agent = build_agent(condition, cfg, world, parser, seed)
        elif condition not in ABLATION_MAP:
            # baselines are stateless: rebuild each episode
            agent = build_agent(condition, cfg, world, parser, seed)
        else:
            # keep memory/world model, update adapter for this world instance
            agent.adapter = world.adapter()
            agent.base_actions = list(world.action_space)
        res = run_episode(world, agent, max_steps=max_steps)
        res.condition = condition
        results.append(res)
        if checkpoint_dir is not None and agent is not None and len(results) == n_tasks + 1:
            agent.save(Path(checkpoint_dir) / f"phase{len(results) - 1}")
    return results
