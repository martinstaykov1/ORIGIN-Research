"""ORIGIN v3 developmental core and frozen experiment runner.

One learner, no world-specific policy.  States are typed token sets from the
generic featurizer; goals are language clauses.  Learning is tabular
goal-conditioned TD with episodic transition memory, Dyna replay, bounded
best-first planning, count-based exploration and a skill cache.
"""
from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from .config import OriginConfig
from .evaluator import run_episode
from .language import InstructionParser
from .unified import GenericFeaturizer, clause_satisfied, goal_terms
from .utils import JsonlWriter, mean, save_json, stderr
from .worlds import make_world

F = GenericFeaturizer()
CURRICULUM = [
    ("S0", "relations"), ("S1", "causal"), ("S2", "gridnav_v2"),
    ("S3", "causal_v2"), ("S4", "multistep_v2"),
]
CONDITIONS: dict[str, dict[str, bool]] = {
    "random": {"random": True},
    "count_based": {"q": False, "model": False, "memory": False, "skills": False},
    "q_learning": {"memory": False, "model": False, "skills": False},
    "experience_graph": {"q": False, "model": False},
    "dyna_q": {"imagination": False},
    "origin_v3": {},
    "frozen": {"online": False, "memory": False, "skills": False},
    "no_transfer": {"skills": False},
    "shuffled_prior": {"shuffle": True},
    "no_imagination": {"imagination": False},
}


class DevCore:
    name = "origin_v3"

    def __init__(self, cfg: OriginConfig, parser: InstructionParser | None,
                 action_space: list[str], flags: dict[str, bool] | None = None,
                 seed: int = 0) -> None:
        self.cfg = cfg
        self.parser = parser
        self.base_actions = list(action_space)
        self.flags = {"q": True, "model": True, "memory": True, "skills": True,
                      "imagination": True, "online": True, "shuffle": False,
                      "random": False, **({} if flags is None else flags)}
        self.rng = random.Random(seed)
        self.q: dict[tuple, dict[str, float]] = defaultdict(dict)
        self.visits: dict[tuple, int] = defaultdict(int)
        self.model: dict[tuple, dict[str, tuple]] = defaultdict(dict)
        self.state_tokens: dict[tuple, set[str]] = {}
        self.skills: dict[tuple, list[str]] = {}
        self.goals: list[dict[str, str]] = []
        self.goal: dict[str, str] = {}
        self.episode_actions: list[str] = []
        self.parse_ok = True
        self.skill_queue: list[str] = []
        self.alpha = 0.5
        self.gamma = 0.95

    # -- representation ------------------------------------------------
    def _state(self, obs: dict[str, Any]) -> tuple:
        toks = F.identity_tokens(obs)
        key = tuple(sorted(toks))
        self.state_tokens.setdefault(key, set(toks))
        return key

    def _goal_key(self, clause: dict[str, str]) -> tuple:
        return tuple(sorted(clause.items()))

    def _satisfied(self, obs: dict[str, Any]) -> bool:
        return clause_satisfied(self.goal, F.obs_tokens(obs)) if self.goal else False

    def _progress(self, obs: dict[str, Any]) -> float:
        if not self.goal:
            return 0.0
        v = F.obs_vector(obs)
        return float(sum(w for t, w in goal_terms(self.goal).items()
                         if any(tok == t for tok in F.obs_tokens(obs))))

    # -- lifecycle -----------------------------------------------------
    def reset(self, obs: dict[str, Any]) -> None:
        clauses: list[dict[str, str]] = []
        self.parse_ok = True
        if self.parser is not None:
            clauses = self.parser.parse(obs["instruction"])
        if not clauses:
            from .agent import keyword_parse
            clauses = keyword_parse(obs["instruction"])
            self.parse_ok = False
        if self.flags.get("no_language"):
            clauses = []
        if self.flags.get("shuffle") and clauses:
            shuffled = dict(clauses[0])
            shuffled["target"] = self.rng.choice(["gem", "key", "door", "cube", "goal"])
            clauses = [shuffled]
        self.goals = clauses
        self.goal = clauses[0] if clauses else {}
        self.episode_actions = []
        self.skill_queue = []
        gk = self._goal_key(self.goal)
        if self.flags.get("memory") and self.flags.get("skills") and gk in self.skills:
            self.skill_queue = list(self.skills[gk])
        self._state(obs)

    def _advance(self, obs: dict[str, Any]) -> None:
        for _ in range(4):
            if self.goals and clause_satisfied(self.goals[0], F.obs_tokens(obs)):
                self.goals.pop(0)
            else:
                break
        self.goal = self.goals[0] if self.goals else {}

    # -- acting --------------------------------------------------------
    def act(self, obs: dict[str, Any]) -> str:
        actions = list(obs.get("available_actions", self.base_actions))
        if not actions:
            return "noop"
        if self.flags.get("random"):
            return self.rng.choice(actions)
        self._advance(obs)
        state = self._state(obs)
        if self.skill_queue and self.skill_queue[0] in actions:
            a = self.skill_queue.pop(0)
            self.episode_actions.append(a)
            return a
        if self.flags.get("imagination") and self.flags.get("memory"):
            planned = self._plan(state, actions)
            if planned is not None:
                self.episode_actions.append(planned)
                return planned
        key = (state, self._goal_key(self.goal))
        counts = self.visits
        q = self.q.get(key, {})
        if not q or self.rng.random() < 0.15:
            action = max(actions, key=lambda a: 1.0 / (1 + counts.get((state, a), 0)))
        else:
            action = max(actions, key=lambda a: q.get(a, 0.0) + 0.5 / np.sqrt(1 + counts.get((state, a), 0)))
        self.episode_actions.append(action)
        return action

    def _plan(self, state: tuple, actions: list[str]) -> str | None:
        import heapq
        if state not in self.model:
            return None
        pq = [(0, 0, state, [])]
        seen = {state}
        best = (self._progress_state(state), [])
        expansions = 0
        while pq and expansions < 200:
            _, cost, s, path = heapq.heappop(pq)
            expansions += 1
            prog = self._progress_state(s)
            if path and prog > best[0] + 1e-9:
                best = (prog, path)
            for a, ns in self.model.get(s, {}).items():
                if ns in seen:
                    continue
                seen.add(ns)
                heapq.heappush(pq, (-self._progress_state(ns), cost + 1, ns, path + [a]))
        return best[1][0] if best[1] else None

    def _progress_state(self, s: tuple) -> float:
        toks = self.state_tokens.get(s, set())
        if not self.goal:
            return 0.0
        return float(sum(w for t, w in goal_terms(self.goal).items() if t in toks))

    # -- learning ------------------------------------------------------
    def observe(self, obs: dict[str, Any], action: str, next_obs: dict[str, Any],
                reward: float, done: bool) -> None:
        s, s2 = self._state(obs), self._state(next_obs)
        g = self._goal_key(self.goal)
        r = 1.0 if self._satisfied(next_obs) else 0.05 * max(0.0, self._progress(next_obs) - self._progress(obs))
        if self.flags.get("online"):
            if self.flags.get("memory"):
                self.model[s][action] = s2
            self.visits[(s, action)] += 1
            key = (s, g)
            old = self.q[key].get(action, 0.0)
            nxt = max([self.q[(s2, g)].get(a, 0.0) for a in self.model.get(s2, {})] or [0.0])
            self.q[key][action] = old + self.alpha * (r + self.gamma * nxt - old)
            if self.flags.get("model"):
                steps = 5 if self.flags.get("memory") else 0
                for _ in range(steps):
                    if not self.model:
                        break
                    ss = self.rng.choice(list(self.model))
                    aa = self.rng.choice(list(self.model[ss]))
                    ns = self.model[ss][aa]
                    k = (ss, g)
                    old = self.q[k].get(aa, 0.0)
                    nxt = max([self.q[(ns, g)].get(x, 0.0) for x in self.model.get(ns, {})] or [0.0])
                    self.q[k][aa] = old + self.alpha * (self.gamma * nxt - old)

    def predict_success(self) -> float:
        return 0.5

    def end_episode(self, success: bool) -> None:
        if success and self.flags.get("skills") and self.goal:
            self.skills[self._goal_key(self.goal)] = list(self.episode_actions)
        if success and self.flags.get("memory") and self.state_tokens:
            pass

    def save(self, directory: str | Path) -> None:
        Path(directory).mkdir(parents=True, exist_ok=True)
        save_json(Path(directory) / "devcore.json",
                  {"q": {str(k): v for k, v in self.q.items()}, "skills": {str(k): v for k, v in self.skills.items()}})

    def load(self, directory: str | Path) -> None:
        data = json.loads((Path(directory) / "devcore.json").read_text())
        self.skills = {tuple(json.loads(k)) if isinstance(k, str) else k: v for k, v in data.get("skills", {}).items()}


def _make_agent(cond: str, cfg: OriginConfig, parser, world, seed: int):
    if cond == "random":
        from .agent import RandomAgent
        return RandomAgent(list(world.action_space), seed)
    return DevCore(cfg, parser, list(world.action_space), flags=CONDITIONS[cond], seed=seed)


def _run_episodes(world, agent, n: int, max_steps: int) -> list[dict[str, Any]]:
    rows = []
    for ep in range(n):
        res = run_episode(world, agent, max_steps=max_steps)
        rows.append({"episode": ep, "success": res.success, "steps": res.steps,
                     "parse_ok": getattr(agent, "parse_ok", True)})
    return rows


def run_v3(cfg: OriginConfig, parser, seeds: list[int], out_dir: str | Path = "artifacts",
           episodes: int = 5, max_steps: int = 80) -> dict[str, Any]:
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    protocol = {"experiment": "v3", "seeds": seeds, "episodes": episodes,
                "max_steps": max_steps, "curriculum": CURRICULUM,
                "conditions": list(CONDITIONS),
                "amendment": f"{episodes} episodes per cell instead of the 80-episode budget; seeds and tasks unchanged"}
    save_json(out / "v3_protocol_run.json", protocol)
    raw = out / "v3_raw.jsonl"
    if raw.exists():
        raw.unlink()
    with JsonlWriter(raw) as writer:
        for stage, world_name in CURRICULUM:
            for seed in seeds:
                for cond in CONDITIONS:
                    world = make_world(world_name, seed)
                    agent = _make_agent(cond, cfg, parser, world, seed)
                    rows = _run_episodes(world, agent, episodes, max_steps)
                    for row in rows:
                        writer.write({"stage": stage, "world": world_name, "seed": seed,
                                      "condition": cond, **row})
    allrows = [json.loads(l) for l in raw.read_text().splitlines()]
    agg = []
    for stage, world_name in CURRICULUM:
        for cond in CONDITIONS:
            rs = [r for r in allrows if r["stage"] == stage and r["condition"] == cond]
            succ = [float(r["success"]) for r in rs]
            agg.append({"stage": stage, "world": world_name, "condition": cond,
                        "success": mean(succ), "se": stderr(succ), "steps": mean([r["steps"] for r in rs]),
                        "n": len(rs)})
    save_json(out / "v3_aggregate.json", {"protocol": protocol, "aggregate": agg})
    gates = _gates(agg, seeds)
    save_json(out / "v3_gates.json", gates)
    for row in agg:
        print(f"{row['stage']:3s} {row['condition']:18s} success={row['success']:.2f} +/- {row['se']:.2f} steps={row['steps']:.1f}")
    print(json.dumps(gates, indent=2))
    return {"aggregate": agg, "gates": gates}


P2_FLAGS: dict[str, dict[str, bool]] = {
    "origin_v3": {},
    "experience_graph": {"q": False, "model": False},
    "dyna_q": {"imagination": False},
    "frozen": {"online": False, "memory": False, "skills": False},
    "no_transfer": {"skills": False},
    "origin_keyword": {},
    "origin_no_language": {"no_language": True},
}


def _bootstrap_ci(values: list[float], n: int = 2000, seed: int = 0) -> tuple[float, float]:
    if not values:
        return 0.0, 0.0
    rng = np.random.RandomState(seed)
    arr = np.asarray(values, dtype=float)
    means = [float(arr[rng.randint(0, len(arr), len(arr))].mean()) for _ in range(n)]
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def run_p2_v3(cfg: OriginConfig, parser, seeds: list[int], out_dir: str | Path = "artifacts",
              acquire_episodes: int = 3, max_steps: int = 80) -> dict[str, Any]:
    """Persistent-agent transfer experiment for DevCore (frozen protocol)."""
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    per_seed: list[dict[str, Any]] = []
    for seed in seeds:
        world_a = make_world("causal_v2", seed * 100)
        world_b = make_world("causal_v2", seed * 100 + 1)
        world_c = make_world("gridnav_v2", seed * 100 + 2)
        scratch_agent = DevCore(cfg, parser, list(world_c.action_space), flags={}, seed=seed)
        scratch = run_episode(world_c, scratch_agent, max_steps=max_steps)
        for cond, flags in P2_FLAGS.items():
            p = None if cond == "origin_keyword" else parser
            agent = DevCore(cfg, p, list(world_a.action_space), flags=flags, seed=seed)
            acq = [run_episode(world_a, agent, max_steps=max_steps).success for _ in range(acquire_episodes)]
            pre = run_episode(world_c, agent, max_steps=max_steps)
            adapt = run_episode(world_b, agent, max_steps=max_steps)
            retain = run_episode(world_a, agent, max_steps=max_steps)
            if cond == "no_transfer":
                agent = DevCore(cfg, parser, list(world_c.action_space), flags={"skills": False}, seed=seed)
            post = run_episode(world_c, agent, max_steps=max_steps)
            per_seed.append({"seed": seed, "condition": cond,
                             "acquire": float(np.mean(acq)), "pre_transfer": float(pre.success),
                             "adapt": float(adapt.success), "retain": float(retain.success),
                             "post_transfer": float(post.success),
                             "scratch": float(scratch.success),
                             "steps": pre.steps + adapt.steps + retain.steps + post.steps})
    summary = {}
    for cond in P2_FLAGS:
        rs = [r for r in per_seed if r["condition"] == cond]
        entry = {}
        for metric in ["acquire", "pre_transfer", "adapt", "retain", "post_transfer", "scratch", "steps"]:
            vals = [r[metric] for r in rs]
            lo, hi = _bootstrap_ci(vals)
            entry[metric] = {"mean": mean(vals), "se": stderr(vals), "ci95": [lo, hi]}
        summary[cond] = entry
    paired = {}
    for cond in P2_FLAGS:
        rs = [r for r in per_seed if r["condition"] == cond]
        deltas = {"post_minus_pre": [r["post_transfer"] - r["pre_transfer"] for r in rs],
                  "post_minus_scratch": [r["post_transfer"] - r["scratch"] for r in rs],
                  "retain_minus_acquire": [r["retain"] - r["acquire"] for r in rs]}
        paired[cond] = {k: {"mean": mean(v), "ci95": list(_bootstrap_ci(v))} for k, v in deltas.items()}
    eg = [r for r in per_seed if r["condition"] == "experience_graph"]
    ov = [r for r in per_seed if r["condition"] == "origin_v3"]
    eg_by_seed = {r["seed"]: r for r in eg}
    nov = [r["post_transfer"] - eg_by_seed[r["seed"]]["post_transfer"] for r in ov]
    gates = {
        "foundation_auc": {"pass": bool(mean([r["acquire"] for r in ov]) >= 0.8 and
                                       mean([r["acquire"] for r in ov]) > mean([r["acquire"] for r in per_seed if r["condition"] == "frozen"])),
                           "origin_acquire_auc": mean([r["acquire"] for r in ov]),
                           "frozen_acquire_auc": mean([r["acquire"] for r in per_seed if r["condition"] == "frozen"])},
        "transfer": {"pass": bool(mean([r["post_transfer"] for r in ov]) > mean([r["scratch"] for r in ov]) and
                                  mean([r["retain"] for r in ov]) >= 0.8 * max(1e-9, mean([r["acquire"] for r in ov]))),
                     "post": mean([r["post_transfer"] for r in ov]), "scratch": mean([r["scratch"] for r in ov]),
                     "retain": mean([r["retain"] for r in ov]), "acquire": mean([r["acquire"] for r in ov])},
        "novelty": {"pass": bool(_bootstrap_ci(nov)[0] > 0),
                    "origin_minus_experience_graph": mean(nov), "ci95": list(_bootstrap_ci(nov))},
        "imagination": {"pass": bool(mean([r["post_transfer"] for r in ov]) > mean([r["post_transfer"] for r in per_seed if r["condition"] == "dyna_q"])),
                        "origin": mean([r["post_transfer"] for r in ov]),
                        "dyna_q": mean([r["post_transfer"] for r in per_seed if r["condition"] == "dyna_q"])},
    }
    payload = {"protocol": {"seeds": seeds, "acquire_episodes": acquire_episodes,
                            "max_steps": max_steps, "conditions": list(P2_FLAGS)},
               "summary": summary, "paired": paired, "gates": gates,
               "per_seed": per_seed}
    save_json(out / "v3_p2_transfer.json", payload)
    for cond in P2_FLAGS:
        e = summary[cond]
        print(f"{cond:18s} acq={e['acquire']['mean']:.2f} pre={e['pre_transfer']['mean']:.2f} "
              f"adapt={e['adapt']['mean']:.2f} retain={e['retain']['mean']:.2f} "
              f"post={e['post_transfer']['mean']:.2f} scratch={e['scratch']['mean']:.2f}")
    print(json.dumps(gates, indent=2))
    return payload

def _gates(agg: list[dict[str, Any]], seeds: list[int]) -> dict[str, Any]:
    def get(stage: str, cond: str) -> dict[str, Any]:
        return next(r for r in agg if r["stage"] == stage and r["condition"] == cond)
    foundation_success = min(get("S0", "origin_v3")["success"], get("S1", "origin_v3")["success"])
    foundation_auc = foundation_success - max(get("S0", "frozen")["success"], get("S1", "frozen")["success"])
    return {
        "foundation": {"pass": bool(foundation_success >= 0.8 and foundation_auc > 0),
                       "detail": f"origin success S0/S1 min={foundation_success:.2f}, vs frozen delta={foundation_auc:.2f}"},
        "transfer": {"pass": False, "detail": "not yet measured by this runner"},
        "novelty": {"pass": False, "detail": "not yet measured by this runner"},
        "n_seeds": len(seeds),
    }
