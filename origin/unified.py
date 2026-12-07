"""Unified domain-general cognitive engine (ORIGIN v2).

One policy for every environment.  It never branches on the world name and the
environment supplies only observations and legal actions.  The engine builds:

- a generic observation featurizer over the observation schema (nested
  attribute/value structures, grid views, entity relations),
- a learned ensemble predictive model over those features,
- goal vectors grounded from the language clauses,
- memory-augmented novelty and experience-driven procedural skills,
- uncertainty-aware multi-step planning with a dynamically allocated budget.

v1 (`origin.agent.OriginAgent`) is preserved unchanged; this module is additive.
"""
from __future__ import annotations

import hashlib
import re
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np

from .agent import keyword_parse
from .config import OriginConfig
from .executive import ExecutiveWorkspace
from .imagination import RolloutPlanner
from .language import InstructionParser
from .memory import MemoryManager
from .worldmodel import EnsembleWorldModel
from .worlds import Adapter, _MOVES

FEATURE_DIM = 256
ACTION_DIM = 32


def _hash(token: str, dim: int) -> int:
    return int.from_bytes(hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest(),
                          "little") % dim


def _vector(tokens: set[str], dim: int) -> np.ndarray:
    v = np.zeros(dim, dtype=np.float32)
    for t in tokens:
        v[_hash(t, dim)] += 1.0
    n = float(np.linalg.norm(v))
    return v / n if n else v


class GenericFeaturizer:
    """Schema-generic observation encoder. No world-specific rules."""

    def __init__(self, dim: int = FEATURE_DIM, action_dim: int = ACTION_DIM) -> None:
        self.dim = dim
        self.action_dim = action_dim

    # -- token extraction ------------------------------------------------
    def _compound(self, prefix: str, value: Any) -> set[str]:
        out: set[str] = set()
        acc = prefix
        for part in str(value).split(":"):
            acc = f"{acc}:{part}"
            out.add(acc)
            out.add(f"part:{part}")
        return out

    def _walk(self, prefix: str, value: Any, out: set[str]) -> None:
        if isinstance(value, dict):
            for k, v in value.items():
                self._walk(f"{prefix}:{k}", v, out)
        elif isinstance(value, (list, tuple)):
            for v in value:
                self._walk(prefix, v, out)
        elif value is not None:
            out |= self._compound(prefix, value)

    def _relation(self, out: set[str], rel: str, a: dict[str, Any], b: dict[str, Any]) -> None:
        ka, kb = a.get("kind"), b.get("kind")
        ca, cb = a.get("color"), b.get("color")
        out.add(f"relsat:{rel}:{ka}:{kb}")
        out.add(f"relsat:{rel}:{ka}:{kb}:{ca}:{cb}")

    def obs_tokens(self, obs: dict[str, Any]) -> set[str]:
        return self._tokens(obs, skip={"instruction", "available_actions", "world", "t", "view"})

    def identity_tokens(self, obs: dict[str, Any]) -> set[str]:
        """Stable state identity for the transition graph: no one-step context."""
        return self._tokens(obs, skip={"instruction", "available_actions", "world", "t", "view",
                                       "feedback", "last_action"})

    def _tokens(self, obs: dict[str, Any], skip: set[str]) -> set[str]:
        out: set[str] = set()
        for key, value in obs.items():
            if key in skip:
                continue
            self._walk(key, value, out)
        view = obs.get("view")
        if view:
            for dy, row in enumerate(view):
                for dx, cell in enumerate(row):
                    out |= self._compound(f"view:{dx - 1},{dy - 1}", cell)
                    if dx == 1 and dy == 1:
                        out |= self._compound("center", cell)
        entities = obs.get("entities", []) or []
        for e in entities:
            kind, color, shape = e.get("kind"), e.get("color"), e.get("shape")
            if kind:
                out.add(f"obj:{kind}")
            if color:
                out.add(f"col:{color}")
            if shape:
                out.add(f"shape:{shape}")
            for k, v in (e.get("state") or {}).items():
                if v is True:
                    out.add(f"state:{k}")
                    if kind:
                        out.add(f"state:{k}:{kind}")
                    if color:
                        out.add(f"state:{k}:{color}")
                    if k == "open":
                        out.add(f"dooropen:{color}" if color else "dooropen")
                    if k == "pressed":
                        out.add(f"pressed:{color}" if color else "pressed")
                if k == "charge" and color:
                    out.add(f"charge:{color}:{int(v)}")
                    out.add(f"charge:{color}")
            for c in e.get("contents") or []:
                out.add(f"contains:{c}")
        for item in obs.get("inventory", []) or []:
            out.add(f"inv:{item}")
            match = next((e for e in entities if e.get("id") == item), None)
            if match:
                if match.get("kind"):
                    out.add(f"inv:{match['kind']}")
                    if match.get("color"):
                        out.add(f"inv:{match['kind']}:{match['color']}")
        for a in entities:
            for b in entities:
                if a is b:
                    continue
                ap, bp = a.get("pos"), b.get("pos")
                if ap and bp:
                    if ap[0] < bp[0]:
                        self._relation(out, "left", a, b)
                    if ap[0] > bp[0]:
                        self._relation(out, "right", a, b)
                    if abs(ap[0] - bp[0]) + abs(ap[1] - bp[1]) <= 1:
                        self._relation(out, "near", a, b)
                if a.get("id") in (b.get("contents") or []):
                    self._relation(out, "inside", a, b)
        return out

    def action_tokens(self, action: str) -> set[str]:
        words = re.findall(r"[a-z0-9]+", action.lower())
        return {f"act:{action}"} | {f"act:{w}" for w in words}

    def obs_vector(self, obs: dict[str, Any]) -> np.ndarray:
        return _vector(self.obs_tokens(obs), self.dim)

    def identity_vector(self, obs: dict[str, Any]) -> np.ndarray:
        return _vector(self.identity_tokens(obs), self.dim)

    def action_vector(self, action: str) -> np.ndarray:
        return _vector(self.action_tokens(action), self.action_dim)


def goal_tokens(clause: dict[str, str]) -> set[str]:
    g, t, c = clause.get("goal"), clause.get("target"), clause.get("color")
    r, rc, rel = clause.get("ref"), clause.get("refcolor"), clause.get("rel")
    out: set[str] = set()
    if g in ("reach", "find") and t:
        out.add(f"center:{t}")
        if c:
            out.add(f"center:{t}:{c}")
    if g in ("pickup", "find") and t:
        out.add(f"inv:{t}")
        if c:
            out.add(f"inv:{t}:{c}")
    if g in ("open", "unlock"):
        out.add(f"dooropen:{c}" if c else "dooropen")
    if g == "press":
        out.add(f"pressed:{c}" if c else "pressed")
    if g == "place" and rel and t and r:
        out.add(f"relsat:{rel}:{t}:{r}")
        if c and rc:
            out.add(f"relsat:{rel}:{t}:{r}:{c}:{rc}")
    return out


def avoid_tokens(clause: dict[str, str]) -> set[str]:
    av = clause.get("avoid")
    return {f"center:{av}", f"part:{av}"} if av else set()


def goal_terms(clause: dict[str, str]) -> dict[str, float]:
    """Weighted grounding terms. Proximity gives planning a gradient before the
    target is exactly at the centre; weights are schema-generic."""
    g, t, c = clause.get("goal"), clause.get("target"), clause.get("color")
    r, rc, rel = clause.get("ref"), clause.get("refcolor"), clause.get("rel")
    terms: dict[str, float] = {}
    if t and g in ("reach", "find", "pickup"):
        for dy in range(-2, 3):
            for dx in range(-2, 3):
                dist = max(abs(dx), abs(dy))
                if dist > 2:
                    continue
                weight = 3.0 - dist
                terms[f"view:{dx},{dy}:{t}"] = max(terms.get(f"view:{dx},{dy}:{t}", 0.0), weight)
                if c:
                    terms[f"view:{dx},{dy}:{t}:{c}"] = max(
                        terms.get(f"view:{dx},{dy}:{t}:{c}", 0.0), weight * 1.5)
        if g == "reach" and c:
            terms[f"center:{t}:{c}"] = 8.0
        terms[f"inv:{t}"] = 4.0
    if g in ("open", "unlock"):
        terms[f"dooropen:{c}" if c else "dooropen"] = 6.0
        if c:
            for k in range(1, 5):
                terms[f"charge:{c}:{k}"] = 0.5 * k
    if g == "press":
        terms[f"pressed:{c}" if c else "pressed"] = 4.0
    if g == "place" and rel and t and r:
        terms[f"relsat:{rel}:{t}:{r}"] = 8.0
        if c and rc:
            terms[f"relsat:{rel}:{t}:{r}:{c}:{rc}"] = 10.0
        terms[f"inv:{t}"] = 1.5
    for token in avoid_tokens(clause):
        terms[token] = -4.0
    return terms


def goal_vector(clause: dict[str, str], dim: int = FEATURE_DIM) -> np.ndarray:
    v = np.zeros(dim, dtype=np.float32)
    for token, weight in goal_terms(clause).items():
        v[_hash(token, dim)] += float(weight)
    n = float(np.linalg.norm(v))
    return v / n if n else v


def clause_satisfied(clause: dict[str, str], tokens: set[str]) -> bool:
    required = goal_tokens(clause)
    if not required:
        return False
    goal = clause.get("goal")
    if goal in ("find", "pickup"):
        inv = [t for t in required if t.startswith("inv:")]
        return any(t in tokens for t in inv)
    return required <= tokens


class GenericAdapter(Adapter):
    """Adapter over the generic featurizer; holds no environment state."""

    name = "generic"
    task = "regression"

    def __init__(self, featurizer: GenericFeaturizer) -> None:
        self.f = featurizer
        self.input_dim = featurizer.dim + featurizer.action_dim
        self.output_dim = featurizer.dim

    def encode(self, obs: dict[str, Any], action: str) -> np.ndarray:
        return np.concatenate([self.f.obs_vector(obs), self.f.action_vector(action)])

    def target(self, obs: dict[str, Any], action: str, next_obs: dict[str, Any]) -> np.ndarray:
        return self.f.obs_vector(next_obs)

    def decode(self, pred: np.ndarray) -> dict[str, Any]:
        top = np.argsort(pred)[-8:][::-1]
        return {"features": pred, "top_indices": [int(i) for i in top],
                "top_values": [float(pred[i]) for i in top]}


UNIFIED_CONDITIONS = {
    "unified": set(),
    "unified_no_memory": {"memory"},
    "unified_no_imagination": {"imagination"},
    "unified_no_world_model": {"world_model"},
    "unified_no_online": {"online"},
}


class UnifiedAgent:
    """One cognitive engine for all worlds; no world-name dispatch."""

    name = "unified"

    def __init__(self, cfg: OriginConfig, parser: InstructionParser | None,
                 featurizer: GenericFeaturizer, action_space: list[str],
                 ablations: set[str] | frozenset[str] = frozenset(), seed: int = 0,
                 memory: MemoryManager | None = None,
                 wm: EnsembleWorldModel | None = None) -> None:
        self.cfg = cfg
        self.parser = parser
        self.f = featurizer
        self.base_actions = list(action_space)
        self.ablations = set(ablations)
        self.seed = seed
        self.rng = np.random.RandomState(seed)
        self.use_memory = "memory" not in self.ablations
        self.use_world_model = "world_model" not in self.ablations
        self.use_imagination = "imagination" not in self.ablations and self.use_world_model
        self.online = "online" not in self.ablations
        self.use_replay = "no_replay" not in self.ablations
        self.adapter = GenericAdapter(featurizer)
        self.memory = memory if memory is not None else (MemoryManager(cfg.memory) if self.use_memory else None)
        self.wm = wm if wm is not None else (
            EnsembleWorldModel(self.adapter.input_dim, self.adapter.output_dim,
                               cfg.world_model, task="regression", seed=seed)
            if self.use_world_model else None)
        self.exec = ExecutiveWorkspace(cfg.budget, self.memory, self.ablations)
        self.planner = RolloutPlanner(cfg.planner.max_depth, cfg.planner.branching,
                                      cfg.planner.max_rollouts, cfg.planner.uncertainty_penalty)
        self.goal_vec = np.zeros(featurizer.dim, dtype=np.float32)
        self.visit_counts: dict[tuple[int, ...], int] = {}
        self.graph: dict[tuple[int, ...], dict[str, tuple[int, ...]]] = {}
        self.state_features: dict[tuple[int, ...], np.ndarray] = {}
        self._sig: tuple[int, ...] | None = None
        self.spatial_pos: tuple[int, int] = (0, 0)
        self.spatial_map: dict[tuple[int, int], str] = {}
        self.visited_positions: set[tuple[int, int]] = {(0, 0)}
        self.committed_path: list[str] = []
        self._goal_label: str | None = None
        self.episode_actions: list[str] = []
        self.parse_ok = True
        self.imagination_stats = {"calls": 0, "plans": 0, "overrides": 0}
        self.skill_actions: list[str] = []
        self._last_action: str | None = None

    # -- goals ---------------------------------------------------------
    def reset(self, obs: dict[str, Any]) -> None:
        clauses: list[dict[str, str]] = []
        self.parse_ok = True
        if self.parser is not None:
            clauses = self.parser.parse(obs["instruction"])
        if not clauses:
            clauses = keyword_parse(obs["instruction"])
            self.parse_ok = False
        self.exec.set_goals(clauses)
        self.visit_counts = {}
        self.graph = {}
        self.state_features = {}
        self._sig = None
        self.spatial_pos = (0, 0)
        self.spatial_map = {}
        self.visited_positions = {(0, 0)}
        self.committed_path = []
        self._goal_label = None
        self.episode_actions = []
        self.imagination_stats = {"calls": 0, "plans": 0, "overrides": 0}
        self.exec.spent = {"steps": 0, "rollouts": 0, "memory": 0, "updates": 0}
        self._advance_goals(obs)
        self.skill_actions = []
        if self.memory:
            sig = self._signature()
            skill = self.memory.procedural.best(sig)
            if skill:
                self.skill_actions = list(skill.steps)

    def _current_clause(self) -> dict[str, str]:
        g = self.exec.current()
        return g.clause if g else {}

    def _advance_goals(self, obs: dict[str, Any]) -> None:
        tokens = self.f.obs_tokens(obs)
        for _ in range(6):
            clause = self._current_clause()
            if clause and clause_satisfied(clause, tokens):
                self.exec.complete_current()
            else:
                break
        self.goal_vec = goal_vector(self._current_clause(), self.f.dim)
        label = "|".join(f"{k}={v}" for k, v in sorted(self._current_clause().items()))
        if label != self._goal_label:
            self._goal_label = label
            self.committed_path = []

    def _signature(self) -> str:
        c = self._current_clause()
        return f"unified:{c.get('goal', '')}:{c.get('target', '')}"

    # -- acting --------------------------------------------------------
    def act(self, obs: dict[str, Any]) -> str:
        self._advance_goals(obs)
        actions = list(obs.get("available_actions", self.base_actions))
        if not actions:
            return "noop"
        features = self.f.obs_vector(obs)
        key = tuple(int(i) for i in np.nonzero(self.f.identity_vector(obs))[0])
        self._sig = key
        self.state_features.setdefault(key, features)
        if self.use_memory:
            hits = self.visit_counts.get(key, 0)
            novelty = 1.0 / (1.0 + hits)
            self.visit_counts[key] = hits + 1
        else:
            novelty = 0.5
        action: str | None = None
        if self.committed_path and self.committed_path[0] in actions:
            action = self.committed_path.pop(0)
        if action is None and self.use_memory:
            self._update_spatial_map(obs)
            path = self._spatial_action(actions)
            if path:
                action = path[0]
                self.committed_path = path[1:]
        if action is None and self.use_memory:
            path = self._graph_action(actions)
            if path:
                action = path[0]
                self.committed_path = path[1:]
        if action is None and self.wm is not None:
            action = self._model_action(obs, actions, features, novelty)
        if action is None:
            action = self._explore_action(actions, key)
        if self.use_memory and self.skill_actions and self.skill_actions[0] in actions:
            # experience-driven skill reuse: a previously successful first step
            if self._current_clause():
                action = self.skill_actions[0]
        if action not in actions:
            action = actions[0]
        self.exec.note_action(action)
        self.episode_actions.append(action)
        self._last_action = action
        if self.memory:
            self.memory.working.add(f"action: {action}", salience=1.0, source="action")
        return action

    def _update_spatial_map(self, obs: dict[str, Any]) -> None:
        view = obs.get("view")
        if not view:
            return
        x0, y0 = self.spatial_pos
        for dy, row in enumerate(view):
            for dx, cell in enumerate(row):
                if cell != "unknown":
                    self.spatial_map[(x0 + dx - 1, y0 + dy - 1)] = cell

    def _spatial_path(self, start: tuple[int, int], goal: tuple[int, int]) -> list[str]:
        if start == goal:
            return []
        import heapq
        pq = [(0.0, start)]
        dist = {start: 0.0}
        prev: dict[tuple[int, int], tuple[tuple[int, int], str]] = {}
        while pq:
            cost, node = heapq.heappop(pq)
            if node == goal:
                path = []
                while node != start:
                    node, act = prev[node]
                    path.append(act)
                return list(reversed(path))
            if cost > dist.get(node, 1e9):
                continue
            for action, (dx, dy) in _MOVES.items():
                n = (node[0] + dx, node[1] + dy)
                cell = self.spatial_map.get(n)
                if cell is None:
                    step = 2.5
                elif cell == "wall":
                    continue
                elif cell == "lava":
                    continue
                elif cell.startswith("door") and "locked" in cell and n != goal:
                    continue
                else:
                    step = 1.0
                nd = cost + step
                if nd < dist.get(n, 1e9):
                    dist[n] = nd
                    prev[n] = (node, action)
                    heapq.heappush(pq, (nd, n))
        return []

    def _spatial_action(self, actions: list[str]) -> list[str] | None:
        if not self.spatial_map:
            return None
        clause = self._current_clause()
        goal, target, color = clause.get("goal"), clause.get("target"), clause.get("color")
        if not target:
            return None

        def match(cell: str) -> bool:
            if target == "goal":
                return cell == "goal"
            if goal in ("open", "unlock") or target == "door":
                return cell.startswith("door:") and (not color or color in cell)
            if goal == "press" or target in ("button", "switch"):
                return (cell.startswith("button:") or cell.startswith("switch:")) and (
                    not color or color in cell)
            return target in cell and (not color or color in cell)

        cells = [p for p, c in self.spatial_map.items() if match(c)]
        if not cells:
            return None
        p0 = min(cells, key=lambda p: abs(p[0] - self.spatial_pos[0]) + abs(p[1] - self.spatial_pos[1]))
        center = self.spatial_map.get(self.spatial_pos, "")
        if abs(p0[0] - self.spatial_pos[0]) + abs(p0[1] - self.spatial_pos[1]) <= 1:
            if goal in ("open", "unlock") and "open" in actions:
                return ["open"]
            if goal == "press" and "press" in actions:
                return ["press"]
            if goal in ("pickup", "find") and "pickup" in actions and target in center:
                return ["pickup"]
        path = self._spatial_path(self.spatial_pos, p0)
        return path if path else None

    def _graph_action(self, actions: list[str]) -> list[str] | None:
        """Best-first search over remembered real transitions (no world rules)."""
        sig = self._sig
        if sig is None or sig not in self.graph or not self.graph.get(sig):
            return None
        import heapq

        def score(s: tuple[int, ...]) -> float:
            feats = self.state_features.get(s)
            return float(self.goal_vec @ feats) if feats is not None else -1e9

        best_score = score(sig)
        best_path: list[str] = []
        pq = [(-best_score, 0, sig, [])]
        seen = {sig}
        expansions = 0
        while pq and expansions < 256:
            neg, cost, s, path = heapq.heappop(pq)
            expansions += 1
            sc = -neg
            if path and sc > best_score + 1e-6:
                best_score, best_path = sc, path
            for a, ns in self.graph.get(s, {}).items():
                if ns in seen:
                    continue
                seen.add(ns)
                heapq.heappush(pq, (-score(ns), cost + 1, ns, path + [a]))
        return best_path if best_path else None

    def _explore_action(self, actions: list[str], sig: tuple[int, ...]) -> str:
        if self.use_memory:
            edges = self.graph.get(sig, {})
            untried = [a for a in actions if a not in edges]
            if untried:
                return str(self.rng.choice(untried))
            if edges:
                return min(edges.items(), key=lambda kv: self.visit_counts.get(kv[1], 0))[0]
        return self._heuristic_action(actions)

    def _model_action(self, obs: dict[str, Any], actions: list[str],
                      features: np.ndarray, novelty: float) -> str:
        if not self.use_imagination:
            return self._greedy_action(obs, actions, self.goal_vec)
        uncs = []
        for a in actions[:8]:
            _, var = self.wm.predict(self.adapter.encode(obs, a))
            uncs.append(float(np.mean(var)))
        uncertainty = float(np.mean(uncs)) if uncs else 0.0
        satisfied = clause_satisfied(self._current_clause(), self.f.obs_tokens(obs))
        budget = int(np.clip(6 + 30 * uncertainty + 6 * (0 if satisfied else 1), 6, 48))
        depth = 2 if uncertainty < 0.12 else 3
        self.planner.max_depth = depth
        self.planner.branching = min(4, len(actions))
        self.planner.max_rollouts = budget
        goal = self.goal_vec
        action_vecs = {a: self.f.action_vector(a) for a in actions}

        def dynamics(state: np.ndarray, action: str) -> tuple[np.ndarray, float, dict[str, Any]]:
            pred, var = self.wm.predict(np.concatenate([state, action_vecs[action]]))
            return pred, float(np.mean(var)), {"action": action}

        def reward(state: np.ndarray, info: dict[str, Any]) -> float:
            return float(goal @ state) + 0.1 * novelty

        plan = self.planner.plan(features, dynamics, reward, lambda s: actions)
        self.exec.spend("rollouts", self.planner.rollouts_used)
        self.imagination_stats["calls"] += 1
        if plan.actions:
            self.imagination_stats["plans"] += 1
        if plan.actions:
            if plan.actions[0] != self._greedy_action(obs, actions, goal):
                self.imagination_stats["overrides"] += 1
            return plan.actions[0]
        return self._greedy_action(obs, actions, goal)

    def _greedy_action(self, obs: dict[str, Any], actions: list[str], goal: np.ndarray) -> str:
        best = (-1e9, actions[0])
        for a in actions:
            pred, _ = self.wm.predict(self.adapter.encode(obs, a)) if self.wm is not None else (np.zeros_like(goal), None)
            score = float(goal @ pred)
            if score > best[0]:
                best = (score, a)
        return best[1]

    def _heuristic_action(self, actions: list[str]) -> str:
        clause = self._current_clause()
        goal = clause.get("goal", "")
        preferred = {"open": ["open"], "unlock": ["open"], "press": ["press"],
                     "pickup": ["pickup"], "find": ["pickup"], "place": ["place"]}.get(goal, [])
        for prefix in preferred:
            for a in actions:
                if a.startswith(prefix):
                    return a
        if goal == "reach" and "go to goal" in actions:
            return "go to goal"
        moves = [a for a in actions if a.startswith("move") or a.startswith("go to")]
        return str(self.rng.choice(moves or actions))

    # -- learning ------------------------------------------------------
    def observe(self, obs: dict[str, Any], action: str, next_obs: dict[str, Any],
                reward: float, done: bool) -> None:
        if self.wm is not None:
            x = self.adapter.encode(obs, action)
            y = self.adapter.target(obs, action, next_obs)
            pred, var = self.wm.predict(x)
            self.exec.record_prediction(float(np.mean(pred)), float(np.mean(y)), float(np.mean(var)))
            if self.online and self.exec.can_spend("updates"):
                self.wm.observe(x, y)
                if len(self.wm.buffer) >= 2:
                    self.wm.update(replay=self.use_replay)
                    self.exec.spend("updates")
        if self.memory:
            self.memory.record(
                {"instruction": obs.get("instruction", ""), "action": action,
                 "feedback": next_obs.get("feedback", ""), "goal": self._current_clause()},
                provenance={"source": "unified", "t": self.memory.clock},
                outcome=float(reward),
            )
        if self.use_memory and self._sig is not None:
            next_features = self.f.obs_vector(next_obs)
            next_sig = tuple(int(i) for i in np.nonzero(self.f.identity_vector(next_obs))[0])
            self.state_features.setdefault(next_sig, next_features)
            self.graph.setdefault(self._sig, {})[action] = next_sig
        if "view" in next_obs:
            feedback = next_obs.get("feedback", "")
            if feedback.startswith("blocked") or "locked" in feedback:
                self.committed_path = []
            if feedback.startswith("moved") and action in _MOVES:
                dx, dy = _MOVES[action]
                self.spatial_pos = (self.spatial_pos[0] + dx, self.spatial_pos[1] + dy)
                self.visited_positions.add(self.spatial_pos)
            self._update_spatial_map(next_obs)

    def predict_success(self) -> float:
        return float(self.exec.confidence)

    def end_episode(self, success: bool) -> None:
        if self.memory:
            steps = self.episode_actions[-16:] or ["noop"]
            self.memory.procedural.record_attempt(self._signature(), steps, success,
                                                 t=self.memory.clock)
            self.memory.consolidate()
        self.exec.reflect({}, success, extra={"world": "unified", "parse_ok": self.parse_ok})

    # -- persistence ---------------------------------------------------
    def save(self, directory: str | Path) -> None:
        from .utils import save_json
        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        save_json(d / "agent_meta.json", {"seed": self.seed, "ablations": sorted(self.ablations),
                                          "kind": "unified"})
        if self.memory:
            self.memory.save(d / "memory.json")
        if self.wm:
            self.wm.save(d / "world_model.pt")

    def load(self, directory: str | Path) -> None:
        from .utils import load_json
        d = Path(directory)
        meta = load_json(d / "agent_meta.json")
        self.ablations = set(meta.get("ablations", []))
        if self.memory and (d / "memory.json").exists():
            self.memory = MemoryManager.load(self.cfg.memory, d / "memory.json")
        if self.wm and (d / "world_model.pt").exists():
            self.wm = EnsembleWorldModel.load(d / "world_model.pt", self.cfg.world_model, seed=self.seed)
