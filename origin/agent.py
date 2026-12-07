"""ORIGIN agent: the closed loop

    perceive -> retrieve -> predict -> plan -> act -> observe -> learn -> reflect -> communicate

The agent only ever sees observation dictionaries.  It never receives the world
object, its seed, hidden rules or evaluator state.
"""
from __future__ import annotations

import heapq
import json
import math
import random
from pathlib import Path
from typing import Any, Callable

import numpy as np

from .config import BudgetConfig, MemoryConfig, OriginConfig, PlannerConfig, WorldModelConfig
from .executive import ExecutiveWorkspace
from .imagination import RolloutPlanner
from .language import InstructionParser, OBJECTS, tag_token
from .memory import MemoryManager
from .utils import load_json, save_json
from .worldmodel import CausalHypotheses, EnsembleWorldModel
from .worlds import Adapter, _MOVES, COLORS, SHAPES

ALL_ABLATIONS = {"memory", "imagination", "world_model", "online"}


def keyword_parse(text: str) -> list[dict[str, str]]:
    """Simple keyword parser used by the reactive baseline (not by ORIGIN)."""
    words = text.lower().split()
    def find_after(keys: list[str]) -> str | None:
        for i, w in enumerate(words):
            if w in keys and i + 1 < len(words):
                return words[i + 1]
        return None
    color = next((w for w in words if w in COLORS), None)
    obj = next((w for w in words if w in OBJECTS + SHAPES and w not in ("the",)), None)
    if "open" in words:
        return [{"goal": "open", "target": "door", **({"color": color} if color else {})}]
    if "press" in words:
        target = "button" if "button" in words else "switch"
        return [{"goal": "press", "target": target, **({"color": color} if color else {})}]
    if "pick" in words:
        return [{"goal": "pickup", "target": obj or "key", **({"color": color} if color else {})}]
    if "put" in words or "move" in words:
        rel = next((w for w in words if w in ("left", "right", "inside", "near")), "near")
        return [{"goal": "place", "target": obj or "cube", "rel": rel}]
    if "find" in words:
        return [{"goal": "find", "target": obj or "key"}]
    if obj:
        return [{"goal": "reach", "target": obj, **({"color": color} if color else {})}]
    return []


class RandomAgent:
    name = "random"

    def __init__(self, action_space: list[str], seed: int = 0) -> None:
        self.base_actions = list(action_space)
        self.rng = random.Random(seed)
        self.actions = list(action_space)

    def reset(self, obs: dict[str, Any]) -> None:
        self.actions = list(obs.get("available_actions", self.base_actions))

    def act(self, obs: dict[str, Any]) -> str:
        self.actions = list(obs.get("available_actions", self.base_actions))
        return self.rng.choice(self.actions)

    def observe(self, obs: dict[str, Any], action: str, next_obs: dict[str, Any],
                reward: float, done: bool) -> None:
        pass

    def predict_success(self) -> float:
        return 0.5

    def end_episode(self, success: bool) -> None:
        pass


class ReactiveAgent:
    """Language-reactive baseline: no memory, no world model, no imagination."""

    name = "reactive"

    def __init__(self, action_space: list[str], seed: int = 0,
                 parse_fn: Callable[[str], list[dict[str, str]]] = keyword_parse) -> None:
        self.base_actions = list(action_space)
        self.rng = random.Random(seed)
        self.parse_fn = parse_fn
        self.clauses: list[dict[str, str]] = []
        self.actions = list(action_space)
        self.confidence = 0.5

    def reset(self, obs: dict[str, Any]) -> None:
        self.clauses = self.parse_fn(obs["instruction"])
        self.actions = list(obs.get("available_actions", self.base_actions))

    def _clause(self) -> dict[str, str]:
        return self.clauses[0] if self.clauses else {}

    def act(self, obs: dict[str, Any]) -> str:
        self.actions = list(obs.get("available_actions", self.base_actions))
        clause = self._clause()
        goal = clause.get("goal", "reach")
        world = obs.get("world", "")
        if world in ("gridnav", "multistep", "hazard"):
            return self._grid(obs, clause)
        if world == "causal":
            return self._causal(obs, clause)
        if world == "relations":
            return self._relations(obs, clause)
        return self.rng.choice(self.actions)

    def _grid(self, obs: dict[str, Any], clause: dict[str, str]) -> str:
        view = obs.get("view")
        target = clause.get("target")
        color = clause.get("color")
        if view:
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    cell = view[dy + 1][dx + 1]
                    if target and target in cell and (not color or color in cell):
                        if (dx, dy) == (0, 0):
                            if clause.get("goal") in ("pickup", "find"):
                                return "pickup"
                            return "move north"
                        # move one step toward the visible target
                        if abs(dx) >= abs(dy):
                            return "move east" if dx > 0 else "move west"
                        return "move south" if dy > 0 else "move north"
        moves = [a for a in self.actions if a.startswith("move")]
        return self.rng.choice(moves) if moves else self.rng.choice(self.actions)

    def _causal(self, obs: dict[str, Any], clause: dict[str, str]) -> str:
        target_color = clause.get("color")
        doors = [e for e in obs["entities"] if e["kind"] == "door"]
        target = next((d for d in doors if d["color"] == target_color), doors[0] if doors else None)
        if target and target["state"].get("open"):
            return "go to goal" if "go to goal" in self.actions else self.rng.choice(self.actions)
        presses = [a for a in self.actions if a.startswith("press")]
        return self.rng.choice(presses) if presses else self.rng.choice(self.actions)

    def _relations(self, obs: dict[str, Any], clause: dict[str, str]) -> str:
        ents = obs["entities"]
        target = None
        for e in ents:
            if e.get("shape") == clause.get("target") and (not clause.get("color") or e.get("color") == clause.get("color")):
                target = e
                break
        ref = None
        for e in ents:
            if e.get("shape") == clause.get("ref") and (not clause.get("refcolor") or e.get("color") == clause.get("refcolor")):
                ref = e
                break
        held = obs.get("inventory", [])
        if target and not held:
            return f"pick {target['id']}"
        if held and ref:
            return f"place {held[0]} {clause.get('rel', 'near')} {ref['id']}"
        return self.rng.choice(self.actions)

    def observe(self, obs: dict[str, Any], action: str, next_obs: dict[str, Any],
                reward: float, done: bool) -> None:
        pass

    def predict_success(self) -> float:
        return self.confidence

    def end_episode(self, success: bool) -> None:
        self.confidence = 0.7 if success else 0.3


class OriginAgent:
    name = "origin"

    def __init__(self, cfg: OriginConfig, parser: InstructionParser | None,
                 adapter: Adapter, action_space: list[str], world_name: str,
                 ablations: frozenset[str] | set[str] = frozenset(), seed: int = 0,
                 memory: MemoryManager | None = None,
                 wm: EnsembleWorldModel | None = None,
                 hyp: CausalHypotheses | None = None) -> None:
        self.cfg = cfg
        self.parser = parser
        self.adapter = adapter
        self.base_actions = list(action_space)
        self.world_name = world_name
        self.ablations = set(ablations)
        self.seed = seed
        self.rng = random.Random(seed)
        self.use_memory = "memory" not in self.ablations
        self.use_world_model = "world_model" not in self.ablations
        self.use_imagination = "imagination" not in self.ablations and self.use_world_model
        self.online = "online" not in self.ablations
        self.memory = memory if memory is not None else (MemoryManager(cfg.memory) if self.use_memory else None)
        self.wm = wm if wm is not None else (
            EnsembleWorldModel(adapter.input_dim, adapter.output_dim, cfg.world_model,
                               task=adapter.task, seed=seed) if self.use_world_model else None)
        self.hyp = hyp
        if world_name == "causal" and self.use_world_model and self.hyp is None:
            n_sw = sum(1 for a in self.base_actions if a.startswith("press"))
            self.hyp = CausalHypotheses(max(1, n_sw), 3)
        self.exec = ExecutiveWorkspace(cfg.budget, self.memory, self.ablations)
        self.planner = RolloutPlanner(cfg.planner.max_depth, cfg.planner.branching,
                                      cfg.planner.max_rollouts, cfg.planner.uncertainty_penalty)
        self.actions = list(action_space)
        # episode state
        self.pos = (0, 0)
        self.map: dict[tuple[int, int], str] = {}
        self.visited: set[tuple[int, int]] = {(0, 0)}
        self.target_pos: tuple[int, int] | None = None
        self.key_pos: tuple[int, int] | None = None
        self.door_pos: tuple[int, int] | None = None
        self.goal_pos: tuple[int, int] | None = None
        self.held: list[str] = []
        self.door_open = False
        self.key_found = False
        self.pressed: set[int] = set()
        self.last_plan: list[str] = []
        self.explore_target: tuple[int, int] | None = None
        self.episode_actions: list[str] = []
        self.confidence = 0.5
        self.parse_fallback = False
        self.parse_ok = True
        self.last_prediction: dict[str, Any] | None = None
        self.last_model_input: np.ndarray | None = None
        self._last_goal_label: str | None = None
        self.mode = "default"
        self._episode_started = False
        self.imagination_stats = {"calls": 0, "plans": 0, "overrides": 0}
        self.energy = 0
        self.max_energy = 1

    # ------------------------------------------------------------------
    # lifecycle
    # ------------------------------------------------------------------
    def reset(self, obs: dict[str, Any]) -> None:
        self.actions = list(obs.get("available_actions", self.base_actions))
        clauses = []
        self.parse_ok = True
        if self.parser is not None:
            clauses = self.parser.parse(obs["instruction"])
        if not clauses:
            clauses = keyword_parse(obs["instruction"])
            self.parse_fallback = True
            self.parse_ok = False
        self.exec.set_goals(clauses)
        self.pos = (0, 0)
        self.map = {}
        self.visited = {(0, 0)}
        self.target_pos = None
        self.key_pos = self.door_pos = self.goal_pos = None
        self.held = []
        self.door_open = False
        self.key_found = False
        self.pressed = set()
        self.last_plan = []
        self.explore_target = None
        self.episode_actions = []
        self.imagination_stats = {"calls": 0, "plans": 0, "overrides": 0}
        self.energy = 0
        self.max_energy = 1
        self.last_prediction = None
        self.last_model_input = None
        self._last_goal_label = None
        self._episode_started = True
        self.exec.spent = {"steps": 0, "rollouts": 0, "memory": 0, "updates": 0}
        self.confidence = 0.5
        if self.memory:
            sig = self._task_signature()
            skill = self.memory.procedural.best(sig)
            if skill and skill.steps:
                self.mode = skill.steps[0]
                if skill.attempts >= 2 and skill.success_rate < 0.5:
                    self.mode = "intervene" if self.mode != "intervene" else "default"
        self._update_map(obs)

    def _task_signature(self) -> str:
        goal = self.exec.goals[0].clause if self.exec.goals else {}
        return f"{self.world_name}:{goal.get('goal', 'reach')}:{goal.get('target', '')}"

    def predict_success(self) -> float:
        return float(self.confidence)

    def end_episode(self, success: bool) -> None:
        if self.memory:
            self.memory.procedural.record_attempt(self._task_signature(), [self.mode], success,
                                                  t=self.memory.clock)
            fb = {"kind": "episode_end", "success": success, "world": self.world_name,
                  "instruction_parse_ok": self.parse_ok}
            self.memory.record(fb, provenance={"source": "evaluator_feedback"}, outcome=1.0 if success else 0.0)
        self.exec.reflect({"feedback": "episode end"}, success,
                          extra={"world": self.world_name, "parse_ok": self.parse_ok})

    # ------------------------------------------------------------------
    # perception / memory helpers
    # ------------------------------------------------------------------
    def _update_map(self, obs: dict[str, Any]) -> None:
        view = obs.get("view")
        if not view:
            return
        if not self.use_memory:
            self.map = {}
        x0, y0 = self.pos
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                cell = view[dy + 1][dx + 1]
                coord = (x0 + dx, y0 + dy)
                if cell != "unknown":
                    self.map[coord] = cell
                if cell == "goal":
                    self.goal_pos = coord
                elif cell.startswith("key:"):
                    self.key_pos = coord
                elif cell.startswith("door:"):
                    if self.door_pos is None or _manhattan(coord, self.pos) <= _manhattan(self.door_pos, self.pos):
                        self.door_pos = coord
                        self.door_open = "open" in cell
        if self.use_memory:
            self.visited.add(self.pos)

    def _map_cells(self, kind: str, color: str | None = None) -> list[tuple[int, int]]:
        out = []
        for p, cell in self.map.items():
            if kind == "goal" and cell == "goal":
                out.append(p)
            elif cell.startswith(f"{kind}:"):
                if color is None or color in cell:
                    out.append(p)
        return out

    def _current_clause(self) -> dict[str, str]:
        g = self.exec.current()
        return g.clause if g else {}

    def _goal_satisfied(self, clause: dict[str, str], obs: dict[str, Any]) -> bool:
        goal = clause.get("goal", "reach")
        target = clause.get("target")
        color = clause.get("color")
        view = obs.get("view")
        center = view[1][1] if view else ""
        if goal in ("reach", "find"):
            if goal == "find":
                return bool(target) and (target in self.held or target in obs.get("inventory", []))
            if target == "goal":
                return center == "goal" or "reached the goal" in obs.get("feedback", "")
            if target and target in center and (not color or color in center):
                return True
            return False
        if goal == "pickup":
            if target and target in self.held:
                return True
            inv = obs.get("inventory", [])
            return any(target == i or (target and target in i) for i in inv) if target else bool(inv)
        if goal in ("open", "unlock"):
            doors = [e for e in obs.get("entities", []) if e["kind"] == "door"]
            if doors:
                tgt = [d for d in doors if not color or d["color"] == color]
                return any(d["state"].get("open") for d in tgt)
            if self.door_open and self.door_pos is not None:
                cell = self.map.get(self.door_pos, "")
                return "open" in cell and (not color or color in cell)
            return False
        if goal == "press":
            ents = [e for e in obs.get("entities", []) if e["kind"] in ("button", "switch")]
            tgt = [e for e in ents if not color or e["color"] == color]
            return any(e["state"].get("pressed") for e in tgt)
        if goal == "place":
            return self._relation_satisfied(clause, obs)
        return False

    def _relation_satisfied(self, clause: dict[str, str], obs: dict[str, Any]) -> bool:
        ents = obs.get("entities", [])
        tgt = next((e for e in ents if e.get("shape") == clause.get("target")
                    and (not clause.get("color") or e.get("color") == clause.get("color"))), None)
        ref = next((e for e in ents if e.get("shape") == clause.get("ref")
                    and (not clause.get("refcolor") or e.get("color") == clause.get("refcolor"))), None)
        if not tgt or not ref:
            return False
        rel = clause.get("rel", "near")
        if rel == "inside":
            return tgt["id"] in ref.get("contents", [])
        tp, rp = tgt.get("pos"), ref.get("pos")
        if not tp or not rp:
            return False
        if rel == "left":
            return tp[0] < rp[0]
        if rel == "right":
            return tp[0] > rp[0]
        return abs(tp[0] - rp[0]) + abs(tp[1] - rp[1]) <= 1

    # ------------------------------------------------------------------
    # main act
    # ------------------------------------------------------------------
    def act(self, obs: dict[str, Any]) -> str:
        self.actions = list(obs.get("available_actions", self.base_actions))
        if "energy" in obs:
            self.energy = int(obs["energy"])
            self.max_energy = int(obs.get("max_energy", self.max_energy))
        self.exec.update_attention(obs)
        self._update_map(obs)
        # advance completed goals
        for _ in range(4):
            clause = self._current_clause()
            if clause and self._goal_satisfied(clause, obs):
                self.exec.complete_current()
            else:
                break
        clause = self._current_clause()
        label = "|".join(f"{k}={v}" for k, v in sorted(clause.items()))
        if label != self._last_goal_label:
            self._last_goal_label = label
            self.target_pos = None
        if self.world_name in ("gridnav", "multistep", "hazard"):
            action = self._act_grid(obs, clause)
        elif self.world_name == "causal":
            action = self._act_causal(obs, clause)
        elif self.world_name == "relations":
            action = self._act_relations(obs, clause)
        else:
            action = self.rng.choice(self.actions)
        if action not in self.actions:
            action = self.actions[0]
        self.exec.note_action(action)
        self.episode_actions.append(action)
        self._update_confidence(obs, clause)
        return action

    def _update_confidence(self, obs: dict[str, Any], clause: dict[str, str]) -> None:
        uncertainty = 0.0
        evidence = 0.5
        if self.wm is not None and self.last_model_input is not None:
            _, var = self.wm.predict(self.last_model_input)
            uncertainty = float(np.mean(var))
        if self.world_name in ("gridnav", "multistep", "hazard"):
            evidence = 0.9 if self.target_pos is not None or self.key_pos is not None else 0.35
            path_len = 0
            if self.target_pos:
                path_len = abs(self.target_pos[0] - self.pos[0]) + abs(self.target_pos[1] - self.pos[1])
            self.confidence = self.exec.estimate_confidence(evidence, uncertainty, path_len)
        elif self.world_name == "causal":
            target = self._clause_door(obs, clause)
            if target is not None and self.hyp is not None:
                idx = int(target["id"][1:])
                p = max((self.hyp.prob(s, idx) for s in range(self.hyp.n_switches)), default=0.2)
                required = target.get("state", {}).get("required", 1)
                charge = target.get("state", {}).get("charge", 0)
                evidence = min(0.95, p * (1 + charge) / max(1, required))
            else:
                evidence = 0.3
            self.confidence = self.exec.estimate_confidence(evidence, uncertainty)
        elif self.world_name == "relations":
            ents = obs.get("entities", [])
            found = any(e.get("shape") == clause.get("target") for e in ents) and any(
                e.get("shape") == clause.get("ref") for e in ents)
            self.confidence = self.exec.estimate_confidence(0.9 if found else 0.4, uncertainty)

    # ------------------------------------------------------------------
    # grid policy
    # ------------------------------------------------------------------
    def _act_grid(self, obs: dict[str, Any], clause: dict[str, str]) -> str:
        goal = clause.get("goal", "reach")
        target = clause.get("target")
        color = clause.get("color")
        view = obs["view"]
        center = view[1][1]
        # immediate object interactions
        if goal in ("pickup", "find") and target and target in center:
            return "pickup"
        if goal == "press" and target in ("button", "switch") and target in center:
            return "press"
        if goal in ("open", "unlock"):
            if self.door_pos is None:
                return self._explore_grid(obs)
            if _manhattan(self.pos, self.door_pos) <= 1:
                return "open"
            path = self._plan_path(self.pos, self.door_pos, avoid_lava=True)
            if path:
                return path[0]
            return self._explore_grid(obs)
        # update known object positions from the current view
        if target == "goal":
            pos = self._map_cells("goal")
        elif target:
            pos = self._map_cells(target, color)
        else:
            pos = []
        if pos:
            self.target_pos = min(pos, key=lambda p: _manhattan(p, self.pos))
        elif not self.use_memory:
            self.target_pos = None
        if goal == "reach" and target == "goal" and self.door_pos and not self.door_open:
            self.target_pos = self.door_pos
        # path following
        if self.target_pos is not None:
            path = self._plan_path(self.pos, self.target_pos, avoid_lava=True)
            if path:
                action = path[0]
                if self.use_imagination and self.wm is not None and self.wm.updates >= 2:
                    imagined = self._imagine_grid(obs, target, color)
                    if imagined is not None:
                        if imagined != action:
                            self.imagination_stats["overrides"] += 1
                        action = imagined
                return action
        return self._explore_grid(obs)

    def _explore_grid(self, obs: dict[str, Any]) -> str:
        moves = [a for a in self.actions if a.startswith("move")]
        if not moves:
            return self.rng.choice(self.actions)
        action: str | None = None
        if self.use_memory:
            frontier = self._nearest_frontier()
            if frontier:
                path = self._plan_path(self.pos, frontier, avoid_lava=True)
                if path:
                    action = path[0]
                else:
                    self.explore_target = None
        if action is None:
            # learned model vetoes obviously bad moves
            best = None
            for a in moves:
                score = self.rng.random() * 0.1
                if self.use_world_model and self.wm is not None:
                    pred, unc = self.wm.predict(self.adapter.encode(obs, a))
                    dec = self.adapter.decode(pred)
                    score += -2.0 * dec.get("blocked", 0.0)
                    if dec.get("center") == "lava":
                        score -= 3.0
                    score -= 0.5 * float(np.mean(unc))
                if best is None or score > best[0]:
                    best = (score, a)
            action = best[1] if best else self.rng.choice(moves)
        if (self.world_name == "hazard" and self.use_imagination and self.wm is not None
                and self.wm.updates >= 1 and self.exec.can_spend("rollouts", 8)):
            imagined = self._imagine_grid(obs, None, None, explore=True)
            if imagined is not None:
                action = imagined
        return action

    def _nearest_frontier(self) -> tuple[int, int] | None:
        if not self.map:
            return None
        frontiers: set[tuple[int, int]] = set()
        for (x, y), cell in self.map.items():
            if cell in ("wall", "lava") or (cell.startswith("door") and "locked" in cell):
                continue
            for dx, dy in _MOVES.values():
                n = (x + dx, y + dy)
                if n not in self.map:
                    frontiers.add(n)
        if not frontiers:
            return None
        if self.explore_target in frontiers:
            return self.explore_target
        def score(p: tuple[int, int]) -> float:
            unknown = sum(1 for dx, dy in _MOVES.values() if (p[0] + dx, p[1] + dy) not in self.map)
            if self.world_name == "hazard":
                # Commit to informative, distant frontiers so exploration does
                # not oscillate between adjacent unknown cells.
                return 2.0 * unknown + 0.2 * _manhattan(p, self.pos)
            return unknown - 0.15 * _manhattan(p, self.pos)
        self.explore_target = max(frontiers, key=score)
        return self.explore_target

    def _plan_path(self, start: tuple[int, int], goal: tuple[int, int],
                   avoid_lava: bool = True, max_expand: int = 6) -> list[str]:
        if start == goal:
            return []
        xs = [p[0] for p in self.map] + [start[0], goal[0]]
        ys = [p[1] for p in self.map] + [start[1], goal[1]]
        lo_x, hi_x = min(xs) - max_expand, max(xs) + max_expand
        lo_y, hi_y = min(ys) - max_expand, max(ys) + max_expand
        dirs = {"move north": (0, -1), "move south": (0, 1), "move east": (1, 0), "move west": (-1, 0)}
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
            for action, (dx, dy) in dirs.items():
                n = (node[0] + dx, node[1] + dy)
                if not (lo_x <= n[0] <= hi_x and lo_y <= n[1] <= hi_y):
                    continue
                cell = self.map.get(n)
                if cell is None:
                    step = 2.5
                elif cell == "wall":
                    continue
                elif cell == "lava" and avoid_lava:
                    continue
                elif cell.startswith("door") and "locked" in cell and n != goal:
                    continue
                elif cell.startswith("door") and "locked" in cell and n == goal:
                    step = 1.0
                else:
                    step = 1.0
                nd = cost + step
                if nd < dist.get(n, 1e9):
                    dist[n] = nd
                    prev[n] = (node, action)
                    heapq.heappush(pq, (nd, n))
        return []

    def _imagine_grid(self, obs: dict[str, Any], target: str | None, color: str | None,
                      explore: bool = False) -> str | None:
        if not self.exec.can_spend("rollouts", 8):
            return None
        target_rel = None
        if self.target_pos is not None and not explore:
            target_rel = (self.target_pos[0] - self.pos[0], self.target_pos[1] - self.pos[1])

        def dynamics(state: dict[str, Any], action: str) -> tuple[dict[str, Any], float, dict[str, Any]]:
            pred, unc = self.wm.predict(self.adapter.encode(
                {"view": state["view"], "inventory": obs.get("inventory", []),
                 "energy": state["energy"], "max_energy": self.max_energy}, action))
            dec = self.adapter.decode(pred)
            view = _shift_view(state["view"], action)
            pos = state["pos"]
            if dec["blocked"] < 0.5:
                dx, dy = _MOVES[action]
                pos = (pos[0] + dx, pos[1] + dy)
            trel = state["target_rel"]
            if trel is not None:
                trel = (trel[0] - (pos[0] - state["pos"][0]), trel[1] - (pos[1] - state["pos"][1]))
            energy = int(round(dec.get("energy", state["energy"])))
            ns = {"view": view, "pos": pos, "target_rel": trel,
                  "visited": state["visited"] | {pos}, "energy": energy}
            return ns, float(np.mean(unc)), {"decoded": dec, "new": pos not in state["visited"],
                                             "energy_loss": state["energy"] - energy}

        def reward(state: dict[str, Any], info: dict[str, Any]) -> float:
            dec = info["decoded"]
            r = 0.0
            if dec["center"] == "lava":
                r -= 3.0
            if dec["center"] == "slime":
                r -= self.cfg.planner.hazard_penalty
            if dec["blocked"] > 0.5:
                r -= 1.5
            if info.get("energy_loss", 0) > 0:
                r -= self.cfg.planner.energy_penalty * float(info["energy_loss"])
            if state["target_rel"] == (0, 0):
                r += 3.0
            if info.get("new"):
                r += 0.3 if explore else 0.2
            return r

        def actions(state: dict[str, Any]) -> list[str]:
            return [a for a in self.actions if a.startswith("move")]

        state = {"view": obs["view"], "pos": self.pos, "target_rel": target_rel,
                 "visited": frozenset(self.visited), "energy": self.energy}
        plan = self.planner.plan(state, dynamics, reward, actions)
        self.last_plan = plan.actions
        self.exec.spend("rollouts", self.planner.rollouts_used)
        self.imagination_stats["calls"] += 1
        if plan.actions:
            self.imagination_stats["plans"] += 1
        if plan.actions and (explore or plan.score > self.cfg.planner.score_threshold):
            return plan.actions[0]
        return None

    # ------------------------------------------------------------------
    # causal policy
    # ------------------------------------------------------------------
    def _clause_door(self, obs: dict[str, Any], clause: dict[str, str]) -> dict[str, Any] | None:
        color = clause.get("color")
        doors = [e for e in obs.get("entities", []) if e["kind"] == "door"]
        if not doors:
            return None
        target = next((d for d in doors if d["color"] == color), None)
        return target or doors[0]

    def _act_causal(self, obs: dict[str, Any], clause: dict[str, str]) -> str:
        target = self._clause_door(obs, clause)
        if target is None:
            return self.rng.choice(self.actions)
        if target["state"].get("open"):
            return "go to goal" if "go to goal" in self.actions else self.rng.choice(self.actions)
        tidx = int(target["id"][1:])
        required = int(target["state"].get("required", 1))
        charge = int(target["state"].get("charge", 0))
        presses = [a for a in self.actions if a.startswith("press")]
        if not presses:
            return self.rng.choice(self.actions)
        scored: list[tuple[float, str, int]] = []
        can_imagine = self.use_imagination and self.exec.can_spend("rollouts", len(presses))
        for a in presses:
            sid = int(a.split()[1][1:])
            if self.hyp is not None:
                p = self.hyp.prob(sid, tidx)
                ent = float(np.mean([self.hyp.entropy(sid, d) for d in range(self.hyp.n_doors)]))
                if sid in self.pressed:
                    p_eff = 0.0
                else:
                    p_eff = p
                imagined = self._imagine_causal(target, sid) if can_imagine else charge + p_eff
                score = 2.0 * (imagined >= required) + p_eff - 0.1 * ent
                if self.mode == "intervene" and not self.use_imagination:
                    score = ent - 0.2 * p_eff
                scored.append((score, a, sid))
            else:
                # no world model: rely on memory facts if available
                conf = 0.0
                if self.memory:
                    facts = self.memory.semantic.query(subject=f"s{sid}", relation="increases")
                    conf = max([f.confidence for f in facts if f.obj == f"d{tidx}"] or [0.0])
                score = conf + (0.2 if sid not in self.pressed else 0.0)
                scored.append((score, a, sid))
        scored.sort(reverse=True)
        if self.mode == "intervene" and self.hyp is not None:
            fresh = [s for s in scored if s[2] not in self.pressed]
            if fresh:
                scored = fresh
        return scored[0][1]

    def _imagine_causal(self, target: dict[str, Any], sid: int) -> int:
        required = int(target["state"].get("required", 1))
        charge = int(target["state"].get("charge", 0))
        if self.hyp is None:
            return charge
        tidx = int(target["id"][1:])
        best = charge
        self.exec.spend("rollouts", 1)
        p1 = self.hyp.prob(sid, tidx)
        if sid not in self.pressed and p1 >= 0.5:
            best = min(required, charge + 1)
        # second step: another switch that may complete the door
        if best < required:
            for s2 in range(self.hyp.n_switches):
                if s2 == sid or s2 in self.pressed:
                    continue
                if self.hyp.prob(s2, tidx) >= 0.5:
                    best = min(required, best + 1)
                    break
        return best

    # ------------------------------------------------------------------
    # relations policy
    # ------------------------------------------------------------------
    def _act_relations(self, obs: dict[str, Any], clause: dict[str, str]) -> str:
        ents = obs.get("entities", [])
        target = next((e for e in ents if e.get("shape") == clause.get("target")
                       and (not clause.get("color") or e.get("color") == clause.get("color"))), None)
        ref = next((e for e in ents if e.get("shape") == clause.get("ref")
                    and (not clause.get("refcolor") or e.get("color") == clause.get("refcolor"))), None)
        if target is None or ref is None:
            return self.rng.choice(self.actions)
        held = obs.get("inventory", [])
        if not held:
            return f"pick {target['id']}"
        rel = clause.get("rel", "near")
        action = f"place {held[0]} {rel} {ref['id']}"
        if action not in self.actions:
            candidates = [a for a in self.actions if a.startswith(f"place {held[0]} {rel}")]
            return candidates[0] if candidates else self.rng.choice(self.actions)
        if self.use_imagination and self.wm is not None and self.wm.updates >= 2:
            pred, unc = self.wm.predict(self.adapter.encode(obs, action))
            dec = self.adapter.decode(pred)
            if dec["success"] < 0.3:
                alts = [a for a in self.actions if a.startswith(f"place {held[0]}") and a != action]
                scored = []
                for a in alts:
                    p, u = self.wm.predict(self.adapter.encode(obs, a))
                    d = self.adapter.decode(p)
                    scored.append((d["success"] - 0.2 * float(np.mean(u)), a))
                if scored:
                    scored.sort(reverse=True)
                    if scored[0][0] > dec["success"]:
                        return scored[0][1]
        return action

    # ------------------------------------------------------------------
    # observe / learn
    # ------------------------------------------------------------------
    def observe(self, obs: dict[str, Any], action: str, next_obs: dict[str, Any],
                reward: float, done: bool) -> None:
        # path integration
        if self.world_name in ("gridnav", "multistep", "hazard"):
            fb = next_obs.get("feedback", "")
            if fb.startswith("moved"):
                dx, dy = _MOVES.get(action, (0, 0))
                self.pos = (self.pos[0] + dx, self.pos[1] + dy)
                self.visited.add(self.pos)
            elif fb.startswith("blocked"):
                self.explore_target = None
            self._update_map(next_obs)
            if "picked up" in fb:
                self.held = list(next_obs.get("inventory", []))
                if "key" in fb:
                    self.key_found = True
            if "opened" in fb:
                self.door_open = True
        # world model learning
        if self.wm is not None:
            x = self.adapter.encode(obs, action)
            y = self.adapter.target(obs, action, next_obs)
            self.last_model_input = x
            pred, unc = self.wm.predict(x)
            actual = float(np.mean(y))
            predicted = float(np.mean(pred))
            self.exec.record_prediction(predicted, actual, float(np.mean(unc)))
            self.last_prediction = self.adapter.decode(pred)
            if self.online and self.exec.can_spend("updates"):
                self.wm.observe(x, y)
                if len(self.wm.buffer) >= 2:
                    self.wm.update()
                    self.exec.spend("updates")
        # causal hypothesis update
        if self.world_name == "causal" and action.startswith("press "):
            sid = int(action.split()[1][1:])
            before = _door_charges(obs)
            after = _door_charges(next_obs)
            required = _door_required(next_obs)
            if self.hyp is not None and self.online:
                self.hyp.observe(sid, before, after, required)
            if self.memory:
                for d in range(len(before)):
                    if after[d] > before[d]:
                        self.memory.semantic.observe(f"s{sid}", "increases", f"d{d}",
                                                     t=self.memory.clock, provenance="intervention")
            self.pressed.add(sid)
        # episodic record
        if self.memory and self.exec.can_spend("memory", 0):
            summary = {
                "world": self.world_name,
                "instruction": obs.get("instruction", ""),
                "action": action,
                "feedback": next_obs.get("feedback", ""),
                "goal": self._current_clause(),
                "observed_fact": self._observed_fact(obs, action, next_obs),
            }
            self.memory.record(summary, provenance={"source": "agent", "t": self.memory.clock},
                               outcome=float(reward))
        if done:
            pass

    def _observed_fact(self, obs: dict[str, Any], action: str, next_obs: dict[str, Any]) -> dict[str, str] | None:
        if self.world_name == "causal" and action.startswith("press "):
            sid = action.split()[1]
            before = _door_charges(obs)
            after = _door_charges(next_obs)
            for d in range(len(before)):
                if after[d] > before[d]:
                    return {"subject": sid, "relation": "opens", "object": f"d{d}"}
        for e in next_obs.get("entities", []):
            if e.get("kind") == "door" and e.get("state", {}).get("open"):
                return {"subject": e["color"], "relation": "door_open", "object": e["id"]}
        return None

    # ------------------------------------------------------------------
    # persistence
    # ------------------------------------------------------------------
    def state_dict(self) -> dict[str, Any]:
        return {
            "seed": self.seed, "world": self.world_name, "ablations": sorted(self.ablations),
            "mode": self.mode, "rng_state": self.rng.getstate(),
            "hyp": self.hyp.to_dict() if self.hyp else None,
            "wm": self.wm.state_dict() if self.wm else None,
        }

    def save(self, directory: str | Path) -> None:
        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        meta = {"seed": self.seed, "world": self.world_name, "ablations": sorted(self.ablations),
                "mode": self.mode, "pressed": sorted(self.pressed)}
        save_json(d / "agent_meta.json", meta)
        if self.memory:
            self.memory.save(d / "memory.json")
        if self.wm:
            self.wm.save(d / "world_model.pt")
        if self.hyp:
            save_json(d / "hypotheses.json", self.hyp.to_dict())

    def load(self, directory: str | Path) -> None:
        d = Path(directory)
        meta = load_json(d / "agent_meta.json")
        self.mode = meta.get("mode", self.mode)
        self.pressed = set(meta.get("pressed", []))
        if self.memory and (d / "memory.json").exists():
            self.memory = MemoryManager.load(self.cfg.memory, d / "memory.json")
        if self.wm and (d / "world_model.pt").exists():
            self.wm = EnsembleWorldModel.load(d / "world_model.pt", self.cfg.world_model, seed=self.seed)
        if self.hyp and (d / "hypotheses.json").exists():
            self.hyp = CausalHypotheses.from_dict(load_json(d / "hypotheses.json"))


def _manhattan(a: tuple[int, int], b: tuple[int, int]) -> int:
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def _shift_view(view: list[list[str]], action: str) -> list[list[str]]:
    if action == "move north":
        return [["unknown"] * 3, list(view[0]), list(view[1])]
    if action == "move south":
        return [list(view[1]), list(view[2]), ["unknown"] * 3]
    if action == "move east":
        return [[row[1], row[2], "unknown"] for row in view]
    if action == "move west":
        return [["unknown", row[0], row[1]] for row in view]
    return [list(r) for r in view]


def _door_charges(obs: dict[str, Any]) -> np.ndarray:
    doors = sorted([e for e in obs.get("entities", []) if e["kind"] == "door"], key=lambda e: int(e["id"][1:]))
    return np.array([int(d.get("state", {}).get("charge", 0)) for d in doors], dtype=np.float32)


def _door_required(obs: dict[str, Any]) -> np.ndarray:
    doors = sorted([e for e in obs.get("entities", []) if e["kind"] == "door"], key=lambda e: int(e["id"][1:]))
    return np.array([int(d.get("state", {}).get("required", 1)) for d in doors], dtype=np.float32)
