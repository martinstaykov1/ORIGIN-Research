"""Procedurally generated, partially observable worlds with language instructions.

Four families are provided: navigation (gridnav), object relations, causal rules
and multi-step tasks (multistep).  Layouts, objects and hidden rules are
randomized per seed.  The agent only receives observations; success is computed
by the world and read by the evaluator.

Adapters convert (observation, action) into vectors for the learned world model
and are pure functions of public observations - they hold no world state and
never see hidden variables.
"""
from __future__ import annotations

import random
from collections import deque
from dataclasses import dataclass, field
from typing import Any

import numpy as np

COLORS = ["red", "blue", "green", "yellow", "purple", "orange"]
SHAPES = ["cube", "sphere", "pyramid", "cylinder", "triangle"]


def _one_hot(idx: int, n: int) -> np.ndarray:
    v = np.zeros(n, dtype=np.float32)
    if 0 <= idx < n:
        v[idx] = 1.0
    return v


@dataclass
class Entity:
    id: str
    kind: str
    color: str | None = None
    shape: str | None = None
    pos: tuple[int, int] | None = None
    state: dict[str, Any] = field(default_factory=dict)
    contents: list[str] = field(default_factory=list)

    def public(self, visible: bool = True) -> dict[str, Any]:
        return {
            "id": self.id, "kind": self.kind, "color": self.color,
            "shape": self.shape, "state": dict(self.state),
            "contents": list(self.contents), "visible": visible,
        }


class World:
    name = "base"
    family = "base"
    action_space: list[str] = []

    def __init__(self, seed: int) -> None:
        self.seed = seed
        self.rng = random.Random(seed)
        self.t = 0
        self.done = False
        self.success_flag = False
        self.instruction_text = ""
        self.instruction_clauses: list[dict[str, str]] = []

    # -- interface ----------------------------------------------------
    def reset(self) -> dict[str, Any]:
        raise NotImplementedError

    def step(self, action: str) -> tuple[dict[str, Any], float, bool, dict[str, Any]]:
        raise NotImplementedError

    def observation(self) -> dict[str, Any]:
        raise NotImplementedError

    def adapter(self) -> "Adapter":
        raise NotImplementedError

    def success(self) -> bool:
        return self.success_flag

    def public_spec(self) -> dict[str, Any]:
        return {"world": self.name, "family": self.family,
                "action_space": list(self.action_space),
                "instruction": self.instruction_text}

    def _finish(self, success: bool) -> None:
        self.done = True
        self.success_flag = success


class Adapter:
    """Pure observation->vector encoder for the learned world model."""

    name = "base"
    input_dim = 1
    output_dim = 1
    task = "regression"

    def encode(self, obs: dict[str, Any], action: str) -> np.ndarray:
        raise NotImplementedError

    def target(self, obs: dict[str, Any], action: str, next_obs: dict[str, Any]) -> np.ndarray:
        raise NotImplementedError

    def decode(self, pred: np.ndarray) -> dict[str, Any]:
        raise NotImplementedError


# ---------------------------------------------------------------------------
# Grid navigation / multi-step
# ---------------------------------------------------------------------------

_GRID_CODES = ["empty", "wall", "lava", "item", "door_locked", "door_open",
               "button", "button_pressed", "goal", "agent_empty"]
_GRID_CODE_IDX = {c: i for i, c in enumerate(_GRID_CODES)}
_GRID_ACTIONS = ["move north", "move south", "move east", "move west", "pickup", "open", "press"]
_MOVES = {"move north": (0, -1), "move south": (0, 1), "move east": (1, 0), "move west": (-1, 0)}


def _grid_cell_code(cell: dict[str, Any], center: bool = False) -> str:
    t = cell.get("type", "empty")
    if t == "wall":
        return "wall"
    if t == "lava":
        return "lava"
    if t == "slime":
        return "slime"
    if t == "goal":
        return "goal"
    obj: Entity | None = cell.get("entity")
    if obj is None:
        return "agent_empty" if center else "empty"
    if obj.kind == "door":
        return f"door:{obj.color}:{'open' if obj.state.get('open') else 'locked'}"
    if obj.kind == "button":
        return f"button:{obj.color}:{'pressed' if obj.state.get('pressed') else 'idle'}"
    if obj.kind == "goal":
        return "goal"
    return f"{obj.kind}:{obj.color}"


class GridWorld(World):
    name = "gridnav"
    family = "gridnav"

    def __init__(self, seed: int, task: str = "nav", size: int = 7,
                 rule_change: bool = False) -> None:
        super().__init__(seed)
        self.task = task
        self.size = size
        self.rule_change = rule_change
        self._build()

    def _build(self) -> None:
        rng = self.rng
        for _attempt in range(100):
            self.grid: dict[tuple[int, int], dict[str, Any]] = {
                (x, y): {"type": "empty"} for x in range(self.size) for y in range(self.size)
            }
            self.entities: dict[str, Entity] = {}
            cells = list(self.grid)
            rng.shuffle(cells)
            walls = cells[:9]
            for c in walls:
                self.grid[c] = {"type": "wall"}
            free = [c for c in cells if self.grid[c]["type"] == "empty"]
            self.agent_pos = free.pop()
            if self.task == "nav":
                lava_cells = free[:3]
                for c in lava_cells:
                    self.grid[c] = {"type": "lava"}
                free = free[3:]
                color = rng.choice(COLORS)
                kind = rng.choice(["gem", "key", "sphere"])
                target = Entity(id="target", kind=kind, color=color, pos=free.pop())
                self.entities["target"] = target
                self.grid[target.pos]["entity"] = target
                # a distractor of the same kind, different color
                other = rng.choice([c for c in COLORS if c != color])
                dist = Entity(id="distractor", kind=kind, color=other, pos=free.pop())
                self.entities["distractor"] = dist
                self.grid[dist.pos]["entity"] = dist
                self._set_instruction(
                    f"reach the {color} {kind} without stepping on the lava",
                    [{"goal": "reach", "target": kind, "color": color, "avoid": "lava"}],
                )
            else:
                free = [c for c in free if self.grid[c]["type"] == "empty"]
                rng.shuffle(free)
                key_color = rng.choice(COLORS)
                door_color = rng.choice([c for c in COLORS if c != key_color])
                btn_color = rng.choice([c for c in COLORS if c not in (key_color, door_color)])
                self.key = Entity(id="key", kind="key", color=key_color, pos=free.pop())
                self.door = Entity(id="door", kind="door", color=door_color, pos=free.pop(),
                                   state={"open": False})
                self.button = Entity(id="button", kind="button", color=btn_color, pos=free.pop(),
                                     state={"pressed": False})
                self.goal = Entity(id="goal", kind="goal", color=None, pos=free.pop())
                for e in (self.key, self.door, self.button, self.goal):
                    self.entities[e.id] = e
                    self.grid[e.pos]["entity"] = e
                self.grid[self.goal.pos]["type"] = "goal"
                self._set_instruction(
                    f"find the {key_color} key then open the {door_color} door then reach the goal",
                    [{"goal": "find", "target": "key", "color": key_color},
                     {"goal": "open", "target": "door", "color": door_color},
                     {"goal": "reach", "target": "goal"}],
                )
            if self.task == "nav":
                ok = self._reachable(self.agent_pos, self.entities["target"].pos)
            else:
                reach = self._reachable_set(self.agent_pos)
                ok = (self.key.pos in reach and self.door.pos in reach and self.goal.pos in reach)
            if ok:
                break
        self.inventory: list[str] = []
        self.last_feedback = "you enter the world"
        self.goal_reached = False

    def _set_instruction(self, text: str, clauses: list[dict[str, str]]) -> None:
        self.instruction_text = text
        self.instruction_clauses = clauses

    def _reachable(self, start: tuple[int, int], goal: tuple[int, int]) -> bool:
        return goal in self._reachable_set(start)

    def _reachable_set(self, start: tuple[int, int]) -> set[tuple[int, int]]:
        q = deque([start])
        seen = {start}
        while q:
            x, y = q.popleft()
            for dx, dy in _MOVES.values():
                n = (x + dx, y + dy)
                if n in self.grid and n not in seen and self.grid[n]["type"] != "wall":
                    seen.add(n)
                    q.append(n)
        return seen

    def reset(self) -> dict[str, Any]:
        self.t = 0
        self.done = False
        self.success_flag = False
        return self.observation()

    def _view(self) -> list[list[str]]:
        x0, y0 = self.agent_pos
        view = []
        for dy in (-1, 0, 1):
            row = []
            for dx in (-1, 0, 1):
                x, y = x0 + dx, y0 + dy
                if (x, y) not in self.grid:
                    row.append("wall")
                else:
                    row.append(_grid_cell_code(self.grid[(x, y)], center=(dx == 0 and dy == 0)))
            view.append(row)
        return view

    def observation(self) -> dict[str, Any]:
        view = self._view()
        visible_entities = []
        for e in self.entities.values():
            if e.pos is None:
                continue
            if abs(e.pos[0] - self.agent_pos[0]) <= 1 and abs(e.pos[1] - self.agent_pos[1]) <= 1:
                visible_entities.append(e.public(True))
        return {
            "world": self.name,
            "instruction": self.instruction_text,
            "view": view,
            "entities": visible_entities,
            "inventory": list(self.inventory),
            "last_action": None,
            "feedback": self.last_feedback,
            "available_actions": list(self.action_space),
            "t": self.t,
        }

    @property
    def action_space(self) -> list[str]:
        if self.task == "nav":
            return ["move north", "move south", "move east", "move west", "pickup"]
        return list(_GRID_ACTIONS)

    def step(self, action: str) -> tuple[dict[str, Any], float, bool, dict[str, Any]]:
        if self.done:
            return self.observation(), 0.0, True, {"success": self.success_flag}
        self.t += 1
        reward = 0.0
        feedback = ""
        x, y = self.agent_pos
        if action in _MOVES:
            dx, dy = _MOVES[action]
            nx, ny = x + dx, y + dy
            if (nx, ny) not in self.grid or self.grid[(nx, ny)]["type"] == "wall":
                feedback = "blocked by a wall"
            else:
                cell = self.grid[(nx, ny)]
                ent = cell.get("entity")
                if ent and ent.kind == "door" and not ent.state.get("open"):
                    feedback = "the door is locked"
                elif cell["type"] == "lava":
                    feedback = "you stepped into lava"
                    reward = -1.0
                    self.last_feedback = feedback
                    self._finish(False)
                    return self.observation(), reward, True, {"success": False, "lava": True}
                else:
                    self.agent_pos = (nx, ny)
                    feedback = f"moved {action.split()[-1]}"
                    if ent and ent.kind == "goal":
                        self.goal_reached = True
                        feedback += " and reached the goal"
        elif action == "pickup":
            cell = self.grid[self.agent_pos]
            ent = cell.get("entity")
            if ent and ent.kind in ("key", "gem", "sphere") and ent.id not in self.inventory:
                self.inventory.append(ent.id)
                cell.pop("entity", None)
                feedback = f"picked up the {ent.color} {ent.kind}"
            else:
                feedback = "nothing to pick up here"
        elif action == "open":
            opened = False
            for dx, dy in _MOVES.values():
                n = (x + dx, y + dy)
                ent = self.grid.get(n, {}).get("entity") if n in self.grid else None
                if ent and ent.kind == "door" and not ent.state.get("open"):
                    if "key" in self.inventory:
                        ent.state["open"] = True
                        opened = True
                        feedback = f"unlocked and opened the {ent.color} door"
                    else:
                        feedback = "the door needs a key"
            if not opened and not feedback:
                feedback = "no door to open"
        elif action == "press":
            cell = self.grid[self.agent_pos]
            ent = cell.get("entity")
            if ent and ent.kind == "button":
                ent.state["pressed"] = True
                self.door.state["open"] = True
                feedback = f"pressed the {ent.color} button and the door opened"
            else:
                feedback = "no button here"
        else:
            feedback = "unknown action"

        if self.task == "nav":
            target = self.entities["target"]
            if target.pos == self.agent_pos or target.id in self.inventory:
                self._finish(True)
                reward = 1.0
                feedback += "; reached the target"
        else:
            key_found = "key" in self.inventory
            door_open = self.door.state.get("open", False)
            if key_found and door_open and self.goal_reached:
                self._finish(True)
                reward = 1.0
                feedback += "; task complete"
        self.last_feedback = feedback
        return self.observation(), reward, self.done, {"success": self.success_flag}

    def adapter(self) -> "GridAdapter":
        return GridAdapter(self.action_space)


class MultistepWorld(GridWorld):
    name = "multistep"
    family = "multistep"

    def __init__(self, seed: int, rule_change: bool = False) -> None:
        super().__init__(seed, task="multistep", rule_change=rule_change)


class HazardWorld(MultistepWorld):
    """Delayed-hazard task: slime is visible, but its future energy cost is not.

    The agent must imagine the consequence of walking through slime (energy
    depletion) rather than reacting to an immediately observable failure.
    """
    name = "hazard"
    family = "hazard"

    def __init__(self, seed: int, slime_count: int = 4, max_energy: int = 6) -> None:
        self.slime_count = slime_count
        self.max_energy = max_energy
        super().__init__(seed)
        self._place_slime()
        self.energy = self.max_energy
        self.energy_spent = 0

    def _segment(self, start: tuple[int, int], goal: tuple[int, int]) -> list[tuple[int, int]]:
        q = deque([start])
        prev: dict[tuple[int, int], tuple[int, int] | None] = {start: None}
        while q:
            cur = q.popleft()
            if cur == goal:
                path = []
                while cur is not None:
                    path.append(cur)
                    cur = prev[cur]
                return list(reversed(path))
            for dx, dy in _MOVES.values():
                n = (cur[0] + dx, cur[1] + dy)
                if n in self.grid and n not in prev and self.grid[n]["type"] not in ("wall", "lava"):
                    prev[n] = cur
                    q.append(n)
        return []

    def _place_slime(self) -> None:
        if self.task == "nav":
            segments = [self._segment(self.agent_pos, self.entities["target"].pos)]
        else:
            segments = [
                self._segment(self.agent_pos, self.key.pos),
                self._segment(self.key.pos, self.door.pos),
                self._segment(self.door.pos, self.goal.pos),
            ]
        candidates: list[tuple[int, int]] = []
        for seg in segments:
            for c in seg[1:-1]:
                if self.grid[c]["type"] == "empty" and "entity" not in self.grid[c] and c not in candidates:
                    candidates.append(c)
        self.rng.shuffle(candidates)
        chosen = candidates[: self.slime_count]
        for c in chosen:
            self.grid[c] = {"type": "slime"}
        self.slime_cells = set(chosen)

    def reset(self) -> dict[str, Any]:
        obs = super().reset()
        self.energy = self.max_energy
        self.energy_spent = 0
        return self.observation()

    def observation(self) -> dict[str, Any]:
        obs = super().observation()
        obs["energy"] = self.energy
        obs["max_energy"] = self.max_energy
        return obs

    def step(self, action: str) -> tuple[dict[str, Any], float, bool, dict[str, Any]]:
        obs, reward, done, info = super().step(action)
        if not done:
            cost = 3 if self.grid[self.agent_pos]["type"] == "slime" else 0
            if cost:
                self.energy = max(0, self.energy - cost)
                self.energy_spent += cost
        obs = self.observation()
        info = dict(info)
        info["energy"] = self.energy
        info["energy_spent"] = self.energy_spent
        return obs, reward, done, info

    def adapter(self) -> "HazardAdapter":
        return HazardAdapter(self.action_space, self.max_energy)


class HazardNavWorld(HazardWorld):
    """Navigation with a delayed energy hazard (`gridnav_v2`)."""
    name = "gridnav_v2"
    family = "hazard"

    def __init__(self, seed: int, slime_count: int = 5, max_energy: int = 6) -> None:
        self.slime_count = slime_count
        self.max_energy = max_energy
        GridWorld.__init__(self, seed, task="nav")
        self._place_slime()
        self.energy = self.max_energy
        self.energy_spent = 0


class MultistepV2World(HazardWorld):
    """Multi-step task with a delayed energy hazard (`multistep_v2`)."""
    name = "multistep_v2"
    family = "hazard"


class GridAdapter(Adapter):
    name = "grid"
    task = "regression"
    CODES = _GRID_CODES

    def __init__(self, actions: list[str]) -> None:
        self.actions = list(actions)
        self.codes = list(self.CODES)
        self.input_dim = 9 * len(self.codes) + len(self.actions) + 1
        self.output_dim = 1 + len(self.codes) + 1

    def _code(self, cell: str) -> int:
        if cell.startswith("agent"):
            return _GRID_CODE_IDX["agent_empty"]
        if cell.startswith("door"):
            return _GRID_CODE_IDX["door_open"] if "open" in cell else _GRID_CODE_IDX["door_locked"]
        if cell.startswith("button"):
            return _GRID_CODE_IDX["button_pressed"] if "pressed" in cell else _GRID_CODE_IDX["button"]
        if cell == "goal":
            return _GRID_CODE_IDX["goal"]
        if cell in ("empty", "wall", "lava"):
            return _GRID_CODE_IDX[cell]
        return _GRID_CODE_IDX["item"]

    def encode(self, obs: dict[str, Any], action: str) -> np.ndarray:
        feats = []
        for row in obs["view"]:
            for cell in row:
                feats.append(_one_hot(self._code(cell), len(self.codes)))
        feats.append(_one_hot(self.actions.index(action) if action in self.actions else 0, len(self.actions)))
        feats.append(np.array([1.0 if "key" in obs.get("inventory", []) else 0.0], dtype=np.float32))
        return np.concatenate(feats)

    def target(self, obs: dict[str, Any], action: str, next_obs: dict[str, Any]) -> np.ndarray:
        center = next_obs["view"][1][1]
        feedback = next_obs.get("feedback", "")
        blocked = 1.0 if (feedback.startswith("blocked") or "locked" in feedback or "lava" in feedback) else 0.0
        code = self._code(center)
        picked = 1.0 if "picked up" in feedback else 0.0
        return np.concatenate([np.array([blocked], dtype=np.float32), _one_hot(code, len(self.codes)),
                               np.array([picked], dtype=np.float32)])

    def decode(self, pred: np.ndarray) -> dict[str, Any]:
        blocked = float(pred[0])
        code_probs = pred[1:1 + len(self.codes)]
        code = self.codes[int(np.argmax(code_probs))]
        return {"blocked": blocked, "center": code, "center_probs": code_probs.tolist(),
                "picked": float(pred[-1])}


class HazardAdapter(GridAdapter):
    """Grid adapter extended with the energy consequence of an action."""
    name = "hazard"
    CODES = _GRID_CODES + ["slime"]

    def __init__(self, actions: list[str], max_energy: int) -> None:
        super().__init__(actions)
        self.max_energy = max(1, int(max_energy))
        self.input_dim += 1
        self.output_dim += 1

    def _code(self, cell: str) -> int:
        if cell == "slime":
            return len(self.codes) - 1
        return super()._code(cell)

    def encode(self, obs: dict[str, Any], action: str) -> np.ndarray:
        base = super().encode(obs, action)
        energy = np.array([float(obs.get("energy", 0)) / self.max_energy], dtype=np.float32)
        return np.concatenate([base, energy])

    def target(self, obs: dict[str, Any], action: str, next_obs: dict[str, Any]) -> np.ndarray:
        base = super().target(obs, action, next_obs)
        energy = np.array([float(next_obs.get("energy", 0)) / self.max_energy], dtype=np.float32)
        return np.concatenate([base, energy])

    def decode(self, pred: np.ndarray) -> dict[str, Any]:
        base = super().decode(pred[:-1])
        base["energy"] = float(pred[-1]) * self.max_energy
        return base


# ---------------------------------------------------------------------------
# Causal rules
# ---------------------------------------------------------------------------

class CausalWorld(World):
    name = "causal"
    family = "causal"

    def __init__(self, seed: int, n_switches: int = 5, n_doors: int = 3,
                 rule_change_every: int = 0) -> None:
        super().__init__(seed)
        self.n_switches = n_switches
        self.n_doors = n_doors
        self.rule_change_every = rule_change_every
        self.switch_colors = self.rng.sample(COLORS, n_switches)
        self.door_colors = self.rng.sample(COLORS, n_doors)
        self.switches = [Entity(id=f"s{i}", kind="switch", color=self.switch_colors[i],
                                state={"pressed": False}) for i in range(n_switches)]
        self.doors = [Entity(id=f"d{i}", kind="door", color=self.door_colors[i],
                             state={"open": False}) for i in range(n_doors)]
        target_idx = self.rng.randrange(n_doors)
        self.target_door = self.doors[target_idx]
        self.instruction_text = f"open the {self.target_door.color} door"
        self.instruction_clauses = [{"goal": "open", "target": "door", "color": self.target_door.color}]
        self.goal_reached = False
        self._wire()
        self.last_feedback = "switches hum quietly"

    def _wire(self) -> None:
        self.wiring: dict[int, list[int]] = {s: [] for s in range(self.n_switches)}
        self.controllers: dict[int, list[int]] = {d: [] for d in range(self.n_doors)}
        for d in range(self.n_doors):
            controls = self.rng.sample(range(self.n_switches), k=self.rng.choice([1, 1, 2]))
            self.controllers[d] = controls
            for s in controls:
                self.wiring[s].append(d)
        target_idx = self.doors.index(self.target_door)
        while len(self.controllers[target_idx]) < 2:
            s = self.rng.randrange(self.n_switches)
            if s not in self.controllers[target_idx]:
                self.controllers[target_idx].append(s)
                self.wiring[s].append(target_idx)
        for d, door in enumerate(self.doors):
            door.state["charge"] = 0
            door.state["required"] = len(self.controllers[d])
            door.state["open"] = False
        self.credited: set[tuple[int, int]] = set()

    @property
    def action_space(self) -> list[str]:  # type: ignore[override]
        return [f"press s{i}" for i in range(self.n_switches)] + ["go to goal"]

    def reset(self) -> dict[str, Any]:
        self.t = 0
        self.done = False
        self.success_flag = False
        return self.observation()

    def observation(self) -> dict[str, Any]:
        return {
            "world": self.name,
            "instruction": self.instruction_text,
            "entities": [s.public() for s in self.switches] + [d.public() for d in self.doors],
            "inventory": [],
            "last_action": None,
            "feedback": self.last_feedback,
            "available_actions": self.action_space,
            "t": self.t,
        }

    def door_states(self) -> np.ndarray:
        return np.array([1.0 if d.state.get("open") else 0.0 for d in self.doors], dtype=np.float32)

    def step(self, action: str) -> tuple[dict[str, Any], float, bool, dict[str, Any]]:
        if self.done:
            return self.observation(), 0.0, True, {"success": self.success_flag}
        self.t += 1
        reward = 0.0
        feedback = ""
        if action.startswith("press "):
            sid = int(action.split()[1][1:])
            self.switches[sid].state["pressed"] = True
            for d in self.wiring[sid]:
                if (sid, d) in self.credited:
                    continue
                self.credited.add((sid, d))
                door = self.doors[d]
                door.state["charge"] = int(door.state.get("charge", 0)) + 1
                if door.state["charge"] >= int(door.state.get("required", 1)):
                    door.state["open"] = True
            feedback = f"pressed switch {sid}"
            if self.target_door.state.get("open"):
                feedback += " and the target door opened"
        elif action == "go to goal":
            if self.target_door.state.get("open"):
                self.goal_reached = True
                feedback = "walked through the open door to the goal"
            else:
                feedback = "the door blocks the way"
        else:
            feedback = "unknown action"
        if self.rule_change_every and self.t % self.rule_change_every == 0 and not self.done:
            self._wire()
            for s in self.switches:
                s.state["pressed"] = False
            for d in self.doors:
                d.state["open"] = False
            feedback += "; the wiring shifts and everything resets"
        reached = self.goal_reached if "reach" in str(self.instruction_clauses) else self.target_door.state.get("open")
        if reached:
            self._finish(True)
            reward = 1.0
        self.last_feedback = feedback
        return self.observation(), reward, self.done, {"success": self.success_flag}

    def adapter(self) -> "CausalAdapter":
        return CausalAdapter(self.n_switches, self.n_doors)


class CausalAdapter(Adapter):
    name = "causal"
    task = "regression"

    def __init__(self, n_switches: int, n_doors: int) -> None:
        self.n_switches = n_switches
        self.n_doors = n_doors
        self.input_dim = 2 * n_doors + n_switches + n_switches
        self.output_dim = n_doors

    def encode(self, obs: dict[str, Any], action: str) -> np.ndarray:
        doors = [0.0] * (2 * self.n_doors)
        switches = [0.0] * self.n_switches
        for e in obs["entities"]:
            if e["kind"] == "door":
                idx = int(e["id"][1:])
                st = e["state"]
                req = max(1, int(st.get("required", 1)))
                doors[2 * idx] = float(st.get("charge", 0)) / req
                doors[2 * idx + 1] = 1.0 if st.get("open") else 0.0
            elif e["kind"] == "switch":
                idx = int(e["id"][1:])
                switches[idx] = 1.0 if e["state"].get("pressed") else 0.0
        act = [0.0] * self.n_switches
        if action.startswith("press "):
            act[int(action.split()[1][1:])] = 1.0
        return np.array(doors + switches + act, dtype=np.float32)

    def target(self, obs: dict[str, Any], action: str, next_obs: dict[str, Any]) -> np.ndarray:
        doors = [0.0] * self.n_doors
        for e in next_obs["entities"]:
            if e["kind"] == "door":
                idx = int(e["id"][1:])
                st = e["state"]
                doors[idx] = float(st.get("charge", 0)) / max(1, int(st.get("required", 1)))
        return np.array(doors, dtype=np.float32)

    def decode(self, pred: np.ndarray) -> dict[str, Any]:
        return {"door_charge": [float(p) for p in pred]}


# ---------------------------------------------------------------------------
# Object relations
# ---------------------------------------------------------------------------

class CausalV2World(CausalWorld):
    """Causal task that cannot be solved by pressing every switch (`causal_v2`).

    A limited press budget plus interference (a press that does not increase the
    target charge drains it) makes causal identification necessary.
    """
    name = "causal_v2"
    family = "causal"

    def __init__(self, seed: int, press_budget: int = 3) -> None:
        super().__init__(seed)
        self.press_budget = press_budget
        self.presses_used = 0
        self.interference = 0

    def reset(self) -> dict[str, Any]:
        obs = super().reset()
        self.presses_used = 0
        self.interference = 0
        return obs

    def step(self, action: str) -> tuple[dict[str, Any], float, bool, dict[str, Any]]:
        if self.done:
            return self.observation(), 0.0, True, {"success": self.success_flag}
        if action.startswith("press "):
            if self.presses_used >= self.press_budget:
                self._finish(False)
                self.last_feedback = "the switches are exhausted"
                return self.observation(), -1.0, True, {"success": False, "budget_exhausted": True}
            before = int(self.target_door.state.get("charge", 0))
            self.presses_used += 1
            obs, reward, done, info = super().step(action)
            after = int(self.target_door.state.get("charge", 0))
            if not self.target_door.state.get("open") and after <= before:
                self.target_door.state["charge"] = max(0, after - 1)
                self.interference += 1
                self.last_feedback = "the wrong switch drains the target door"
                obs = self.observation()
            return obs, reward, done, info
        return super().step(action)


class RelationsWorld(World):
    name = "relations"
    family = "relations"

    def __init__(self, seed: int) -> None:
        super().__init__(seed)
        self.objects: dict[str, Entity] = {}
        grid_cells = [(x, y) for x in range(5) for y in range(5)]
        self.rng.shuffle(grid_cells)
        shapes = self.rng.sample(SHAPES, 5)
        colors = self.rng.sample(COLORS, 5)
        for i in range(5):
            kind = "box" if i == 4 else shapes[i]
            ent = Entity(id=f"o{i}", kind=kind, shape=shapes[i], color=colors[i],
                         pos=grid_cells.pop(), state={"held": False})
            self.objects[ent.id] = ent
        self.container = self.objects["o4"]
        self.container.kind = "box"
        self.container.shape = "box"
        self.target = self.objects["o0"]
        self.ref = self.objects["o1"]
        self.relation = self.rng.choice(["left", "right", "inside", "near"])
        if self.relation == "inside":
            self.ref = self.container
        self.instruction_text = self._render_instruction()
        self.instruction_clauses = [{
            "goal": "place", "target": self.target.shape, "color": self.target.color,
            "rel": self.relation, "ref": self.ref.shape, "refcolor": self.ref.color,
        }]
        self.held: str | None = None
        self.last_feedback = "objects are scattered on the table"

    def _render_instruction(self) -> str:
        if self.relation == "inside":
            return f"put the {self.target.color} {self.target.shape} inside the {self.ref.color} {self.ref.shape}"
        if self.relation == "near":
            return f"move the {self.target.color} {self.target.shape} near the {self.ref.color} {self.ref.shape}"
        return f"put the {self.target.color} {self.target.shape} to the {self.relation} of the {self.ref.color} {self.ref.shape}"

    def reset(self) -> dict[str, Any]:
        self.t = 0
        self.done = False
        self.success_flag = False
        return self.observation()

    def observation(self) -> dict[str, Any]:
        ents = []
        for e in self.objects.values():
            d = e.public()
            d["pos"] = list(e.pos) if e.pos else None
            d["held"] = self.held == e.id
            ents.append(d)
        return {
            "world": self.name,
            "instruction": self.instruction_text,
            "entities": ents,
            "inventory": [self.held] if self.held else [],
            "last_action": None,
            "feedback": self.last_feedback,
            "available_actions": self.action_space,
            "t": self.t,
        }

    @property
    def action_space(self) -> list[str]:
        acts = [f"pick {oid}" for oid in self.objects if self.held != oid]
        if self.held:
            for rel in ["left", "right", "inside", "near"]:
                for oid in self.objects:
                    if oid != self.held:
                        acts.append(f"place {self.held} {rel} {oid}")
        return acts

    def _relation_holds(self, rel: str, a: Entity, b: Entity) -> bool:
        if rel == "inside":
            return a.id in b.contents
        if a.pos is None or b.pos is None:
            return False
        ax, ay = a.pos
        bx, by = b.pos
        if rel == "left":
            return ax < bx
        if rel == "right":
            return ax > bx
        if rel == "near":
            return abs(ax - bx) + abs(ay - by) <= 1
        return False

    def step(self, action: str) -> tuple[dict[str, Any], float, bool, dict[str, Any]]:
        if self.done:
            return self.observation(), 0.0, True, {"success": self.success_flag}
        self.t += 1
        feedback = ""
        parts = action.split()
        if parts[0] == "pick" and len(parts) == 2:
            oid = parts[1]
            if oid in self.objects and self.held is None:
                self.held = oid
                self.objects[oid].state["held"] = True
                feedback = f"picked {oid}"
            else:
                feedback = "cannot pick that"
        elif parts[0] == "place" and len(parts) == 4:
            _, oid, rel, rid = parts
            if self.held != oid or rid not in self.objects:
                feedback = "nothing to place"
            else:
                a, b = self.objects[oid], self.objects[rid]
                ok = rel != "inside" or b.kind in ("box", "chest")
                occupied = bool(b.contents) or (b.pos == a.pos)
                if not ok:
                    feedback = f"{rid} is not a container"
                elif rel != "inside" and b.pos is None:
                    feedback = f"{rid} is not on the table"
                elif rel == "inside" and occupied:
                    feedback = f"{rid} is already full"
                else:
                    if rel == "inside":
                        b.contents.append(oid)
                        a.pos = None
                    else:
                        bx, by = b.pos
                        offset = {"left": (-1, 0), "right": (1, 0), "near": (0, 0)}[rel]
                        a.pos = (bx + offset[0], by + offset[1])
                    a.state["held"] = False
                    self.held = None
                    feedback = f"placed {oid} {rel} {rid}"
        else:
            feedback = "unknown action"
        if self._relation_holds(self.relation, self.target, self.ref):
            self._finish(True)
        self.last_feedback = feedback
        return self.observation(), 1.0 if self.success_flag else 0.0, self.done, {"success": self.success_flag}

    def adapter(self) -> "RelationsAdapter":
        public = [{"id": e.id, "kind": e.kind, "shape": e.shape, "color": e.color,
                   "contents": list(e.contents)} for e in self.objects.values()]
        return RelationsAdapter(public, self.container.id)


class RelationsAdapter(Adapter):
    name = "relations"
    task = "bce"
    SHAPE_VOCAB = SHAPES + ["box", "chest"]

    def __init__(self, objects: list[dict[str, Any]], container_id: str) -> None:
        self.objects = {o["id"]: dict(o) for o in objects}
        self.container_id = container_id
        self.input_dim = 2 * (len(self.SHAPE_VOCAB) + len(COLORS)) + 4 + 3
        self.output_dim = 1 + 4

    def _attrs(self, e: dict[str, Any]) -> np.ndarray:
        shape = e.get("shape")
        return np.concatenate([
            _one_hot(self.SHAPE_VOCAB.index(shape) if shape in self.SHAPE_VOCAB else 0, len(self.SHAPE_VOCAB)),
            _one_hot(COLORS.index(e["color"]) if e.get("color") in COLORS else 0, len(COLORS)),
        ])

    def encode(self, obs: dict[str, Any], action: str) -> np.ndarray:
        by_id = {e["id"]: e for e in obs["entities"]}
        parts = action.split()
        target = ref = None
        rel = "left"
        if parts[0] == "pick" and len(parts) == 2:
            target = by_id.get(parts[1])
        elif parts[0] == "place" and len(parts) == 4:
            target = by_id.get(parts[1])
            rel = parts[2]
            ref = by_id.get(parts[3])
        def attrs(d: dict[str, Any] | None) -> np.ndarray:
            if d is None:
                return np.zeros(len(self.SHAPE_VOCAB) + len(COLORS), dtype=np.float32)
            return self._attrs(d)
        ref_container = 0.0
        ref_occupied = 0.0
        if ref:
            ref_container = 1.0 if ref["kind"] in ("box", "chest") else 0.0
            ref_occupied = 1.0 if ref.get("contents") else 0.0
        held = 1.0 if obs.get("inventory") else 0.0
        return np.concatenate([attrs(target), attrs(ref), _one_hot(["left", "right", "inside", "near"].index(rel), 4),
                               np.array([ref_container, ref_occupied, held], dtype=np.float32)])

    def target(self, obs: dict[str, Any], action: str, next_obs: dict[str, Any]) -> np.ndarray:
        success = 1.0 if "placed" in next_obs.get("feedback", "") else 0.0
        rel = action.split()[2] if action.startswith("place") else "left"
        return np.concatenate([np.array([success], dtype=np.float32),
                               _one_hot(["left", "right", "inside", "near"].index(rel), 4)])

    def decode(self, pred: np.ndarray) -> dict[str, Any]:
        probs = pred[1:5]
        return {"success": float(pred[0]), "relation": ["left", "right", "inside", "near"][int(np.argmax(probs))],
                "relation_probs": [float(p) for p in probs]}


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

WORLD_REGISTRY = {
    "gridnav": lambda seed: GridWorld(seed, task="nav"),
    "relations": lambda seed: RelationsWorld(seed),
    "causal": lambda seed: CausalWorld(seed),
    "multistep": lambda seed: MultistepWorld(seed),
    "hazard": lambda seed: HazardWorld(seed),
    "gridnav_v2": lambda seed: HazardNavWorld(seed),
    "multistep_v2": lambda seed: MultistepV2World(seed),
    "causal_v2": lambda seed: CausalV2World(seed),
}


def make_world(name: str, seed: int, **kwargs: Any) -> World:
    if name == "gridnav":
        return GridWorld(seed, task="nav", **kwargs)
    if name == "relations":
        return RelationsWorld(seed, **kwargs)
    if name == "causal":
        return CausalWorld(seed, **kwargs)
    if name == "multistep":
        return MultistepWorld(seed, **kwargs)
    if name == "hazard":
        return HazardWorld(seed, **kwargs)
    if name == "gridnav_v2":
        return HazardNavWorld(seed, **kwargs)
    if name == "multistep_v2":
        return MultistepV2World(seed, **kwargs)
    if name == "causal_v2":
        return CausalV2World(seed, **kwargs)
    raise KeyError(f"unknown world: {name}")
