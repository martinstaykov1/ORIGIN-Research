"""Evaluator-only solvability oracle.

This module may inspect hidden world state.  It must never be imported by an
agent, a policy or a learning module; tests assert that.  It exists so that the
protocol can verify every task/seed is solvable before evaluation.
"""
from __future__ import annotations

from collections import deque
from typing import Any

from .worlds import World


def _bfs(world: World, start: tuple[int, int], goal: tuple[int, int],
         block_lava: bool = True) -> list[tuple[int, int]] | None:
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
        x, y = cur
        for dx, dy in ((0, -1), (0, 1), (1, 0), (-1, 0)):
            n = (x + dx, y + dy)
            if n not in world.grid or n in prev:
                continue
            cell = world.grid[n]
            if cell["type"] == "wall" or (block_lava and cell["type"] == "lava"):
                continue
            prev[n] = cur
            q.append(n)
    return None


def oracle_check(world: World) -> dict[str, Any]:
    name = world.name
    if name in ("gridnav", "gridnav_v2"):
        target = world.entities["target"].pos
        path = _bfs(world, world.agent_pos, target)
        return {"solvable": path is not None, "path_len": len(path) - 1 if path else None}
    if name in ("multistep", "multistep_v2", "hazard"):
        k = _bfs(world, world.agent_pos, world.key.pos)
        d = _bfs(world, world.key.pos, world.door.pos, block_lava=True)
        g = _bfs(world, world.door.pos, world.goal.pos, block_lava=True)
        ok = k is not None and d is not None and g is not None
        return {"solvable": ok, "key_path": len(k) - 1 if k else None,
                "door_path": len(d) - 1 if d else None, "goal_path": len(g) - 1 if g else None}
    if name in ("causal", "causal_v2"):
        target_idx = world.doors.index(world.target_door)
        controllers = world.controllers[target_idx]
        budget = getattr(world, "press_budget", None)
        ok = budget is None or len(controllers) <= budget
        return {"solvable": ok, "controllers": controllers, "press_budget": budget}
    if name == "relations":
        return {"solvable": True, "detail": "placement actions are always available"}
    return {"solvable": False, "detail": f"unknown world {name}"}
