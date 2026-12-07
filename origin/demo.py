"""Interactive grounded demo: watch ORIGIN act in a procedural world."""
from __future__ import annotations

import sys
from pathlib import Path

from .config import OriginConfig
from .evaluator import build_agent
from .language import InstructionParser
from .worlds import make_world


def _render_obs(obs: dict) -> str:
    lines = [f"INSTRUCTION: {obs.get('instruction', '')}"]
    if "view" in obs:
        for row in obs["view"]:
            lines.append("  " + " | ".join(f"{c:18s}" for c in row))
    for e in obs.get("entities", []):
        state = e.get("state", {})
        bits = [e.get("kind", "?")]
        if e.get("color"):
            bits.append(e["color"])
        if e.get("shape"):
            bits.append(e["shape"])
        if state:
            bits.append(str(state))
        lines.append(f"  - {e['id']}: {' '.join(bits)}")
    if obs.get("inventory"):
        lines.append(f"  inventory: {obs['inventory']}")
    if obs.get("feedback"):
        lines.append(f"  feedback: {obs['feedback']}")
    acts = obs.get("available_actions", [])
    lines.append(f"  actions: {', '.join(acts[:12])}{' ...' if len(acts) > 12 else ''}")
    return "\n".join(lines)


def run_demo(world_name: str = "causal", seed: int = 0, steps: int = 40,
             interactive: bool = False, cfg: OriginConfig | None = None,
             parser: InstructionParser | None = None, condition: str = "origin") -> dict:
    cfg = cfg or OriginConfig()
    world = make_world(world_name, seed)
    agent = build_agent(condition, cfg, world, parser, seed)
    obs = world.reset()
    agent.reset(obs)
    print(f"=== ORIGIN demo: world={world_name} seed={seed} condition={condition} ===")
    print(_render_obs(obs))
    steps_taken = 0
    while steps_taken < steps and not world.done:
        if interactive:
            try:
                user = input("action (blank = agent chooses, q = quit): ").strip()
            except EOFError:
                user = ""
            if user == "q":
                break
            action = user if user in obs.get("available_actions", []) else agent.act(obs)
            if user and user not in obs.get("available_actions", []):
                print(f"  (invalid action '{user}', agent chooses)")
        else:
            action = agent.act(obs)
        nxt, reward, done, info = world.step(action)
        agent.observe(obs, action, nxt, reward, done)
        print(f"\n[step {steps_taken + 1}] action: {action}   reward: {reward:+.1f}")
        print(_render_obs(nxt))
        obs = nxt
        steps_taken += 1
    success = world.success()
    agent.end_episode(success)
    print(f"\n=== result: {'SUCCESS' if success else 'FAILURE'} in {steps_taken} steps ===")
    return {"success": success, "steps": steps_taken}
