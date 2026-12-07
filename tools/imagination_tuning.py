"""Dev-only tuning grid for the imagination ablation.

Compares ORIGIN with imagination against the no-imagination ablation under
several planner settings. Held-out seeds are never touched here.
"""
from dataclasses import replace

from origin.config import default_config
from origin.evaluator import build_agent, run_episode
from origin.experiments import load_parser
from origin.worlds import make_world

base = default_config()
parser = load_parser(base)
seeds = base.seed_splits["dev"]
settings = [
    (0.5, 32, 32),
    (0.0, 32, 64),
    (0.0, 8, 64),
    (-0.5, 8, 64),
    (0.0, 16, 64),
]
for threshold, per_call, budget in settings:
    cfg = default_config()
    cfg.planner = replace(cfg.planner, score_threshold=threshold, max_rollouts=per_call)
    cfg.budget = replace(cfg.budget, max_plan_rollouts=budget)
    results = {}
    for world_name in ["gridnav", "multistep", "causal", "relations"]:
        for cond in ["origin", "origin_no_imagination"]:
            succ, steps, overrides = [], [], 0
            for seed in seeds:
                w = make_world(world_name, seed)
                a = build_agent(cond, cfg, w, parser, seed)
                r = run_episode(w, a, max_steps=80)
                succ.append(float(r.success))
                steps.append(r.steps)
                overrides += getattr(a, "imagination_stats", {}).get("overrides", 0)
            results[(world_name, cond)] = (sum(succ) / len(succ), sum(steps) / len(steps), overrides)
    print(f"threshold={threshold} per_call={per_call} budget={budget}")
    for world_name in ["gridnav", "multistep", "causal", "relations"]:
        o = results[(world_name, "origin")]
        n = results[(world_name, "origin_no_imagination")]
        print(f"  {world_name:10s} origin succ={o[0]:.2f} steps={o[1]:5.1f} overrides={o[2]:2d} | "
              f"no_imag succ={n[0]:.2f} steps={n[1]:5.1f}")
