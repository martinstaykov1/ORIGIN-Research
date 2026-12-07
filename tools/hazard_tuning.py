"""Dev-only tuning for the delayed-hazard task (never uses held-out seeds)."""
from dataclasses import replace

from origin.config import default_config
from origin.evaluator import build_agent, run_episode
from origin.experiments import load_parser
from origin.worlds import HazardWorld

base = default_config()
parser = load_parser(base)
seeds = base.seed_splits["dev"]

def run(cond, cfg, seed, slime, energy):
    w = HazardWorld(seed, slime_count=slime, max_energy=energy)
    a = build_agent(cond, cfg, w, parser, 0)
    r = run_episode(w, a, max_steps=80)
    return r.success, r.steps, getattr(a, "energy", None), getattr(a, "imagination_stats", {})

for slime in [6]:
    for energy in [6]:
        base_cfg = default_config()
        base_rows = [run("origin_no_imagination", base_cfg, s, slime, energy) for s in seeds]
        base_succ = sum(r[0] for r in base_rows) / len(base_rows)
        base_energy = sum(r[2] for r in base_rows) / len(base_rows)
        print(f"slime={slime} energy={energy} no_imag succ={base_succ:.2f} energy={base_energy:.1f} rows={base_rows}")
        for depth in [3, 5, 7]:
            for pmax in [8, 32]:
                cfg = default_config()
                cfg.budget = replace(cfg.budget, max_plan_rollouts=128)
                cfg.planner = replace(cfg.planner, max_depth=depth, max_rollouts=pmax,
                                      hazard_penalty=6.0, energy_penalty=2.0)
                rows = [run("origin", cfg, s, slime, energy) for s in seeds]
                succ = sum(r[0] for r in rows) / len(rows)
                en = sum(r[2] for r in rows) / len(rows)
                overrides = sum(r[3].get("overrides", 0) for r in rows)
                print(f"   origin depth={depth} pmax={pmax} succ={succ:.2f} energy={en:.1f} overrides={overrides} rows={rows}")
