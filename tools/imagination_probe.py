"""Dev-only probe: does imagination ever change the chosen action?"""
from origin.config import default_config
from origin.evaluator import build_agent, run_episode
from origin.experiments import load_parser
from origin.worlds import make_world

cfg = default_config()
parser = load_parser(cfg)
for world_name in ["gridnav", "multistep"]:
    for seed in cfg.seed_splits["dev"]:
        w = make_world(world_name, seed)
        a = build_agent("origin", cfg, w, parser, seed)
        r = run_episode(w, a, max_steps=80)
        print(f"{world_name:10s} seed={seed} success={r.success} steps={r.steps} "
              f"imag={a.imagination_stats}")
