"""Instrument the hazard decision: model predictions vs planner choice."""
import numpy as np

from origin.config import default_config
from origin.evaluator import build_agent
from origin.experiments import load_parser
from origin.worlds import HazardWorld, _MOVES

cfg = default_config()
parser = load_parser(cfg)
w = HazardWorld(100, slime_count=6, max_energy=6)
a = build_agent("origin", cfg, w, parser, 0)
obs = w.reset(); a.reset(obs)
print("instruction:", obs["instruction"], "slime:", sorted(w.slime_cells), "agent:", w.agent_pos)
for step in range(60):
    # what is adjacent?
    adjacent = {}
    for move, (dx, dy) in _MOVES.items():
        cell = obs["view"][1 + dy][1 + dx]
        if cell == "slime":
            adjacent[move] = cell
    act = a.act(obs)
    if adjacent or a.last_plan:
        print(f"step {step:2d} pos={a.pos} energy={obs.get('energy')} updates={a.wm.updates if a.wm else 0} "
              f"adjacent_slime={adjacent} action={act} last_plan={a.last_plan} stats={a.imagination_stats}")
        if a.wm and a.wm.updates > 0:
            for move in _MOVES:
                pred, unc = a.wm.predict(a.adapter.encode(obs, move))
                dec = a.adapter.decode(pred)
                print(f"      {move:12s} center={dec['center']:10s} energy={dec.get('energy', -1):5.2f} "
                      f"blocked={dec['blocked']:.2f} unc={float(np.mean(unc)):.3f}")
    nxt, r, done, info = w.step(act)
    a.observe(obs, act, nxt, r, done)
    obs = nxt
    if done:
        print("DONE", w.success(), "steps", step + 1, "energy", w.energy)
        break
