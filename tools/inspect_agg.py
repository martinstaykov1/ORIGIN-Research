import json
import sys

path = sys.argv[1] if len(sys.argv) > 1 else "artifacts/aggregate_dev_coldstart.json"
data = json.load(open(path))["aggregate"]
cols = ["world", "condition", "n", "success_mean", "steps_mean", "confidence_mean", "ece",
        "parse_ok_mean", "prediction_error_mean", "wm_updates_mean", "planner_rollouts_mean",
        "memory_items_mean", "latency_s_mean"]
print(" ".join(f"{c:>12s}" for c in cols))
for r in data:
    print(" ".join(f"{r[c]:>12.3f}" if isinstance(r[c], float) else f"{str(r[c]):>12s}" for c in cols))
