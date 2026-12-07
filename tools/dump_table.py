import json

rows = json.load(open("artifacts/aggregate_heldout_coldstart.json"))["aggregate"]
order = ["random", "reactive", "language_only", "origin", "origin_no_memory",
         "origin_no_imagination", "origin_no_world_model", "origin_no_online"]
for w in ["gridnav", "relations", "causal", "multistep"]:
    for c in order:
        r = next(x for x in rows if x["world"] == w and x["condition"] == c)
        print(f"| {w} | {c} | {r['success_mean']:.2f} +/- {r['success_se']:.2f} | "
              f"{r['steps_mean']:.1f} | {r['confidence_mean']:.2f} | {r['ece']:.2f} | "
              f"{r['latency_s_mean']:.3f} |")
