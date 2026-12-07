"""Generate RESULTS tables from saved artifacts (no hand-written numbers)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def _fmt(x: Any, nd: int = 3) -> str:
    if isinstance(x, float):
        return f"{x:.{nd}f}"
    return str(x)


def _table(rows: list[dict[str, Any]], cols: list[str]) -> str:
    if not rows:
        return "_no data_\n"
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for r in rows:
        lines.append("| " + " | ".join(_fmt(r.get(c, "")) for c in cols) + " |")
    return "\n".join(lines) + "\n"


def build_results_markdown(artifacts: str | Path = "artifacts") -> str:
    d = Path(artifacts)
    out = ["# ORIGIN v1 - generated results\n",
           "All numbers below are read from saved artifacts; regenerate with `origin report`.\n"]
    lm = d / "lm" / "metrics.json"
    if lm.exists():
        m = json.loads(lm.read_text(encoding="utf-8"))
        out.append("## Language acquisition (trained from scratch)\n")
        out.append(_table([{
            "split": "dev", **{k: m["dev"][k] for k in ("loss", "ppl", "exact_match", "token_accuracy")},
        }, {
            "split": "test (held-out compositions)",
            **{k: m["test"][k] for k in ("loss", "ppl", "exact_match", "token_accuracy")},
        }], ["split", "loss", "ppl", "exact_match", "token_accuracy"]))
        out.append(f"\nLM parameters: {m.get('param_count')}; training seconds: {m.get('train_seconds', 0):.1f}\n")
    for tag, title in [("coldstart", "Cold-start evaluation (held-out seeds)"),
                       ("dev_coldstart", "Dev-seed evaluation")]:
        f = d / f"aggregate_{tag}.json"
        if not f.exists():
            continue
        data = json.loads(f.read_text(encoding="utf-8"))
        rows = data["aggregate"]
        out.append(f"## {title}\n")
        out.append(_table(rows, ["world", "condition", "n", "success_mean", "success_se",
                                 "steps_mean", "confidence_mean", "ece", "latency_s_mean"]))
    cont = d / "continual_summary.json"
    if cont.exists():
        data = json.loads(cont.read_text(encoding="utf-8"))
        rows = [{"key": k, **v} for k, v in data.items()]
        out.append("## Continual learning: transfer / forgetting / retention\n")
        out.append(_table(rows, ["key", "phase0", "last_phase", "retention", "forgetting", "transfer"]))
    cal = d / "calibration.json"
    if cal.exists():
        data = json.loads(cal.read_text(encoding="utf-8"))
        rows = [{"key": k, **v} for k, v in data.items()]
        out.append("## Calibration\n")
        out.append(_table(rows, ["key", "ece", "confidence", "accuracy", "brier_proxy"]))
    fails = d / "failures_coldstart.json"
    if fails.exists():
        data = json.loads(fails.read_text(encoding="utf-8"))
        out.append(f"## Failure cases\n\n{len(data)} failed episodes saved in `failures_coldstart.json`.\n")
    return "\n".join(out)
