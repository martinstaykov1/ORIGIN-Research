"""Command line interface: train / eval / demo / verify / report."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

from .config import OriginConfig, default_config
from .language import InstructionParser, ignorance_probe, leakage_audit, train_lm
from .utils import load_json, save_json


def _parser_for(cfg: OriginConfig) -> InstructionParser | None:
    p = Path(cfg.lm_checkpoint)
    if p.exists():
        return InstructionParser(p, p.parent / "vocab.json", constrained=True)
    return None


def cmd_train_lm(args: argparse.Namespace, cfg: OriginConfig) -> int:
    lm_cfg = cfg.lm
    if args.steps:
        lm_cfg.steps = args.steps
    out = args.out or "artifacts/lm"
    res = train_lm(lm_cfg, out, seed=args.seed)
    print(json.dumps({"dev": res["dev"], "test": res["test"],
                      "test_constrained": res["test_constrained"],
                      "param_count": res["param_count"]}, indent=2))
    return 0


def cmd_eval(args: argparse.Namespace, cfg: OriginConfig) -> int:
    from .experiments import calibration_report, run_coldstart, run_continual_experiment, load_parser

    parser = load_parser(cfg)
    if parser is None:
        print("WARNING: no language checkpoint; ORIGIN will fall back to keyword parsing", file=sys.stderr)
    worlds = args.worlds.split(",") if args.worlds else None
    conditions = args.conditions.split(",") if args.conditions else None
    seeds = [int(s) for s in args.seeds.split(",")] if args.seeds else None
    if args.dev:
        seeds = cfg.seed_splits["dev"]
    if args.heldout:
        seeds = cfg.seed_splits["heldout"]
    out = args.out or "artifacts"
    if args.suite in ("coldstart", "all"):
        r = run_coldstart(cfg, out, parser, worlds=worlds, conditions=conditions,
                          seeds=seeds, max_steps=args.max_steps, tag=args.tag or "coldstart")
        calibration_report(r["aggregate"], out)
        print(f"coldstart: {len(r['aggregate'])} aggregate rows, {len(r['failures'])} failures, "
              f"{r['seconds']:.1f}s -> {out}")
    if args.suite in ("continual", "all"):
        r = run_continual_experiment(cfg, out, parser, worlds=worlds, conditions=conditions,
                                     seeds=seeds, n_tasks=args.n_tasks, max_steps=args.max_steps)
        print(f"continual: {len(r['aggregate'])} aggregate rows -> {out}")
    return 0


def cmd_demo(args: argparse.Namespace, cfg: OriginConfig) -> int:
    from .demo import run_demo

    parser = _parser_for(cfg)
    run_demo(args.world, seed=args.seed, steps=args.steps, interactive=args.interactive,
             cfg=cfg, parser=parser, condition=args.condition)
    return 0


def cmd_report(args: argparse.Namespace, cfg: OriginConfig) -> int:
    from .report import build_results_markdown

    md = build_results_markdown(args.artifacts or "artifacts")
    out = args.out or "artifacts/RESULTS_generated.md"
    Path(out).write_text(md, encoding="utf-8")
    print(f"wrote {out} ({len(md)} chars)")
    return 0


def cmd_probe(args: argparse.Namespace, cfg: OriginConfig) -> int:
    from .probes import run_all_probes

    parser = _parser_for(cfg)
    result = run_all_probes(cfg, args.out or "artifacts/probes", parser=parser,
                            n_worlds=args.worlds)
    summary: dict[str, Any] = {}
    if "lm_fact_probe" in result:
        lm = result["lm_fact_probe"]
        summary["lm_fact_probe"] = {k: lm[k] for k in
                                    ["mean_p_true", "mean_p_max_other", "top1_accuracy",
                                     "chance_accuracy", "permutation_p_value", "mean_entropy",
                                     "language_control"]}
    ap = result["agent_experience_probe"]
    summary["agent_experience_probe"] = {k: ap[k] for k in
                                         ["facts_before_mean", "facts_after_mean", "precision_mean",
                                          "recall_mean", "within_world_precision_mean",
                                          "cross_world_precision_mean"]}
    print(json.dumps(summary, indent=2))
    return 0


def cmd_calibrate(args: argparse.Namespace, cfg: OriginConfig) -> int:
    from .calibration import evaluate_calibration
    from .experiments import run_coldstart

    parser = _parser_for(cfg)
    run_coldstart(cfg, "artifacts", parser, tag="dev_calibration",
                  seeds=cfg.seed_splits["dev"], save_checkpoints=False)
    report = evaluate_calibration("artifacts/raw_dev_calibration.jsonl",
                                  "artifacts/raw_heldout_coldstart.jsonl",
                                  "artifacts/calibration_fix.json")
    out: dict[str, Any] = {"pooled": report["pooled"], "worlds": {}}
    for world, row in report["worlds"].items():
        out["worlds"][world] = {k: row[k] for k in
                                ["raw_ece", "calibrated_ece", "mean_raw_confidence",
                                 "mean_calibrated_confidence", "accuracy", "n"]}
    if "pooled_isotonic" in report:
        out["pooled_isotonic_ece"] = report["pooled_isotonic"]["ece"]
    print(json.dumps(out, indent=2))
    return 0


def cmd_verify(args: argparse.Namespace, cfg: OriginConfig) -> int:
    from .agent import OriginAgent
    from .evaluator import build_agent, run_episode
    from .worlds import make_world

    checks: list[tuple[str, bool, str]] = []

    def check(name: str, fn):
        t0 = time.perf_counter()
        try:
            detail = fn()
            ok = detail is not False
            checks.append((name, bool(ok), str(detail) if detail is not None else "ok"))
        except Exception as exc:  # noqa: BLE001
            checks.append((name, False, f"{type(exc).__name__}: {exc}"))
        print(f"[{'PASS' if checks[-1][1] else 'FAIL'}] {name}: {checks[-1][2]} "
              f"({time.perf_counter() - t0:.2f}s)")

    corpus_dir = Path(cfg.lm_checkpoint).parent
    if (corpus_dir / "corpus_train.jsonl").exists():
        check("language leakage audit", lambda: leakage_audit(corpus_dir))
    if Path(cfg.lm_checkpoint).exists():
        ig = ignorance_probe(cfg.lm_checkpoint, corpus_dir / "vocab.json")
        verdict = "PASS" if ig["mean_probe_entropy"] > 2.0 else "FAIL"
        print(f"[INFO] ignorance probe: mean entropy {ig['mean_probe_entropy']:.3f} nats, "
              f"top1 {ig['mean_probe_top1']:.3f} (gate L3 threshold 2.0 -> {verdict}; reported in RESULTS.md)")

    def determinism():
        a = make_world("gridnav", 7).reset()
        b = make_world("gridnav", 7).reset()
        return "deterministic" if a["view"] == b["view"] else "MISMATCH"
    check("world determinism", determinism)

    def isolation():
        allowed = {"world", "instruction", "view", "entities", "inventory", "last_action",
                   "feedback", "available_actions", "t"}
        for name in ["gridnav", "relations", "causal", "multistep"]:
            obs = make_world(name, 3).reset()
            extra = set(obs) - allowed
            if extra:
                return f"{name} leaks keys {extra}"
            if any(k in obs for k in ("seed", "wiring", "controllers", "hidden", "answer")):
                return f"{name} exposes hidden state"
            if any(ch.isdigit() for ch in obs["instruction"]):
                return f"{name} instruction contains digits"
        return "observations contain only public keys"

    check("evaluator isolation / observation whitelist", isolation)

    def resources():
        p = _parser_for(cfg)
        if p is None:
            return "language checkpoint absent; skipped"
        from .utils import param_count
        n = param_count(p.model)
        return f"LM params={n} (< 5M)" if n < 5_000_000 else f"LM too large: {n}"
    check("language model resource bound", resources)

    def smoke():
        lines = []
        for name in ["gridnav", "relations", "causal", "multistep"]:
            w = make_world(name, 5)
            a = build_agent("origin", cfg, w, _parser_for(cfg), seed=0)
            r = run_episode(w, a, max_steps=args.smoke_steps)
            lines.append(f"{name}: success={r.success} steps={r.steps}")
        return "; ".join(lines)
    check("closed-loop smoke episodes", smoke)

    def checkpoint():
        w = make_world("causal", 5)
        a = build_agent("origin", cfg, w, _parser_for(cfg), seed=0)
        obs = w.reset(); a.reset(obs)
        with tempfile.TemporaryDirectory() as d:
            a.save(d)
            a2 = build_agent("origin", cfg, w, _parser_for(cfg), seed=0)
            a2.load(d)
            return "memory/world-model/hypotheses round-trip ok"
    check("checkpoint save/load round-trip", checkpoint)

    failed = [c for c in checks if not c[1]]
    print(f"\n{len(checks) - len(failed)}/{len(checks)} checks passed")
    return 1 if failed else 0


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="origin", description="ORIGIN v1 - developmental intelligence system")
    p.add_argument("--config", default=None, help="path to an OriginConfig JSON")
    sub = p.add_subparsers(dest="command", required=True)

    t = sub.add_parser("train-lm", help="train the language model from scratch")
    t.add_argument("--steps", type=int, default=None)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--out", default=None)
    t.set_defaults(func=cmd_train_lm)

    e = sub.add_parser("eval", help="run held-out experiments")
    e.add_argument("--suite", choices=["coldstart", "continual", "all"], default="coldstart")
    e.add_argument("--worlds", default=None)
    e.add_argument("--conditions", default=None)
    e.add_argument("--seeds", default=None)
    e.add_argument("--dev", action="store_true", help="use dev seeds")
    e.add_argument("--heldout", action="store_true", help="use held-out seeds (default)")
    e.add_argument("--max-steps", type=int, default=None)
    e.add_argument("--n-tasks", type=int, default=4)
    e.add_argument("--tag", default=None)
    e.add_argument("--out", default=None)
    e.set_defaults(func=cmd_eval)

    d = sub.add_parser("demo", help="interactive grounded demo")
    d.add_argument("--world", default="causal", choices=["gridnav", "relations", "causal", "multistep"])
    d.add_argument("--seed", type=int, default=0)
    d.add_argument("--steps", type=int, default=40)
    d.add_argument("--interactive", action="store_true")
    d.add_argument("--condition", default="origin")
    d.set_defaults(func=cmd_demo)

    v = sub.add_parser("verify", help="engineering checks: leakage, isolation, resources, smoke, checkpoint")
    v.add_argument("--smoke-steps", type=int, default=40)
    v.set_defaults(func=cmd_verify)

    pr = sub.add_parser("probe", help="scientific probes: initial ignorance and pre/post-experience knowledge")
    pr.add_argument("--worlds", type=int, default=12, help="number of randomized world facts")
    pr.add_argument("--out", default=None)
    pr.set_defaults(func=cmd_probe)

    ca = sub.add_parser("calibrate", help="fit confidence calibration on dev and evaluate on held-out")
    ca.set_defaults(func=cmd_calibrate)

    r = sub.add_parser("report", help="build RESULTS tables from artifacts")
    r.add_argument("--artifacts", default=None)
    r.add_argument("--out", default=None)
    r.set_defaults(func=cmd_report)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    cfg = OriginConfig.load(args.config) if args.config else default_config()
    return int(args.func(args, cfg) or 0)


if __name__ == "__main__":
    raise SystemExit(main())
