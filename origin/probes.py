"""Scientific probes for initial ignorance and developmental knowledge gain.

Entropy alone is not ignorance: a confident model can be confidently wrong.
These probes therefore compare the model's candidate-answer distribution
against randomized ground truth with a permutation test, include leakage
controls, and measure the agent's knowledge before and after experience.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .config import OriginConfig
from .language import COLORS, LMConfig, TinyTransformer, Vocab
from .utils import save_json
from .worlds import make_world


def _load_lm(checkpoint: str | Path, vocab_path: str | Path) -> tuple[TinyTransformer, Vocab]:
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    cfg = LMConfig(**payload["lm_config"])
    vocab = Vocab.load(vocab_path)
    model = TinyTransformer(len(vocab.itos), cfg)
    model.load_state_dict(payload["model_state"])
    model.eval()
    return model, vocab


@torch.no_grad()
def next_token_probs(model: TinyTransformer, vocab: Vocab, prompt: str) -> dict[str, float]:
    ids = [vocab.bos_id] + vocab.encode(prompt)
    logits = model(torch.tensor([ids]))[0, -1]
    probs = torch.softmax(logits, dim=-1)
    return {tok: float(probs[i]) for tok, i in vocab.stoi.items()}


def lm_fact_probe(model: TinyTransformer, vocab: Vocab, n_worlds: int = 12,
                  seed0: int = 700, n_permutations: int = 2000) -> dict[str, Any]:
    """Ask the LM for randomized world facts and test association with truth.

    The LM has never seen these world instances.  If its answer distribution is
    independent of the true fact, mean probability of the true answer equals the
    permutation null.  A significant positive association would indicate
    leakage; a significant negative one would also be suspicious.
    """
    rng = np.random.RandomState(0)
    records = []
    for i in range(n_worlds):
        world = make_world("gridnav", seed0 + i)
        target = world.entities["target"]
        prompt = f"FACT: the target {target.kind} is"
        probs = next_token_probs(model, vocab, prompt)
        candidate = {c: probs.get(c, 0.0) for c in COLORS}
        total = sum(candidate.values()) or 1.0
        candidate = {c: v / total for c, v in candidate.items()}
        truth = target.color
        ranked = sorted(candidate, key=candidate.get, reverse=True)
        records.append({
            "seed": seed0 + i, "prompt": prompt, "kind": target.kind,
            "truth": truth, "p_true": candidate[truth], "candidates": candidate,
            "top1": ranked[0], "top1_correct": ranked[0] == truth,
            "rank_true": ranked.index(truth),
            "entropy": float(-sum(p * math.log(max(p, 1e-12)) for p in candidate.values())),
            "p_max_other": max(v for c, v in candidate.items() if c != truth),
        })
    observed = float(np.mean([r["p_true"] for r in records]))
    truths = [r["truth"] for r in records]
    null = []
    for _ in range(n_permutations):
        perm = list(truths)
        rng.shuffle(perm)
        null.append(float(np.mean([records[i]["candidates"][perm[i]] for i in range(len(records))])))
    null = np.asarray(null)
    p_value = float((1 + np.sum(null >= observed)) / (1 + len(null)))
    # language control: a prompt whose continuation is determined by grammar
    ctrl = next_token_probs(model, vocab, "INSTRUCTION: open the")
    control_top = max(ctrl, key=ctrl.get)
    return {
        "n_worlds": n_worlds,
        "records": records,
        "mean_p_true": observed,
        "mean_p_max_other": float(np.mean([r["p_max_other"] for r in records])),
        "top1_accuracy": float(np.mean([r["top1_correct"] for r in records])),
        "chance_accuracy": 1.0 / len(COLORS),
        "mean_rank_true": float(np.mean([r["rank_true"] for r in records])),
        "mean_entropy": float(np.mean([r["entropy"] for r in records])),
        "permutation_p_value": p_value,
        "permutation_null_mean": float(null.mean()),
        "language_control": {"prompt": "INSTRUCTION: open the", "top1": control_top,
                             "top1_prob": ctrl[control_top]},
        "leakage_control": "world instances are random per seed and absent from the LM corpus",
    }


def agent_experience_probe(cfg: OriginConfig, parser: Any, world_name: str = "causal",
                           seeds: list[int] | None = None, max_steps: int = 80) -> dict[str, Any]:
    """Measure semantic knowledge before vs after experience and test transfer.

    Facts stored from one world should not be accurate for another world: that
    is the leakage control for instance-specific knowledge.
    """
    from .evaluator import build_agent, run_episode

    seeds = seeds or cfg.seed_splits["heldout"]
    rows = []
    stored_by_seed: dict[int, set[tuple[str, str]]] = {}
    truth_by_seed: dict[int, set[tuple[str, str]]] = {}
    for seed in seeds:
        world = make_world(world_name, seed)
        agent = build_agent("origin", cfg, world, parser, 0)
        obs = world.reset()
        agent.reset(obs)
        before = len(agent.memory.semantic.facts) if agent.memory else 0
        res = run_episode(world, agent, max_steps=max_steps)
        facts = list(agent.memory.semantic.facts.values()) if agent.memory else []
        stored = {(f.subject, f.obj) for f in facts if f.relation == "increases" and f.confidence >= 0.5}
        truth = {(f"s{s}", f"d{d}") for d, cs in getattr(world, "controllers", {}).items() for s in cs}
        stored_by_seed[seed] = stored
        truth_by_seed[seed] = truth
        rows.append({
            "seed": seed, "success": res.success, "steps": res.steps,
            "facts_before": before, "facts_after": len(facts),
            "stored_pairs": sorted(stored), "true_pairs": sorted(truth),
            "precision": len(stored & truth) / max(1, len(stored)),
            "recall": len(stored & truth) / max(1, len(truth)),
        })
    # cross-world leakage control
    cross = []
    for a in seeds:
        for b in seeds:
            if a == b or not stored_by_seed[a]:
                continue
            cross.append(len(stored_by_seed[a] & truth_by_seed[b]) / max(1, len(stored_by_seed[a])))
    return {
        "world": world_name, "seeds": seeds,
        "episodes": rows,
        "facts_before_mean": float(np.mean([r["facts_before"] for r in rows])),
        "facts_after_mean": float(np.mean([r["facts_after"] for r in rows])),
        "precision_mean": float(np.mean([r["precision"] for r in rows])),
        "recall_mean": float(np.mean([r["recall"] for r in rows])),
        "cross_world_precision_mean": float(np.mean(cross)) if cross else 0.0,
        "within_world_precision_mean": float(np.mean([r["precision"] for r in rows])),
        "note": "before = fresh agent with no world experience; after = same agent at episode end",
    }


def run_all_probes(cfg: OriginConfig, out_dir: str | Path,
                   parser: Any = None, n_worlds: int = 12) -> dict[str, Any]:
    out = Path(out_dir)
    result: dict[str, Any] = {}
    ckpt = Path(cfg.lm_checkpoint)
    if ckpt.exists():
        model, vocab = _load_lm(ckpt, ckpt.parent / "vocab.json")
        result["lm_fact_probe"] = lm_fact_probe(model, vocab, n_worlds=n_worlds)
    if parser is None and ckpt.exists():
        from .language import InstructionParser
        parser = InstructionParser(ckpt, ckpt.parent / "vocab.json")
    result["agent_experience_probe"] = agent_experience_probe(cfg, parser)
    save_json(out / "knowledge_probe.json", result)
    return result
