"""Unit / integration tests for ORIGIN v1 (pytest)."""
from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import pytest
import torch

from origin.agent import OriginAgent, RandomAgent, keyword_parse
from origin.config import LMConfig, MemoryConfig, OriginConfig, PlannerConfig, WorldModelConfig, default_config
from origin.evaluator import build_agent, run_episode
from origin.executive import ExecutiveWorkspace
from origin.imagination import RolloutPlanner
from origin.language import (EOS, HELDOUT_PAIRS, InstructionParser, TinyTransformer, Vocab,
                             allowed_next, build_dataset, encode_example, evaluate_lm, example_text,
                             generate_corpus, generate_ids, leakage_audit, parse_tag_tokens,
                             serialize_clauses)
from origin.memory import MemoryManager
from origin.worldmodel import CausalHypotheses, EnsembleWorldModel
from origin.worlds import GridAdapter, make_world


# ---------------------------------------------------------------------------
# Language
# ---------------------------------------------------------------------------

def test_corpus_compositional_split():
    train = generate_corpus(200, "train", 1)
    test = generate_corpus(100, "test", 2)
    for ex in train:
        assert not any(f"{c} {o}" in ex["text"] for c, o in HELDOUT_PAIRS)
    assert any(any(f"{c} {o}" in ex["text"] for c, o in HELDOUT_PAIRS) for ex in test)


def test_tag_roundtrip():
    clauses = [{"goal": "reach", "target": "gem", "color": "red"},
               {"goal": "open", "target": "door", "color": "blue"}]
    tags = serialize_clauses(clauses)
    assert parse_tag_tokens(tags) == clauses


def test_vocab_and_dataset():
    exs = generate_corpus(40, "train", 3)
    vocab = Vocab.build([example_text(e) for e in exs])
    ds = build_dataset(exs, vocab, 96)
    assert ds["x"].shape[0] == 40 and ds["x"].shape[1] == 96
    # labels are next-token aligned: for each row, non-masked labels equal x shifted by one
    y = ds["y"][0]
    x = ds["x"][0]
    idx = (y != -100).nonzero().flatten()
    assert len(idx) > 0
    for i in idx:
        assert int(y[i]) == int(x[i + 1])


def test_constrained_schema():
    allowed = allowed_next(["<goal=reach>"], EOS)
    assert "<target=gem>" in allowed and "<goal=open>" not in allowed
    allowed = allowed_next(["<goal=reach>", "<target=gem>", "<color>".replace(">", "=red>")], EOS)
    assert EOS in allowed and ";" in allowed


def test_lm_learns_tiny_batch():
    exs = generate_corpus(10, "train", 4)
    vocab = Vocab.build([example_text(e) for e in exs])
    cfg = LMConfig(d_model=32, n_layers=2, n_heads=2, d_ff=64, max_len=96, dropout=0.0)
    ds = build_dataset(exs, vocab, 96)
    model = TinyTransformer(len(vocab.itos), cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    for _ in range(220):
        logits = model(ds["x"])
        loss = torch.nn.functional.cross_entropy(
            logits.reshape(-1, logits.shape[-1]), ds["y"].reshape(-1), ignore_index=-100)
        opt.zero_grad(); loss.backward(); opt.step()
    assert float(loss.item()) < 0.1


def test_leakage_audit(tmp_path: Path):
    for split, n, seed in [("train", 100, 1), ("test", 50, 2)]:
        exs = generate_corpus(n, split, seed)
        (tmp_path / f"corpus_{split}.jsonl").write_text(
            "\n".join(json.dumps(e) for e in exs), encoding="utf-8")
    audit = leakage_audit(tmp_path)
    assert audit["ok"], audit["issues"]


# ---------------------------------------------------------------------------
# Memory
# ---------------------------------------------------------------------------

def test_memory_retrieval_and_persistence(tmp_path: Path):
    cfg = MemoryConfig(episodic_capacity=10, consolidation_threshold=2)
    mem = MemoryManager(cfg)
    mem.record({"observed_fact": {"subject": "s1", "relation": "opens", "object": "d0"}},
               provenance={"source": "test"})
    mem.record({"observed_fact": {"subject": "s1", "relation": "opens", "object": "d0"}},
               provenance={"source": "test"})
    mem.semantic.observe("s1", "opens", "d0")
    got = mem.retrieve("s1 opens d0")
    assert got["episodes"] and got["facts"]
    path = tmp_path / "mem.json"
    mem.save(path)
    mem2 = MemoryManager.load(cfg, path)
    assert len(mem2.episodic.items) == 2
    assert mem2.semantic.query("s1")[0].confidence > 0.5


def test_belief_revision_lowers_confidence():
    mem = MemoryManager(MemoryConfig())
    mem.semantic.observe("s2", "opens", "d1")
    before = mem.semantic.query("s2")[0].confidence
    mem.semantic.contradict("s2", "opens", "d1")
    after = mem.semantic.query("s2")[0].confidence
    assert after < before


def test_consolidation():
    mem = MemoryManager(MemoryConfig(consolidation_threshold=2))
    for _ in range(3):
        mem.record({"observed_fact": {"subject": "s0", "relation": "opens", "object": "d2"}},
                   provenance={"source": "test"})
    promoted = mem.consolidate()
    assert promoted >= 1
    assert mem.semantic.query("s0")


def test_working_memory_capacity():
    mem = MemoryManager(MemoryConfig(working_capacity=3))
    for i in range(10):
        mem.working.add(f"item {i}", salience=float(i))
    assert len(mem.working.items) == 3
    attended = mem.working.attend()
    assert abs(sum(w for _, w in attended) - 1.0) < 1e-6


# ---------------------------------------------------------------------------
# World model / imagination
# ---------------------------------------------------------------------------

def test_ensemble_learns_linear_function():
    cfg = WorldModelConfig(ensemble_size=3, hidden=32, lr=1e-2, batch_size=32)
    wm = EnsembleWorldModel(2, 1, cfg, task="regression", seed=0)
    rng = np.random.RandomState(0)
    for _ in range(200):
        x = rng.randn(2).astype(np.float32)
        y = np.array([x[0] + 2 * x[1]], dtype=np.float32)
        wm.observe(x, y)
        wm.update(steps=2)
    pred, unc = wm.predict(np.array([1.0, 1.0], dtype=np.float32))
    assert abs(float(pred[0]) - 3.0) < 0.5
    assert float(unc[0]) >= 0.0


def test_causal_hypotheses_identify_controller():
    h = CausalHypotheses(3, 2)
    req = np.array([1.0, 1.0], dtype=np.float32)
    for _ in range(6):
        h.observe(1, np.array([0.0, 0.0]), np.array([1.0, 0.0]), req)
        h.observe(0, np.array([0.0, 0.0]), np.array([0.0, 0.0]), req)
    assert h.best_switch(0) == 1
    assert h.counterfactual_charge(1, np.array([0.0, 0.0]), req)[0] == 1.0


def test_planner_prefers_high_reward_low_uncertainty():
    planner = RolloutPlanner(max_depth=2, branching=3, max_rollouts=20, uncertainty_penalty=1.0)

    def dynamics(state, action):
        if action == "good":
            return state + 1, 0.1, {"r": 2.0}
        return state + 1, 2.0, {"r": 3.0}

    def reward(state, info):
        return info["r"]

    plan = planner.plan(0, dynamics, reward, lambda s: ["good", "risky"])
    assert plan.actions[0] == "good"


# ---------------------------------------------------------------------------
# Worlds
# ---------------------------------------------------------------------------

def test_worlds_deterministic_and_public():
    allowed = {"world", "instruction", "view", "entities", "inventory", "last_action",
               "feedback", "available_actions", "t"}
    for name in ["gridnav", "relations", "causal", "multistep"]:
        a = make_world(name, 42).reset()
        b = make_world(name, 42).reset()
        assert a["view"] == b["view"] if name in ("gridnav", "multistep") else True
        assert set(a) <= allowed
        assert "seed" not in a and "wiring" not in a
        assert not any(ch.isdigit() for ch in a["instruction"])


def test_grid_path_integration_and_adapter():
    w = make_world("gridnav", 5)
    obs = w.reset()
    a = build_agent("origin", default_config(), w, None, seed=0)
    a.reset(obs)
    start = a.pos
    # force a successful move if possible
    for act in obs["available_actions"]:
        if act.startswith("move"):
            nxt, r, done, info = w.step(act)
            a.observe(obs, act, nxt, r, done)
            break
    assert len(a.map) >= 9  # local view was integrated


def test_relations_world_goal_reachable():
    w = make_world("relations", 7)
    obs = w.reset()
    assert any("place" not in a for a in obs["available_actions"])
    w2 = make_world("relations", 8)
    obs2 = w2.reset()
    # pick the target then place with the instruction's relation/ref
    target = w2.target
    ref = w2.ref
    w2.step(f"pick {target.id}")
    w2.step(f"place {target.id} {w2.relation} {ref.id}")
    assert w2.success()


# ---------------------------------------------------------------------------
# Agent / evaluator
# ---------------------------------------------------------------------------

def test_agent_closed_loop_and_ablation():
    cfg = default_config()
    for name in ["gridnav", "relations", "causal", "multistep"]:
        w = make_world(name, 11)
        a = build_agent("origin", cfg, w, None, seed=0)
        res = run_episode(w, a, max_steps=25)
        assert res.steps <= 25
        assert 0.0 <= res.confidence <= 1.0
        assert len(a.episode_actions) == res.steps


def test_ablation_flags():
    cfg = default_config()
    w = make_world("causal", 3)
    a = build_agent("origin_no_world_model", cfg, w, None, seed=0)
    assert a.wm is None
    b = build_agent("origin_no_imagination", cfg, w, None, seed=0)
    assert b.use_imagination is False and b.wm is not None
    c = build_agent("origin_no_memory", cfg, w, None, seed=0)
    assert c.memory is None


def test_evaluator_does_not_pass_world_to_agent():
    w = make_world("gridnav", 1)
    a = build_agent("origin", default_config(), w, None, seed=0)
    seen = []
    original = a.reset
    def spy(obs):
        seen.append(type(obs))
        return original(obs)
    a.reset = spy
    run_episode(w, a, max_steps=3)
    assert seen and seen[0] is dict


def test_agent_checkpoint_roundtrip(tmp_path: Path):
    cfg = default_config()
    w = make_world("causal", 9)
    a = build_agent("origin", cfg, w, None, seed=0)
    obs = w.reset(); a.reset(obs)
    for _ in range(5):
        act = a.act(obs)
        nxt, r, done, info = w.step(act)
        a.observe(obs, act, nxt, r, done)
        obs = nxt
        if done:
            break
    a.save(tmp_path)
    b = build_agent("origin", cfg, make_world("causal", 9), None, seed=0)
    b.load(tmp_path)
    assert b.memory.semantic.facts.keys() == a.memory.semantic.facts.keys()
    assert b.hyp is not None and a.hyp is not None
    assert np.allclose(b.hyp.alpha, a.hyp.alpha)


def test_random_agent_runs():
    w = make_world("gridnav", 2)
    obs = w.reset()
    a = RandomAgent(obs["available_actions"], seed=0)
    a.reset(obs)
    res = run_episode(w, a, max_steps=10)
    assert res.steps == 10


def test_baseline_action_stream_deterministic():
    def stream() -> list[str]:
        w = make_world("gridnav", 9)
        a = RandomAgent(w.action_space, seed=3)
        obs = w.reset()
        a.reset(obs)
        acts = []
        for _ in range(10):
            act = a.act(obs)
            acts.append(act)
            obs, _, done, _ = w.step(act)
            if done:
                break
        return acts
    assert stream() == stream()


def test_calibration_synthetic():
    from origin.calibration import isotonic_apply, isotonic_fit, platt_apply, platt_fit
    rng = np.random.RandomState(0)
    conf = rng.uniform(0.2, 0.9, size=400)
    true_p = 1.0 / (1.0 + np.exp(-(4.0 * conf - 2.0)))
    outcome = (rng.uniform(size=400) < true_p).astype(float)
    kx, ky = isotonic_fit(conf, outcome)
    fitted = isotonic_apply(kx, ky, conf)
    assert np.all(np.diff(ky) >= -1e-9)
    assert float(np.mean(abs(fitted - outcome))) <= float(np.mean(abs(conf - outcome))) + 0.05
    a, b = platt_fit(conf, outcome)
    p = platt_apply(a, b, conf)
    def logloss(q):
        q = np.clip(q, 1e-6, 1 - 1e-6)
        return float(-np.mean(outcome * np.log(q) + (1 - outcome) * np.log(1 - q)))
    assert logloss(p) < logloss(conf)


def test_lm_fact_probe_random_model():
    from origin.language import TinyTransformer, Vocab, generate_corpus, example_text
    from origin.probes import lm_fact_probe
    exs = generate_corpus(50, "train", 1)
    vocab = Vocab.build([example_text(e) for e in exs])
    cfg = LMConfig(d_model=32, n_layers=2, n_heads=2, d_ff=64, max_len=96)
    model = TinyTransformer(len(vocab.itos), cfg)
    out = lm_fact_probe(model, vocab, n_worlds=6, n_permutations=100)
    assert out["n_worlds"] == 6
    assert 0.0 <= out["permutation_p_value"] <= 1.0
    assert out["chance_accuracy"] > 0


def test_agent_experience_probe_one_seed():
    from origin.probes import agent_experience_probe
    cfg = default_config()
    out = agent_experience_probe(cfg, None, world_name="causal", seeds=[300], max_steps=12)
    assert out["facts_before_mean"] == 0.0
    assert len(out["episodes"]) == 1


def test_unified_engine_has_no_world_dispatch_and_runs():
    import inspect
    from origin.unified import UnifiedAgent
    src = inspect.getsource(UnifiedAgent)
    assert "world_name" not in src
    cfg = default_config()
    for name in ["gridnav", "relations", "causal", "multistep"]:
        w = make_world(name, 3)
        a = build_agent("unified", cfg, w, None, 0)
        res = run_episode(w, a, max_steps=5)
        assert res.steps <= 5


def test_unified_goal_grounding_is_schema_generic():
    from origin.unified import GenericFeaturizer, clause_satisfied
    f = GenericFeaturizer()
    obs = {"view": [["empty"] * 3, ["empty", "gem:red", "empty"], ["empty"] * 3],
           "entities": [], "inventory": [], "instruction": "", "available_actions": [],
           "feedback": ""}
    tokens = f.obs_tokens(obs)
    assert clause_satisfied({"goal": "reach", "target": "gem"}, tokens)
    assert clause_satisfied({"goal": "reach", "target": "gem", "color": "red"}, tokens)
    assert not clause_satisfied({"goal": "reach", "target": "gem", "color": "blue"}, tokens)


def test_v2_worlds_exist_and_run():
    from origin.oracle import oracle_check
    for name in ["gridnav_v2", "multistep_v2", "causal_v2"]:
        for seed in [300, 301, 302]:
            w = make_world(name, seed)
            obs = w.reset()
            assert "instruction" in obs and obs["available_actions"]
            assert not any(ch.isdigit() for ch in obs["instruction"])
            assert oracle_check(w)["solvable"], (name, seed, oracle_check(w))


def test_oracle_is_not_imported_by_agents():
    import inspect
    from origin import agent, unified
    for mod in (agent, unified):
        src = inspect.getsource(mod)
        assert "oracle" not in src.lower()


def test_causal_v2_press_budget():
    w = make_world("causal_v2", 1)
    w.reset()
    done = False
    for _ in range(4):
        obs, reward, done, info = w.step("press s0")
    assert done
    assert w.presses_used <= w.press_budget


def test_hazard_world_and_adapter():
    from origin.worlds import HazardAdapter
    w = make_world("hazard", 3)
    obs = w.reset()
    assert obs["max_energy"] == w.max_energy and "energy" in obs
    assert w.slime_cells
    a = w.adapter()
    assert isinstance(a, HazardAdapter) and a.name == "hazard"
    x = a.encode(obs, "move north")
    y = a.target(obs, "move north", obs)
    assert x.shape[0] == a.input_dim and y.shape[0] == a.output_dim
    dec = a.decode(np.zeros(a.output_dim))
    assert "energy" in dec and "center" in dec


def test_hazard_agent_episode():
    w = make_world("hazard", 4)
    a = build_agent("origin", default_config(), w, None, seed=0)
    res = run_episode(w, a, max_steps=10)
    assert res.steps <= 10
    assert 0.0 <= res.confidence <= 1.0


def test_experiment_checkpoints_saved(tmp_path: Path):
    from origin.experiments import run_coldstart
    cfg = default_config()
    run_coldstart(cfg, tmp_path, None, worlds=["causal"], conditions=["origin"],
                  seeds=[0], max_steps=10, tag="t")
    ckpt = tmp_path / "checkpoints" / "t" / "causal" / "origin" / "0"
    assert (ckpt / "agent_meta.json").exists()
    assert (ckpt / "world_model.pt").exists()


def test_keyword_parser():
    c = keyword_parse("open the red door")
    assert c[0]["goal"] == "open" and c[0]["color"] == "red"
    c = keyword_parse("pick up the blue key")
    assert c[0]["goal"] == "pickup"
