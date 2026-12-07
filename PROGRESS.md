# PROGRESS.md - verified milestone log

Only verified evidence is recorded here. Commands and measured outputs are kept
so a resumed session can trust the state without re-deriving it.

## Environment (verified 2026-12-07)

- Workspace: `<workspace>`.
- Python 3.12.10; `torch 2.14.1+cpu`, `cuda available: False`; NumPy 2.5.4,
  Matplotlib 3.11.2, pytest 9.1.1.
- CPU: Intel i7-14700F, 20 cores / 28 logical processors.
- GPU present (NVIDIA RTX 4070-class, 12282 MiB) but the installed torch build is
  CPU-only, so the system runs on CPU. Code falls back automatically.

## Milestones

### M1 - Language acquisition (verified)
- Implemented controlled compositional grammar (4 world families, held-out
  adjective-noun pairs only in the test split), tokenizer, 4-layer/128-dim
  decoder-only transformer, masked next-token training, constrained decoder,
  instruction parser and audits.
- Final run (`artifacts/lm/checkpoint.pt`, `artifacts/lm/metrics.json`):
  - dev: loss 4.6e-5, ppl 1.00005, exact match 1.000, token acc 1.000
  - test (held-out compositions): loss 0.0201, ppl 1.020, exact match 0.953,
    token acc 0.994
  - leakage audit: `ok=true`, 0 forbidden hits, 0 held-out overlaps
  - ignorance probe: mean entropy 0.41 nats, mean top-1 0.79; language control
    entropy 0.0009. Gate L3 (entropy > 2.0) is therefore FAILED as written and
    will be reported as such.
- Parser correctly parses world instructions in all four families, including
  the three-clause multistep instruction.

### M2 - Worlds (verified)
- `gridnav`, `relations`, `causal`, `multistep` are deterministic per seed,
  partially observable and expose only public observation keys. Layouts are
  regenerated until the task is solvable.
- Pure adapters encode observations for the world model without holding world
  state.

### M3 - Cognitive modules (verified)
- Four memory systems with provenance, consolidation, belief revision and JSON
  persistence.
- Ensemble world model with replay and epistemic variance; Beta-Bernoulli causal
  hypotheses; bounded uncertainty-penalized rollout planner; executive
  workspace with goals, attention, metacognition, budgets and reflection.

### M4 - Closed loop + tests (verified)
- `OriginAgent` closed loop and four ablations (`memory`, `imagination`,
  `world_model`, `online`), plus random/reactive/language-only baselines.
- `python -m pytest tests -q` -> 29 passed.
- Dev cold-start (2 dev seeds, all 4 worlds, all 8 conditions):
  - origin succeeds 2/2 in every world.
  - `origin_no_memory` succeeds 0/2 in gridnav and multistep (dies / cannot
    track the map).
  - `origin_no_world_model` succeeds 0/2 in causal (80 steps), origin 2/2 in
    4.0 steps.
  - random succeeds 0/2 in gridnav; reactive 1/2; language-only 1/2.
  - imagination ablation matches origin on success in this small sample (null
    outcome effect); relations ablations are also null.

## Open issues

- Ignorance gate L3 fails as written (ignorance probe entropy 0.412 < 2.0).
- Calibration gate S6 fails (ORIGIN ECE 0.25-0.53; only relations <= 0.30).
- Imagination and online-learning ablations show null outcome effects.
- Relations world is easy even for random actions; its ablations are null.
- Causal success is saturated except for the world-model ablation; steps are the
  informative metric.

## M5 - Held-out cold-start (verified)

- Command: `origin eval --suite coldstart --heldout` (final rerun after the
  seed-leak fix; 160 raw episodes, 32 aggregate rows, n=5).
- ORIGIN success 1.00 in every world. `origin_no_memory` 0.00 in gridnav and
  multistep. `origin_no_world_model` 0.00 in causal (ORIGIN 1.00, 4.6 steps).
- Random: gridnav 0.20, multistep 0.00, relations 1.00, causal 1.00 (10.2 steps).
- Language-only: gridnav 0.40, multistep 0.00, causal 1.00 (10.2 steps).
- Imagination ablation equals ORIGIN everywhere; online ablation equals ORIGIN
  on success but has higher causal prediction error (0.512 vs 0.284).
- Artifacts: `artifacts/aggregate_heldout_coldstart.json`,
  `artifacts/raw_heldout_coldstart.jsonl`, `artifacts/plot_heldout_coldstart.png`.

## M6 - Continual learning (verified)

- Command: `origin eval --suite continual --heldout` (600 raw episodes).
- ORIGIN retention 1.00 in all four families after re-testing phase 0;
  `origin_no_memory` retention 0.00 in gridnav/multistep; no positive transfer
  anywhere; `origin_no_online` equals ORIGIN retention.
- Artifacts: `artifacts/continual_summary.json`,
  `artifacts/aggregate_continual.json`, `artifacts/raw_continual.jsonl`.

## M7 - Delivery and audit (verified)

- `pip install -e .` succeeds; `origin --help` exposes train-lm/eval/demo/verify/
  report; demos succeed in all four worlds (`artifacts/demo_*.txt`).
- `origin verify`: 6/6 engineering checks pass (leakage audit, world
  determinism, observation whitelist, LM resource bound, closed-loop smoke,
  checkpoint round-trip).
- Resource measurement: held-out cold-start matrix 12.45 s wall, 327.7 MB peak
  RSS on CPU.
- Adversarial audit found and removed a world-seed leak into agent provenance/
  RNG; the held-out matrix was rerun afterwards. No pretrained-weights or
  network references exist in `origin/` (ripgrep over the package).
- `RESULTS.md` maps all 20 gates to commands/artifacts; L3 and S6 are recorded
  as FAILED.

## M8 - Checkpoints and imagination audit (verified)

- Per-experiment checkpoints added and generated: 100 cold-start and 80
  continual agent checkpoints (memory, world model, causal hypotheses, metadata)
  under `artifacts/checkpoints*`; loadable via `OriginAgent.load`.
- Dev-only planner tuning (`tools/imagination_tuning.py`): five settings across
  thresholds 0.5/0.0/-0.5, 8/16/32 rollouts per call, budgets 32/64. Imagination
  produced at most 2 action overrides per episode and never improved success or
  steps over the no-imagination ablation. H5 is unsupported; the architecture
  requirement is explicitly UNMET (see RESULTS.md).
- Final matrices rerun on the final code with checkpoints enabled; results
  unchanged. Resource measurement: 12.79 s, 327.8 MB peak RSS.

## M9 - Delayed-hazard task (verified, null)

- Added `hazard` world: multistep grid with visible slime cells whose energy
  cost (3 of 6) is only felt later; `HazardAdapter` predicts energy alongside
  the grid dynamics.
- Dev tuning over slime count (4/6/8), energy (6/9), planner rollouts (8/32) and
  hazard penalty (1.5/6.0), including exploration-mode imagination: no setting
  beat the no-imagination ablation (best 0.50 vs 0.50; harder settings 0.00).
- Frozen config (slime=4, energy=6, planner defaults) and ran 5 held-out seeds
  x 8 conditions: all conditions 0.00 success; ORIGIN 33.4 steps vs
  no-imagination 29.0. Artifacts: `aggregate_hazard_heldout.json`,
  `raw_hazard_heldout.jsonl`, `protocol_hazard_heldout.json`, hazard
  checkpoints.
- Conclusion: H5 remains unsupported and the imagination requirement remains
  UNMET. Recorded in RESULTS.md; no claim of success.
- Main four-world cold-start and continual matrices were re-run after the
  hazard changes and are byte-identical in aggregate metrics (verified by
  diffing aggregate JSON), so earlier tables remain valid.
- 26 tests pass; `origin verify` 6/6.

## M10 - Non-lethal continuous hazard (verified, null)

- Hazard made non-lethal (energy clamps at 0, episode continues) and
  `energy_remaining` recorded per episode and aggregated.
- Dev tuning on [100,101] over slime 4/6, planner depth 3/5/7, 8/32 rollouts per
  call and hazard penalties 1.5/6.0: energy remaining identical for ORIGIN and
  the no-imagination ablation in every setting; 0-1 action overrides.
- Frozen default config, 5 held-out seeds (`hazard_continuous_heldout`):
  ORIGIN success 0.60 +/- 0.24 vs no-imagination 0.40 +/- 0.24, steps 60.8 vs
  66.2, **energy remaining 0.6 vs 0.6**. The success gap is one seed (200), not
  a robust effect. Requirement remains UNMET; reported in RESULTS.md.

1. Keep the frozen protocol; any future change requires a new held-out run and an explicit note in RESULTS.md.
2. Imagination remains an unmet requirement; a future design would need a hazard learnable early enough to change the plan.

## M11 - Critical architecture audit and scientific probes (verified)

- `AUDIT.md` classifies every decision path. Verdict: hybrid symbolic-neural
  agent. Learned: language, map contents, memory, ensemble dynamics, causal
  posteriors, procedural statistics. Hand-authored: per-world controllers,
  goal-satisfaction semantics, adapters, confidence formulas, imagination
  reward, strategy modes.
- The causal S4/H4 evidence is **withdrawn**: a trace shows the task is solved
  by pressing every switch; the no-world-model ablation fails by repeating one
  partially-effective switch. The numbers remain, the interpretation does not.
- Imagination is budget-starved (one planner call consumes the episode budget)
  and threshold-gated; recorded in the audit.
- `origin probe` (L3 investigation; entropy gate stays FAILED):
  - LM fact probe over 12 randomized worlds: mean p(true)=0.321 vs best wrong
    0.591; top-1 0.417 (chance 0.167); permutation p=0.946 -> no association
    with truth, no leakage.
  - Agent experience: 0 facts before, 4.2 after; precision 1.00, recall 0.96;
    cross-world precision 0.278 (instance-specific, not leaked).
- `origin calibrate` (S6 investigation; raw gate stays FAILED): per-world Platt
  fitted on dev only reduces pooled held-out ECE from 0.431 to 0.101; all worlds
  <= 0.20. Global isotonic: 0.110. Caveat: held-out ORIGIN accuracy is 1.0, so
  calibration is assessed on saturated outcomes.
- `PREREGISTRATION.md` freezes two fresh-seed experiments (P1 planning vs
  matched baselines; P2 online learning acquisition/retention/adaptation/
  transfer) with falsification criteria. Not yet executed.
- 29 tests pass; `origin verify` 6/6.

## M12 - Unified engine first implementation (verified, negative)

- v1 preserved: git tag `v1-hybrid`; `OriginAgent` unchanged.
- Added `origin/unified.py`: one engine with no world-name dispatch. Generic
  observation/action featurizer, ensemble world model over generic features,
  remembered transition graph, schema-generic goal vectors with proximity
  grounding, spatial map only when the observation has a `view`, novelty-based
  exploration, skill reuse and uncertainty-scaled planning budgets.
- Added unified conditions to the evaluator and two tests (no `world_name` in
  the class source; runs in all four worlds; schema-generic grounding).
- Fresh-seed evaluation [300..304], 5 seeds, 9 conditions, 4 worlds, 87.5 s
  (`artifacts/aggregate_unified_fresh.json`):
  - gridnav: unified 0.20, no-world-model 0.40, random 0.40, origin-v1 1.00.
  - relations: unified 0.20, no-world-model 0.80, origin-v1 1.00.
  - causal: unified 0.00, no-world-model 1.00, origin-v1 1.00.
  - multistep: unified 0.00, no-imagination 0.20, origin-v1 0.80.
- Interpretation: the unified engine does not develop competitive capabilities;
  learned model + imagination hurt in three of four worlds. The hybrid's
  performance came from authored controllers. Central question: negative for
  this implementation.
- P1/P2 remain **not executed**: the v2 task suite and a competent unified
  agent do not exist yet; running them would yield an all-zero uninformative
  matrix. Preregistration unchanged.
- 31 tests pass; `origin verify` 6/6.

## M13 - v2 environments and preregistered P1 (verified, negative)

- Added `gridnav_v2` (navigation + delayed energy hazard), `multistep_v2`
  (multistep + delayed hazard) and `causal_v2` (3-press budget, wrong presses
  drain the target door).
- Executed P1 exactly once on fresh seeds [300..304]: 75 episodes, 5 conditions
  x 3 tasks x 5 seeds (`artifacts/p1_*`).
  - gridnav_v2: random/reactive/memory_only 0.40, model_1step 0.20,
    model_multistep 0.00 (583 rollouts).
  - multistep_v2: all 0.00.
  - causal_v2: all 0.00.
- Planning hypothesis **rejected** by its preregistered criterion; more
  imagination was worse. Diagnosis in RESULTS.md: goal grounding, planner
  arbitration and exploration dominate; transition error is small.
- Protocol amendment recorded: planner forward passes measured, not hard-capped
  at 2x.
- P2 not executed: no persistent-agent phase runner yet, and causal_v2 shows no
  acquisition signal (all conditions 0.00). Exact blocker stated in RESULTS.md.
- 33 tests pass; `origin verify` 6/6.

## M14 - v3 protocol, oracle and persistent P2 runner (verified)

- New branch `v3`; v1 tagged `v1-hybrid`; all v2 code and negative artifacts
  preserved.
- `V3_PROTOCOL.md` frozen before tuning: dev [100,101], validation [150,151],
  held-out [400..419] (20 paired seeds), budgets, conditions, gates and the
  two-revision limit.
- `origin/oracle.py`: evaluator-only solvability oracle. Tested on v2
  worlds/seeds; a test asserts it is not imported by the agent modules.
- `origin/p2.py`: persistent-agent P2 runner (acquire A up to 3 attempts,
  retain A, adapt B with changed rules, transfer C to another task family) with
  `frozen`, `online` and `online_no_replay` conditions and `no_replay` support
  in the unified engine.
- P2 dev smoke (2 dev seeds, 60-step cap, not held-out): acquire/retain/adapt
  success 0.00 for all conditions (causal_v2 gives no acquisition signal in
  this agent); transfer_C 0.50 for online and online_no_replay vs 0.00 frozen.
  n=2, so this is not evidence of transfer.
- Full P2 held-out run (20 seeds) is **not yet executed**.
- 34 tests pass.

## Next actions

1. Execute remediation steps 1-4 of `AUDIT.md`: unified model-based control,
   learned goal grounding, learned representations, cross-world transfer.
2. Then run the preregistered P1/P2 experiments on fresh seeds [300..304].
3. Keep the withdrawn S4, the null imagination result and the failed L3/S6
   gates explicit until new evidence replaces them.
