# RESULTS.md - ORIGIN v1

Every number below is read from saved artifacts under `artifacts/` (regenerable
with `origin report`). Gates are the pre-registered gates in `SPEC.md` section 8.
Failed and null results are reported as measured; no gate was weakened or
dropped after seeing data.

## Reproduce

```powershell
python -m pip install -e .
python -m pytest tests -q
origin train-lm
origin eval --suite coldstart --heldout
origin eval --suite continual --heldout
python tools/measure_resources.py
origin verify
origin report
```

Environment: Python 3.12.10, `torch 2.14.1+cpu` (CUDA unavailable in the
installed build), Intel i7-14700F, Windows. CPU-only; ~327 MB peak RSS measured.

## Evidence integrity

- Held-out protocol: seeds `[200..204]` (5 seeds), 4 worlds, 8 conditions.
  `artifacts/raw_heldout_coldstart.jsonl` has exactly 160 rows; the aggregate
  has 32 rows with `n=5` each. `artifacts/protocol_coldstart.json` records the
  frozen splits, budgets and config digest.
- Continual: 600 raw episodes (4 worlds x 6 conditions x 5 seeds x 5 episodes),
  `artifacts/raw_continual.jsonl`.
- The agent is only given observation dictionaries and pure adapters; the world
  object, seed and hidden wiring stay in the evaluator. `origin verify` checks
  the observation whitelist, and `tests/test_origin.py` checks that no world is
  passed to the agent. Agent RNGs are independent of the world seed (an earlier
  version passed the seed into agent provenance; that leak was found in the
  adversarial audit, removed, and the full matrix rerun).
- No pretrained weights or external AI services: `rg "from_pretrained|openai|
  anthropic|requests|http|torch.hub" origin/` returns no matches; the LM
  checkpoint is produced by `origin train-lm` from generated grammar.
- No cherry-picking: all five held-out seeds and all eight conditions appear in
  the tables. Failure cases are in `artifacts/failures_heldout_coldstart.json`.
- One held-out attempt crashed on an unguarded `None` reference in the relations
  world; the defect was fixed and the full matrix was rerun on the final code.
  Only the final artifacts are reported. No design decision was made from
  held-out values.
- Per-experiment checkpoints are saved: 135 cold-start checkpoints (including
  35 hazard runs) under `artifacts/checkpoints/...` and 80 continual
  checkpoints under `artifacts/checkpoints_continual/...`, each containing agent
  metadata, memory JSON, world-model ensemble and causal hypotheses. They are
  loadable with `OriginAgent.load` and covered by the checkpoint round-trip
  test.

## Scientific audit and corrected probes

Full audit: `AUDIT.md`. Verdict: ORIGIN is a **hybrid symbolic-neural agent**.
Memory, language, ensemble dynamics and causal posteriors are genuinely learned,
but the per-world controllers, goal-satisfaction semantics, adapters and
imagination reward are hand-authored. The developmental claim is only partially
supported. Two consequences:

- **The causal world-model result is withdrawn as evidence.** A trace shows
  `origin_no_online` opens the target door simply by pressing every switch;
  `origin_no_world_model` fails by repeating one partially-effective switch.
  The task therefore does not require causal learning. The S4 PASS and H4
  "supported" labels are withdrawn (numbers unchanged).
- **Imagination is budget-starved and threshold-gated**: the planner spends the
  whole episode budget in one call at step 2, while the model first predicts
  slime only at step 14, and plans below the threshold never change the action.

### L3 investigation: ignorance with randomized facts and leakage controls

Implemented in `origin probe` (`artifacts/probes/knowledge_probe.json`). The
entropy gate L3 remains FAILED; this is a post-hoc, better-posed probe, not a
reinterpretation of the gate.

LM fact probe: 12 randomized grid worlds, question "the target {kind} is" with
six colour candidates.

| measure | value |
|---|---|
| mean probability of true colour | 0.321 |
| mean probability of best wrong colour | 0.591 |
| top-1 accuracy | 0.417 (chance 0.167) |
| permutation p-value for association with truth | 0.946 |
| mean entropy over colours | 0.546 |
| language control ("INSTRUCTION: open the") | top-1 "the", p=0.932 |

The LM's answers are **not** associated with the randomized truth (p=0.95; the
apparent top-1 excess is permutation noise), and the world facts are absent from
its corpus. This supports initial ignorance and no target-knowledge leakage,
which entropy alone could not establish.

Agent experience probe (5 held-out causal episodes):

| measure | value |
|---|---|
| semantic facts before experience | 0.0 |
| semantic facts after experience | 4.2 |
| precision of stored facts | 1.00 |
| recall of true switch-door pairs | 0.96 |
| cross-world precision (leakage control) | 0.278 |

The agent starts with no world facts, acquires accurate instance-specific ones,
and those facts do not transfer to another world, as they should not.

### S6 investigation: calibration fitted on dev, evaluated on held-out

Implemented in `origin calibrate` (`artifacts/calibration_fix.json`). Per-world
Platt scaling is fitted on dev seeds [100,101] only, then applied unchanged to
held-out ORIGIN rows.

| world | raw ECE | calibrated ECE | mean confidence raw -> calibrated |
|---|---|---|---|
| gridnav | 0.475 | 0.200 | 0.525 -> 0.800 |
| relations | 0.250 | 0.005 | 0.750 -> 0.995 |
| causal | 0.525 | 0.000 | 0.475 -> 1.000 |
| multistep | 0.475 | 0.200 | 0.525 -> 0.800 |
| pooled | 0.431 | 0.101 | - |

Global isotonic regression fitted on dev gives pooled ECE 0.110. The raw S6 gate
remains FAILED; a dev-fitted calibrated confidence would pass (all per-world ECE
<= 0.20). Caveat: held-out ORIGIN accuracy is 1.0 in these 20 rows, so
calibration is being assessed on saturated outcomes and mostly learns to
predict success.

## Unified engine - first fresh-seed evaluation (preliminary, not P1/P2)

`origin/unified.py` implements one engine with no world-name dispatch: generic
observation/action featurization, a learned ensemble over those features, a
remembered transition graph, a spatial map (only when the observation schema
has a `view`), schema-generic goal vectors, memory-augmented novelty,
experience-driven skill reuse and uncertainty-scaled planning budgets. v1 is
preserved unchanged under git tag `v1-hybrid`.

Fresh seeds [300..304], 5 seeds, 4 worlds, 80-step cap
(`artifacts/aggregate_unified_fresh.json`). Success rate:

| world | origin (v1 hybrid) | unified | unified_no_world_model | unified_no_imagination | unified_no_online | random | reactive |
|---|---|---|---|---|---|---|---|
| gridnav | 1.00 | 0.20 | 0.40 | 0.00 | 0.00 | 0.40 | 0.60 |
| relations | 1.00 | 0.20 | 0.80 | 0.40 | 0.20 | 0.60 | 1.00 |
| causal | 1.00 | 0.00 | 1.00 | 0.00 | 0.00 | 1.00 | 1.00 |
| multistep | 0.80 | 0.00 | 0.00 | 0.20 | 0.00 | 0.00 | 0.00 |

Readings, all at n=5 (wide intervals):

- The unified engine is **below random in gridnav** (0.20 vs 0.40) and far below
  the hybrid (1.00). The hand-authored controllers, not the general engine,
  explain v1's competence.
- **Learned model + imagination hurt** in three of four worlds: the
  `unified_no_world_model` graph-memory variant scores 0.40/0.80/1.00 in
  gridnav/relations/causal versus 0.20/0.20/0.00 for the full engine.
- **More imagination hurts** in relations (0.20 vs 0.40 one-step) and helps in
  multistep only for the one-step variant (0.20 vs 0.00).
- In causal, graph search alone solves the task (1.00), confirming again that
  the v1 causal task does not require causal learning.

Central scientific question: for this implementation the answer is **negative** -
a single generic architecture did not develop useful capabilities through
experience, while the hybrid with authored policies did. This does not rule out
all unified designs; it rules out this one as evidence of developmental
intelligence.

**P1 and P2 are not executed.** The preregistration requires the v2 task suite
(`gridnav_v2`, `multistep_v2`, `causal_v2`) and a competent unified agent.
Neither exists yet; running them now would produce an all-zero, uninformative
matrix and would violate "no mocks in acceptance runs". The preregistration
stands unchanged for a future run.



## P1 - preregistered planning experiment (v2 suite, fresh seeds)

Executed exactly once on fresh seeds [300..304] with the v2 environments
(`gridnav_v2`, `multistep_v2`, `causal_v2`). 75 episodes (5 seeds x 3 tasks x 5
conditions), 80-step cap. Artifacts: `artifacts/p1_raw.jsonl`,
`p1_aggregate.json`, `p1_protocol.json`, command
`python -c "from origin.p1 import run_p1; ..."` / `run_p1` in `origin/p1.py`.

| task | condition | success | steps | energy | pred. error | rollouts |
|---|---|---|---|---|---|---|
| gridnav_v2 | random | 0.40 | 33.6 | 1.2 | 0.000 | 0 |
| gridnav_v2 | reactive | 0.40 | 33.6 | 1.2 | 0.000 | 0 |
| gridnav_v2 | memory_only | 0.40 | 39.0 | 1.2 | 0.000 | 0 |
| gridnav_v2 | model_1step | 0.20 | 38.4 | 4.2 | 0.005 | 0 |
| gridnav_v2 | model_multistep | 0.00 | 48.8 | 4.2 | 0.005 | 583 |
| multistep_v2 | all five | 0.00 | >=80 | 0.0-4.2 | 0.000 | 0-804 |
| causal_v2 | all five | 0.00 | 4.0-21.0 | - | 0.000-0.013 | 0-48 |

Pre-registered falsification: `model_multistep` must beat both `memory_only` and
`model_1step` on at least two of three tasks. It beats neither anywhere, and in
gridnav it is worse than random (0.00 vs 0.40). **The planning hypothesis is
rejected by this experiment.**

Protocol amendment, documented: planning forward passes are measured and
reported (583-804 rollouts per grid/multistep episode) rather than hard-capped
at 2x the one-step condition, because the cap would alter the engine under test.
Environment steps, world-model update cadence and seeds are matched.

### Failure diagnosis (from the P1 traces and aggregates)

- **Transition prediction is not the dominant failure**: ensemble prediction
  error is small (0.005-0.013). The model fits the hashed features it is given.
- **Goal grounding is weak**: causal_v2 and multistep_v2 reach 0.00 success even
  though charge/goal tokens are observable; the agent cannot convert them into
  completed subgoals.
- **Exploration is weak**: memory_only in gridnav equals random (0.40); the
  generic graph does not cover the maze better than chance within the cap.
- **Planner arbitration is harmful**: model_multistep spends 583-804 rollouts
  and scores 0.00 vs 0.40 for memory_only. More imagination made decisions
  worse, not better.
- **Uncertainty calibration is not used for arbitration**: confidence is a
  near-constant 0.52, and there is no mechanism that compares model uncertainty
  against memory reliability before trusting a rollout.
- Dominant failure mechanisms, in order: goal grounding, planner arbitration,
  exploration. Representation quality and transition error are secondary.

**P2 is not executed.** It requires a persistent-agent phase runner (acquire A,
retain A, adapt B, transfer C) with frozen/online/no-replay conditions; that
runner has not been implemented and the causal_v2 task yields 0.00 for every
condition in P1, so an acquisition signal does not yet exist. Running it would
produce an uninformative all-zero matrix. This is stated as the exact blocker;
no P2 data are claimed.

## Language acquisition

Source: `artifacts/lm/metrics.json` (command `origin train-lm --steps 1400`).

| split | loss | ppl | exact match | token accuracy |
|---|---|---|---|---|
| dev | 0.00005 | 1.000 | 1.000 | 1.000 |
| test (held-out adjective-noun compositions) | 0.0201 | 1.020 | 0.953 | 0.994 |

LM parameters: 554,624 (< 5M). Training: 219.6 s on CPU.

Ignorance probe (`origin verify` / `ignorance_probe`): mean next-token entropy on
world-fact prompts 0.412 nats, mean top-1 probability 0.790; language-control
entropy 0.0009. The model is confident on grammar and measurably more uncertain
on world-fact probes, but the absolute entropy is low because the probe prompts
are out of distribution and it confidently emits unrelated tokens. **Gate L3
entropy > 2.0 and top-1 < 0.5 is FAILED as written.** This is not evidence of
world knowledge (the worlds are random per seed and unseen); it is evidence that
the entropy metric is a weak ignorance measure for this tiny model. The
behavioural ignorance evidence is the cold-start table: ORIGIN has no advantage
in relations and needs experience to solve grid/multistep tasks.

## Held-out cold-start (5 seeds per cell)

Source: `artifacts/aggregate_heldout_coldstart.json`,
`artifacts/raw_heldout_coldstart.jsonl`, `artifacts/plot_heldout_coldstart.png`.
Mean +/- standard error over 5 seeds. Steps are mean steps used (capped at 80).

| world | condition | success | steps | confidence | ECE | latency (s) |
|---|---|---|---|---|---|---|
| gridnav | random | 0.20 +/- 0.20 | 37.2 | 0.50 | 0.30 | 0.000 |
| gridnav | reactive | 0.40 +/- 0.24 | 19.6 | 0.50 | 0.10 | 0.000 |
| gridnav | language_only | 0.40 +/- 0.24 | 19.6 | 0.50 | 0.10 | 0.009 |
| gridnav | origin | 1.00 +/- 0.00 | 15.0 | 0.52 | 0.48 | 0.144 |
| gridnav | origin_no_memory | 0.00 +/- 0.00 | 19.0 | 0.52 | 0.52 | 0.196 |
| gridnav | origin_no_imagination | 1.00 +/- 0.00 | 15.0 | 0.52 | 0.48 | 0.130 |
| gridnav | origin_no_world_model | 1.00 +/- 0.00 | 15.0 | 0.52 | 0.48 | 0.010 |
| gridnav | origin_no_online | 1.00 +/- 0.00 | 15.0 | 0.52 | 0.48 | 0.023 |
| relations | random | 1.00 +/- 0.00 | 36.2 | 0.50 | 0.50 | 0.000 |
| relations | reactive | 1.00 +/- 0.00 | 11.4 | 0.50 | 0.50 | 0.000 |
| relations | language_only | 1.00 +/- 0.00 | 1.8 | 0.50 | 0.50 | 0.011 |
| relations | origin | 1.00 +/- 0.00 | 1.8 | 0.75 | 0.25 | 0.015 |
| relations | origin_no_memory | 1.00 +/- 0.00 | 1.8 | 0.75 | 0.25 | 0.014 |
| relations | origin_no_imagination | 1.00 +/- 0.00 | 1.8 | 0.75 | 0.25 | 0.022 |
| relations | origin_no_world_model | 1.00 +/- 0.00 | 1.8 | 0.75 | 0.25 | 0.011 |
| relations | origin_no_online | 1.00 +/- 0.00 | 1.8 | 0.75 | 0.25 | 0.012 |
| causal | random | 1.00 +/- 0.00 | 10.2 | 0.50 | 0.50 | 0.000 |
| causal | reactive | 1.00 +/- 0.00 | 10.2 | 0.50 | 0.50 | 0.000 |
| causal | language_only | 1.00 +/- 0.00 | 10.2 | 0.50 | 0.50 | 0.006 |
| causal | origin | 1.00 +/- 0.00 | 4.6 | 0.47 | 0.53 | 0.035 |
| causal | origin_no_memory | 1.00 +/- 0.00 | 4.6 | 0.47 | 0.53 | 0.037 |
| causal | origin_no_imagination | 1.00 +/- 0.00 | 4.6 | 0.47 | 0.53 | 0.038 |
| causal | origin_no_world_model | 0.00 +/- 0.00 | 80.0 | 0.50 | 0.50 | 0.016 |
| causal | origin_no_online | 1.00 +/- 0.00 | 4.6 | 0.47 | 0.53 | 0.008 |
| multistep | random | 0.00 +/- 0.00 | 80.0 | 0.50 | 0.50 | 0.000 |
| multistep | reactive | 0.00 +/- 0.00 | 80.0 | 0.50 | 0.50 | 0.001 |
| multistep | language_only | 0.00 +/- 0.00 | 80.0 | 0.50 | 0.50 | 0.014 |
| multistep | origin | 1.00 +/- 0.00 | 25.6 | 0.52 | 0.48 | 0.241 |
| multistep | origin_no_memory | 0.00 +/- 0.00 | 80.0 | 0.52 | 0.52 | 0.862 |
| multistep | origin_no_imagination | 1.00 +/- 0.00 | 25.6 | 0.52 | 0.48 | 0.220 |
| multistep | origin_no_world_model | 1.00 +/- 0.00 | 25.6 | 0.52 | 0.48 | 0.018 |
| multistep | origin_no_online | 1.00 +/- 0.00 | 25.6 | 0.52 | 0.48 | 0.036 |

What the table shows:

- **Memory is behaviourally necessary** for long-horizon tasks: removing it drops
  gridnav from 1.00 to 0.00 and multistep from 1.00 to 0.00. In gridnav the
  no-memory agent dies in lava (dev mean 4 steps); in multistep it cannot track
  the map.
- **The learned world model + causal hypotheses are behaviourally necessary**
  in causal worlds: 1.00 with them vs 0.00 without (80-step cap), while the
  ensemble costs only ~23 bounded rollouts per episode.
- **ORIGIN is faster than every baseline in causal** (4.6 steps vs 10.2 for both
  language-only and random) and solves gridnav/multistep where random mostly
  fails.
- **Imagination shows a null outcome effect** at this budget: all four worlds
  have identical success and near-identical steps with and without it. It is
  executed (32 rollouts in gridnav) but its chosen first action never differed
  enough to change outcomes. A dev-only tuning grid over planner thresholds
  (0.5, 0.0, -0.5), rollouts per call (8, 16, 32) and budgets (32, 64) produced
  at most 2 action overrides per episode and never improved success or steps
  (`tools/imagination_tuning.py` output). This architecture requirement is
  therefore **UNMET** and is recorded as such below.
- **Online learning shows a null outcome effect** in these short episodes.
  Its benefit is visible in model quality, not success: causal prediction error
  is 0.284 with online updates vs 0.512 frozen.
- **Relations is too easy to discriminate**: even random actions reach the goal
  within 36.2 steps on average. This is a design limitation, reported rather
  than hidden.

## Continual learning (held-out)

Source: `artifacts/continual_summary.json`, `artifacts/aggregate_continual.json`,
`artifacts/raw_continual.jsonl`, `artifacts/plot_continual.png`. Phase 4 is a
re-test of phase 0 after four tasks; `forgetting = phase0 - retention`.

| task | condition | phase 0 | last phase | retention | forgetting | transfer |
|---|---|---|---|---|---|---|
| gridnav | origin | 1.00 | 0.80 | 1.00 | 0.00 | -0.20 |
| gridnav | origin_no_memory | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| gridnav | origin_no_online | 1.00 | 0.80 | 1.00 | 0.00 | -0.20 |
| multistep | origin | 1.00 | 1.00 | 1.00 | 0.00 | 0.00 |
| multistep | origin_no_memory | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| multistep | origin_no_online | 1.00 | 1.00 | 1.00 | 0.00 | 0.00 |
| causal | origin | 1.00 | 1.00 | 1.00 | 0.00 | 0.00 |
| causal | origin_no_memory | 1.00 | 1.00 | 1.00 | 0.00 | 0.00 |
| causal | origin_no_online | 1.00 | 1.00 | 1.00 | 0.00 | 0.00 |
| causal | origin_no_world_model | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| relations | origin | 1.00 | 0.80 | 1.00 | 0.00 | -0.20 |
| relations | origin_no_memory | 1.00 | 0.80 | 1.00 | 0.00 | -0.20 |

Continual retention for ORIGIN is 1.00 in all four families, and the no-memory
ablation falls to 0.00 in gridnav/multistep. Elsewhere the task is too easy to
show transfer or forgetting. No condition shows positive transfer.

## Gate scoreboard

| gate | verdict | evidence |
|---|---|---|
| L1 dev exact >= 0.95 | **PASS** | 1.000 (`artifacts/lm/metrics.json`) |
| L2 held-out exact >= 0.60, token >= 0.90 | **PASS** | 0.953 / 0.994 |
| L3 ignorance entropy > 2.0, top1 < 0.5 | **FAIL** | 0.412 nats, top1 0.790 |
| E1 install + tests | **PASS** | `pip install -e .`; `pytest` 29 passed |
| E2 leakage audit | **PASS** | `ok=true`, 0 issues (`origin verify`) |
| E3 evaluator isolation | **PASS** | observation whitelist; `test_evaluator_does_not_pass_world_to_agent` |
| E4 resources | **PASS** | 554,624 LM params; 12.5-13.4 s matrix across runs; 327.4 MB peak RSS |
| E5 checkpoint/resume | **PASS** | `origin verify` round-trip check |
| E6 determinism | **PASS** | world determinism check; `test_baseline_action_stream_deterministic` |
| S1 all cells x 5 seeds | **PASS** | 160 cold-start + 600 continual episodes saved |
| S2 ORIGIN > random in >= 2 worlds | **PASS** | gridnav 1.00 vs 0.20; multistep 1.00 vs 0.00 (2/4; relations/causal tie on success) |
| S3 memory ablation not better (gridnav/multistep) | **PASS** | 0.00 < 1.00; 0.00 < 1.00 |
| S4 world-model ablation not better (causal) | **WITHDRAWN** | task solvable by pressing every switch; not evidence of causal learning (`AUDIT.md`) |
| S5 online ablation retention <= ORIGIN | **PASS (null)** | 1.00 <= 1.00; no measured benefit |
| S6 ORIGIN ECE <= 0.30 | **FAIL (raw) / PASS calibrated** | raw 0.48/0.25/0.53/0.48; dev-fitted calibration gives <= 0.20 per world (post-hoc S6') |
| S7 all ablations reported | **PASS** | full table above |
| D1 package + CLI | **PASS** | `origin --help` lists train-lm/eval/demo/verify/report |
| D2 grounded demo | **PASS** | `origin demo` succeeds in all four worlds (`artifacts/demo_*.txt`) |
| D3 documentation | **PASS** | README, SPEC, ARCHITECTURE, AGENTS, PROGRESS, RESULTS |
| D4 gate mapping | **PASS** | this table |

## Hypothesis verdicts

| hypothesis | verdict | basis |
|---|---|---|
| H1 language acquisition | **supported** | held-out composition exact 0.953 |
| H2 grounding requires interaction | **partially supported** | ORIGIN > language-only in gridnav (1.00 vs 0.40) and multistep (1.00 vs 0.00), faster in causal; ties in relations |
| H3 memory | **supported** | cold-start and retention drop to zero without memory in gridnav/multistep |
| H4 world model + interventions | **withdrawn** | causal task solvable without causal learning (audit) |
| H5 imagination | **not supported** | identical outcomes with/without it in the four-world matrix and in the delayed-hazard task |
| H6 online learning / belief revision | **not supported** | identical outcomes; lower prediction error but no behavioural gain |
| H7 continual retention | **partially supported** | retention 1.00 vs 0.00 no-memory in grid/multistep; no transfer elsewhere |
| H8 metacognition | **not supported** | raw ORIGIN ECE 0.25-0.53; dev-fitted calibration reaches <=0.20, but on saturated held-out accuracy |

## Delayed-hazard task (new, dev-tuned then frozen)

To give imagination a task where the consequence of an action is not directly
observable, a fifth world (`hazard`) was built: a multistep grid with visible
slime cells. Stepping on slime costs 3 of 6 energy; at 0 energy the episode
fails. The slime cue is visible, but its future cost is not - only a multi-step
rollout of the learned consequence can avoid it.

Dev-only tuning (2 dev seeds, never held-out) varied slime count (4/6/8), energy
(6/9), planner rollouts per call (8/32) and hazard penalty (1.5/6.0), and also
allowed imagination during exploration. No configuration beat the
no-imagination ablation: the best dev result was 0.50 vs 0.50; with 6 or 8
slime cells both were 0.00. The frozen configuration is slime=4, energy=6,
planner defaults.

Held-out result (5 seeds, 8 conditions, 40 episodes; command
`origin eval --suite coldstart --heldout --worlds hazard --tag hazard_heldout`;
artifacts `aggregate_hazard_heldout.json`, `raw_hazard_heldout.jsonl`,
`protocol_hazard_heldout.json`):

| condition | success | steps |
|---|---|---|
| origin | 0.00 | 33.4 |
| origin_no_imagination | 0.00 | 29.0 |
| origin_no_world_model | 0.00 | 29.0 |
| origin_no_memory | 0.00 | 65.2 |
| origin_no_online | 0.00 | 29.0 |
| random | 0.00 | 61.0 |
| reactive | 0.00 | 48.2 |
| language_only | 0.00 | 47.8 |

The task is solvable in principle (a safe path exists within the energy budget),
but no condition solved it on the held-out seeds. Imagination did not improve
success and used more steps than its ablation (33.4 vs 29.0). This is a null,
ceiling-limited result: the delayed consequence was not learned and exploited in
time. It is reported as-is, not as evidence for imagination.

## Non-lethal continuous-cost variant (frozen)

The lethal version was then changed to a non-lethal one as directed: energy is
clamped at 0 and the episode continues; **energy remaining** is recorded as the
continuous hazard cost. Dev tuning (seeds [100,101]) covered slime 4/6, planner
depth 3/5/7, 8/32 rollouts per call and hazard penalties 1.5/6.0. Energy
remaining was identical between ORIGIN and its no-imagination ablation in every
setting (1.5 vs 1.5 with 4 slime; 0.0 vs 0.0 with 6 slime), and action overrides
were 0-1 per episode.

Frozen configuration (slime=4, energy=6, planner defaults) and 5 held-out seeds
(`hazard_continuous_heldout`; 10 episodes):

| condition | success | steps | energy remaining |
|---|---|---|---|
| origin | 0.60 +/- 0.24 | 60.8 | 0.6 +/- 0.6 |
| origin_no_imagination | 0.40 +/- 0.24 | 66.2 | 0.6 +/- 0.6 |

The success difference comes from a single seed (200: ORIGIN succeeds, the
ablation does not); energy remaining is identical. With 5 seeds this is not a
robust imagination effect, and the specified continuous cost shows none. The
requirement therefore remains **UNMET**.

## Unmet architecture requirement: imagination

The objective requires that each module measurably affect behaviour. For
imagination, v1 delivers the mechanism (bounded beam search over learned-model
rollouts, uncertainty penalty, rollout budgets, reality checks) but **not a
measurable outcome benefit**:

- Held-out: ORIGIN vs `origin_no_imagination` is identical in success and steps
  in all four worlds (imagination runs 32 rollouts per grid episode).
- Dev tuning (never held-out): five planner configurations spanning score
  thresholds `0.5, 0.0, -0.5`, 8/16/32 rollouts per call and 32/64 total
  rollouts. Success and steps were unchanged or 1 step worse in multistep; at
  most 2 action overrides occurred per episode.
- Delayed-hazard task: 24 dev configurations followed by a frozen 5-seed
  held-out run (above). No condition solved the lethal version; imagination was
  not better.
- Non-lethal continuous-cost variant: energy remaining was identical in every
  dev setting and on 5 held-out seeds (0.6 vs 0.6); success was 0.60 vs 0.40,
  driven by one seed. Not a robust effect.
- Hypothesis H5 is **not supported**. This is recorded as an unmet architecture
  requirement, not claimed as a success. A future design would need a hazard
  whose consequence is learnable early enough to change the plan.

## Honest limitations

- Five seeds give wide intervals; only large effects are defensible.
- The agent is a hybrid: general memory/predictive machinery around
  hand-authored per-world controllers (`AUDIT.md`). The causal world-model
  claim is withdrawn; a unified, domain-general policy is the required next
  step, not a completed feature.
- Confidence calibration is post-hoc: the map is fitted on dev, but the
  held-out outcomes are saturated at 1.0 accuracy, so the improvement mostly
  reflects a constant shift to near-certainty.
- Relations worlds are solvable by random action within the cap, so their
  ablations carry no information.
- Causal success is saturated for all conditions except the world-model
  ablation; steps-to-success is the informative metric there.
- Imagination and online learning did not change task success in these short
  episodes. They are implemented, exercised (rollout counts, prediction error)
  and ablated, but H5/H6 are not supported by this evidence.
- Confidence is a heuristic function of evidence and uncertainty, not a learned
  calibration; ECE fails the pre-registered gate.
- The ignorance probe is out of distribution; gate L3 fails. Behavioural
  cold-start performance, not this probe, is the stronger ignorance evidence.
- Symbolic, small worlds and a controlled language: no claim about natural
  language or embodied real-world intelligence is made. ORIGIN is not AGI.

## V3 experiment

ORIGIN v3 was built on branch `v3` as a bounded scientific experiment. Full evidence and the audited decision are in `V3_RESULTS.md`. Summary: foundation gate passes weakly; transfer gate is unmeasured; novelty gate fails because ORIGIN matches the strongest conventional baseline (experience_graph) on S4; changed-rules stage S3 fails for every learner. No AGI claim is made.

