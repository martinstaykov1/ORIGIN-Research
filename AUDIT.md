# AUDIT.md - Is ORIGIN's intelligence developed or supplied?

Date: 2026-12-07. Scope: every decision path in the agent, plus the adapters,
worlds and evaluator boundary. This audit was requested before any further task
tuning. It deliberately separates engineering completeness from scientific
success.

## Classification scheme

- **I - interface**: observation/action boundary, required by the environment.
- **P - general prior**: a domain-independent inductive bias (memory, search,
  uncertainty, path integration), declared in SPEC.md section 3.
- **H - task-specific heuristic**: hand-authored rule that encodes knowledge of
  a world family.
- **S - scripted solution**: a policy that directly executes the parsed goal
  ("open door" -> walk to door, press open), so success measures execution once
  language parsing succeeds.
- **L - learned**: parameters or beliefs updated from the agent's own
  experience.

## Decision-path audit

| # | Decision path | Where | Class | Finding |
|---|---|---|---|---|
| 1 | Instruction -> clauses | `language.InstructionParser` + constrained schema | L + P | Genuinely learned language model; tag schema is an innate prior. Exact match 0.953 on held-out compositions. |
| 2 | Goal queue and subgoal order | `ExecutiveWorkspace.set_goals/current` | P | General ordered-clause decomposition. |
| 3 | Clause satisfaction | `OriginAgent._goal_satisfied` | **H/S** | Hand-coded per goal type and per entity semantics (inventory, door open, relation geometry, goal cell). |
| 4 | Grid target localisation | `_update_map`, `_map_cells` | P + L | Path integration is a declared prior; map contents are learned. |
| 5 | Grid path planning | `_plan_path` (A*/Dijkstra) | P | General planner over the cognitive map; no world answer used. |
| 6 | Frontier exploration | `_nearest_frontier` | P | General information-seeking over unknown cells. |
| 7 | Grid object interaction | `_act_grid` ("pickup" when under target, "open" when adjacent to door, "press" on button) | **S** | Direct execution of parsed goals; no learning involved. |
| 8 | Grid imagination | `_imagine_grid` | P + **H** | Real bounded rollouts of the learned model, but the reward (+3 target, -3 lava, -1.5 blocked, -1.5 slime, -0.8 energy, +0.2 new) is hand-designed per hazard. |
| 9 | Causal door selection | `_clause_door` | **H** | Picks a door by matching the parsed colour to the visible door list. |
| 10 | Causal switch choice | `_act_causal` | **H** | Scores switches with Beta posteriors and entropy; "intervene" mode is a hand-authored strategy switch. |
| 11 | Causal imagination | `_imagine_causal` | **H** | Hand-written two-step counterfactual over charge. |
| 12 | Relations policy | `_act_relations` | **S** | Match shape/colour, pick, place with the parsed relation and reference. A direct script. |
| 13 | Confidence / metacognition | `_update_confidence` | **H** | Hand-coded evidence and path-length formula per world. ECE 0.25-0.53. |
| 14 | Procedural "skill" | `_task_signature` + mode string | **H** | The strategy vocabulary ("default"/"intervene") is authored, not discovered. |
| 15 | Memory stores | `memory.MemoryManager` | P + L | General CLS-style stores; contents and confidence are learned. |
| 16 | World model | `EnsembleWorldModel` | P + L | General ensemble; but inputs are hand-engineered. |
| 17 | Perception adapters | `GridAdapter`, `CausalAdapter`, `RelationsAdapter`, `HazardAdapter` | **H** (interface-like) | One-hot feature encoders written per world by hand. The model never learns a representation from raw observations. |
| 8 | Causal hypotheses | `CausalHypotheses` | P + L | General Beta-Bernoulli causal form, but the switch/door ontology is supplied. |
| 19 | Imagination search | `RolloutPlanner` | P | General bounded beam search with uncertainty penalty. |
| 20 | Evaluator boundary | `evaluator.run_episode` | I | Observations only; world/seed stay outside. Agent RNG is independent of world seed. |

## Evidence from executed runs

### 1. The causal "world model is necessary" result is a policy artifact

Trace (`origin_no_online`, causal seed 200): the agent presses s4, s3, s2, s1,
s0 in order and the target door opens because pressing **every** switch
necessarily hits all controllers. No causal learning is needed. With
`origin_no_world_model` the same episode presses s1 repeatedly after observing
that s1 increased the target's charge, and never tries s0 - it fails because of
an exploit/explore policy bug, not because it lacks a world model.

Consequence: **H4 and gate S4 are withdrawn as scientific evidence.** The
numbers stay in RESULTS.md unchanged, but they do not show what was claimed.
The causal task must be redesigned (for example a press budget or interference
for wrong presses) before causal learning can be tested.

### 2. Imagination is budget-starved and threshold-gated

Hazard trace (seed 100, 6 slime): the planner is called once at step 2 with 32
rollouts, consuming the whole episode budget (`max_plan_rollouts=32`). The model
first predicts `center=slime` for an adjacent slime move at step 14 - after the
last planner call. The imagined plan never exceeded the score threshold, so the
executed action never changed (`overrides=0`). Increasing depth (3/5/7) or
changing the penalty did not change the chosen action, and with a smaller
per-call budget the model still did not override.

Consequence: the imagination ablation is a null result caused by (a) a
single-call budget, (b) a threshold that discards low-value plans, and (c) a
hand-designed reward. It is **not** evidence that imagination is useless in
principle, and it is not evidence that it works.

### 3. Relations is not discriminative

All conditions (including random actions) succeed in the relations world
(ORIGIN 1.8 steps, random 36.2 steps). Ablations there carry no information.

### 4. Memory evidence is real

Grid/multistep cold-start and retention collapse without memory (1.00 -> 0.00),
and the no-memory grid agent dies in lava. This is the strongest architectural
result, and it is about memory, not about a unified general policy.

### 5. Language evidence is real

The LM is trained from scratch, generalises to held-out adjective-noun pairs
(0.953 exact) and has no leakage according to the corpus audit. Its ignorance of
world facts is not established by the entropy probe (gate L3 fails); a better
probe is implemented in `origin probe`.

## Verdict

ORIGIN v1 is a **hybrid symbolic-neural agent**, not a system in which general
intelligence develops end-to-end:

- **Learned**: language weights, map contents, episodic/semantic memory and
  confidence, ensemble dynamics, Beta-Bernoulli causal posteriors, procedural
  success statistics.
- **Supplied**: the per-world policy structure, goal satisfaction semantics,
  interaction scripts, confidence formulas, strategy vocabulary, adapters'
  feature representations, and imagination reward.
- The system **executes predetermined solutions** once the LM has parsed an
  instruction. Its developmental claim is only partially supported: memory and
  language genuinely develop; the behavioural strategies are authored.

This is consistent with ORIGIN being a research scaffold, not AGI. The
engineering deliverable is complete; the scientific claim "intelligence
develops through experience" is **not established**.

## Remediation status

- **Unified control: first implementation done** (`origin/unified.py`), with no
  world-name dispatch. Fresh-seed evidence (RESULTS.md) is negative: it is
  below random in navigation and the learned model+imagination hurts in three
  of four worlds. This does not satisfy the architecture requirement.
- **P1/P2: not executed.** They require the v2 task suite and a competent
  unified agent (see `PREREGISTRATION.md`); no data have been collected under
  them.
- **Calibration: dev-fitted calibration reaches ECE <= 0.20 on held-out, but
  the raw S6 gate still fails and held-out accuracy is saturated.**
- **Ignorance: the entropy gate fails, but the randomized-fact probe finds no
  leakage (permutation p=0.95) and the agent acquires instance-specific facts
  with precision 1.0.**
- Steps 2-4 (learned goal grounding, learned representations, cross-world
  transfer at scale) remain open.



## Remediation plan (ordered, measurable)

1. **Unify control**: one `act()` that scores legal actions by predicted
   progress to the current grounded goal using the learned model, with
   candidate generation restricted to observation-derived actions. Remove
   `world_name` dispatch from the agent.
2. **Learn goal grounding**: replace `_goal_satisfied` hand-coded semantics with
   predicates learned from rewarded interactions (or a small learned value
   head), keeping language parsing separate.
3. **Learn representations**: replace one-hot adapters with a learned encoder
   over observation features, and ablate handcrafted features.
4. **Cross-world transfer**: develop on three world families, evaluate on the
   fourth with **fresh seeds**; a domain-general agent must run without
   world-specific branches.
5. **Preregistered planning experiment**: reactive vs memory-only vs 1-step
   model vs multi-step planning, matched compute and access
   (`PREREGISTRATION.md`).
6. **Online-learning experiment**: acquisition, retention, adaptation and
   cross-environment transfer under matched update budgets; the current causal
   task saturates and cannot test it.
7. **Calibration**: fit on dev only, evaluate on held-out (`origin calibrate`).
8. **Ignorance probe**: randomized facts, leakage controls, pre/post experience
   (`origin probe`).

Steps 1-4 are architectural research; steps 5-8 are the controlled experiments
they enable. Until they are done, RESULTS.md must keep the negative and unmet
labels.
