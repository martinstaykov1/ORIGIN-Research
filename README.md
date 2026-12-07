# ORIGIN

**An experimental developmental-intelligence research project.**

ORIGIN is a from-scratch Python/PyTorch system that starts with language as its
only learned capability and studies whether knowledge, predictive world models,
causal beliefs, skills and planning strategies can be acquired through
experience in procedural worlds.

> ORIGIN is **not AGI**. It is a small, bounded research system. The repository
> preserves positive, negative and null results, including hypotheses that were
> withdrawn after auditing.

## Hypothesis and motivation

The motivating hypothesis was:

> A compact language model trained from scratch, embedded in a brain-inspired
> architecture with memory, a learned world model, bounded imagination,
> executive control and continual learning, can develop new task capabilities
> through interaction rather than receiving them from its programmer.

The project deliberately separates **innate structural priors** (a language
architecture, path integration, memory store forms, search procedures) from
**acquired knowledge** (world layouts, dynamics, causal effects, skills). It is
motivated by Complementary Learning Systems theory, Global Workspace theory,
predictive processing, Dyna-style model-based learning and the symbol-grounding
problem; primary sources are listed in [`SPEC.md`](SPEC.md).

## Architecture

```mermaid
flowchart TD
    I[Instruction text] --> L[Language model<br/>from scratch]
    L --> G[Structured goal clauses]
    O[Observation] --> P[Perception / featurizer]
    P --> W[Working memory<br/>bounded attention]
    G --> W
    W --> M[Episodic + semantic memory]
    M --> X[Learned world model<br/>ensemble + causal hypotheses]
    X --> S[Imagination<br/>bounded rollouts]
    S --> E[Executive workspace<br/>goals, metacognition, budgets]
    M --> E
    E --> A[Action]
    A --> O2[World: observation, feedback, reward]
    O2 --> P
    O2 --> C[Continual learner<br/>replay, consolidation, belief revision]
    C --> M
    C --> X
```

The closed loop is
`perceive -> retrieve -> predict -> plan -> act -> observe -> learn -> reflect -> communicate`.

### Research program evolution

| Version | Contribution | Main outcome |
|---|---|---|
| **v1** | Language model, four procedural worlds, four memory systems, ensemble world model, causal hypotheses, bounded imagination, executive workspace, hybrid agent | Strong task performance, but an architecture audit showed the per-world controllers were hand-authored; the causal world-model claim was withdrawn |
| **v2** | One world-agnostic engine (`origin/unified.py`) with generic featurization, goal vectors, transition graph and uncertainty-scaled planning; v2 task suite and preregistered P1 | Unified engine was weaker than the hybrid and often weaker than random; P1 planning hypothesis rejected |
| **v3** | Developmental core (`origin/v3.py`): goal-conditioned TD learning, episodic model, Dyna replay, bounded planning, skills; S0-S4 curriculum; persistent P2 transfer runner | Foundation weak, transfer failed, novelty failed, language contribution none; implementation discontinued |

## Methodology

- Four world families: grid navigation, object relations, hidden causal rules and
  multi-step key-door-goal tasks. Layouts, objects and wiring are procedural per
  seed.
- The evaluator is isolated from the agent: the agent receives only observation
  dictionaries and pure adapters, never the world object, seed, wiring or
  success check.
- Frozen seed splits: dev `[100,101]`, validation `[150,151]`, held-out
  `[200..204]` for v1/v2 and `[400..419]` for v3 (20 paired seeds).
- Baselines and ablations include random, reactive, language-only,
  experience-graph, Dyna-Q, Q-learning, count-based exploration, frozen
  learning, no-transfer, shuffled-prior and no-imagination.
- Metrics: success, steps, energy cost, prediction error, planner rollouts,
  latency, memory, calibration (ECE) and learning AUC.
- Every gate is reported independently; negative results are kept in
  [`RESULTS.md`](RESULTS.md), [`V3_RESULTS.md`](V3_RESULTS.md) and
  [`AUDIT.md`](AUDIT.md).

## Results

### Language acquisition (trained from scratch)

| Split | Exact-match parse | Token accuracy | Parameters |
|---|---|---|---|
| Dev | 1.000 | 1.000 | 554,624 |
| Held-out adjective-noun compositions | 0.953 | 0.994 | 554,624 |

The language model learns the controlled grammar and generalizes to held-out
compositions. It does **not** know randomized world facts: a permutation test on
world-fact prompts gave p = 0.946 (no association with the truth).

### v1 held-out cold start (5 seeds)

| World | ORIGIN | No-memory ablation | Random |
|---|---|---|---|
| gridnav | 1.00 | 0.00 | 0.20 |
| relations | 1.00 | 1.00 | 1.00 |
| causal | 1.00 | 1.00 | 1.00 |
| multistep | 1.00 | 0.00 | 0.00 |

Memory was behaviourally necessary for grid navigation and multi-step tasks.
The causal result was later **withdrawn**: pressing every switch solves that
task, so it did not demonstrate causal learning.

### Development and transfer (v3, 20 held-out seeds)

| Stage | ORIGIN v3 | experience-graph | Dyna-Q | Frozen |
|---|---|---|---|---|
| S0 relations | 1.00 | 1.00 | 0.90 | 0.25 |
| S1 causal | 1.00 | 1.00 | 1.00 | 0.00 |
| S2 gridnav_v2 | 0.48 | 0.49 | 0.46 | 0.00 |
| S3 causal_v2 | 0.00 | 0.00 | 0.00 | 0.00 |
| S4 multistep_v2 | 0.29 | 0.29 | 0.15 | 0.00 |

Persistent P2 transfer: acquisition on `causal_v2` was 0.00 for every
condition; post-adaptation transfer was 0.40 for ORIGIN versus 0.45 from scratch;
retention was 0.00; ORIGIN minus experience-graph had bootstrap 95% CI
[0.00, 0.00]. The language model gave 0.40 post-transfer versus 0.45 for keyword
parsing and 0.45 with no language at all.

### Gate summary (pre-registered)

| Gate | Verdict |
|---|---|
| Language dev exact >= 0.95 | PASS |
| Language held-out exact >= 0.60 | PASS |
| Ignorance entropy > 2.0 | FAIL (0.412) |
| Foundation (v3, learning AUC) | FAIL on hard tasks; weak pass only on S0/S1 where random also succeeds |
| Transfer | FAIL (0.40 < 0.45 from scratch; retention 0) |
| Novelty vs strongest baseline | FAIL (difference 0.00, CI [0.00, 0.00]) |
| Imagination vs matched replay | FAIL (equal or worse) |
| Calibration raw ECE <= 0.30 | FAIL (0.25-0.53); dev-fitted calibration reaches 0.10 post hoc |
| Engineering tests / verify | PASS (34 tests; 6/6 verify checks) |

## Successful components

- A compact language model trained from scratch that generalizes to held-out
  compositional instructions.
- An isolated evaluator, leakage audits and reproducible artifact logging.
- Four memory systems with provenance, consolidation, belief revision and
  persistence.
- Clear evidence that memory is necessary for v1 navigation and multi-step tasks.
- Instance-specific fact acquisition in the causal probe: precision 1.00, recall
  0.96, cross-world precision 0.28 (no leakage).
- Engineering: installable package, CLI, demos, checkpoint/resume, 34 tests.

## Failed hypotheses and null results

- **Causal world model (H4): withdrawn.** The task was solvable by pressing every
  switch; the no-world-model ablation failed for policy reasons.
- **Imagination (H5): not supported.** Across four worlds, a delayed-hazard task
  and a continuous-cost variant, the imagination ablation was equal or worse.
- **Online learning (H6): no outcome effect.** Prediction error improved, but
  success did not.
- **Transfer (H7): not demonstrated.** Post-transfer was below from-scratch and
  retention was zero on the hard task.
- **Unified architecture:** the world-agnostic v2 engine scored 0.20/0.20/0.00/
  0.00 in gridnav/relations/causal/multistep versus the hybrid's 1.00/1.00/1.00/
  0.80.
- **Calibration (H8): raw confidence failed**, though a dev-fitted post-hoc map
  reduced ECE to 0.10.

## Limitations and lessons

- Worlds are small and symbolic; the language is a controlled grammar. Nothing
  here transfers to natural language or embodied intelligence.
- Five or twenty seeds give wide intervals; only large effects are defensible.
- The v1 hybrid's competence came substantially from hand-authored per-world
  controllers. Auditing this was more informative than adding modules.
- Task design must make the hypothesized capability *necessary*. The causal task
  did not, and the discovery invalidated a headline result.
- A simple experience-graph baseline matched the more complex learner. Extra
  machinery is not evidence of intelligence.
- The v3 matrix used 5 episodes per cell rather than the 80-episode protocol
  budget (documented amendment); the causal task also produced no acquisition
  signal, limiting transfer claims.
- CPU-only PyTorch was used because the installed build has no CUDA, although a
  12 GB GPU is present; the code falls back to CPU automatically.

## Installation

```powershell
python -m pip install -e .
```

Requires Python >= 3.10, PyTorch >= 2.2, NumPy, Matplotlib and PyYAML.

## Reproduce

```powershell
# tests
python -m pytest tests -q

# retrain the language model (checkpoint binaries are not published)
origin train-lm --steps 1400

# held-out v1/v2 evaluation
origin eval --suite coldstart --heldout
origin eval --suite continual --heldout

# scientific probes
origin probe
origin calibrate

# engineering checks and demo
origin verify
origin demo --world multistep --seed 200
```

Published artifacts under `artifacts/` include aggregate metrics, protocols,
plots, demos and raw episode logs for the runs described above. Large model
checkpoints, corpora and per-experiment checkpoint trees are excluded; they are
regenerated by the commands above.

## Repository layout

```
origin/        package: language, worlds, memory, world model, imagination,
               executive, agent (v1), unified (v2), v3 developmental core,
               evaluator, experiments, probes, calibration, CLI, demo
tests/         unit, integration and end-to-end tests
tools/         reproducible diagnostic and aggregation scripts
configs/       default configuration
artifacts/     published aggregate results, protocols, plots and logs
SPEC.md        sources, architecture, hypotheses, acceptance gates
ARCHITECTURE.md module responsibilities and data flow
AUDIT.md       learned vs hand-authored decision-path audit
RESULTS.md     gate-by-gate evidence
V3_PROTOCOL.md frozen v3 protocol
V3_RESULTS.md  v3 curriculum and transfer evidence
PREREGISTRATION.md frozen P1/P2 designs
PROGRESS.md    verified milestone log
```

## Scientific conclusion

The central question - whether one architecture can develop useful new
capabilities through experience rather than receiving them from its programmer -
is **not answered positively** by this work. The v1 hybrid performed well but
largely through authored policies; the v2 unified engine underperformed; the v3
developmental learner failed its foundation (on hard tasks), transfer and
novelty gates, matched the simplest experience-graph baseline, and its language
module showed no measurable contribution to acquired control. The v3
implementation is therefore **discontinued** as a candidate developmental
learner.

Its lasting contributions are the reproducible infrastructure, the audit
methodology that invalidated a claimed causal-learning result, the demonstrated
language learning, the memory-necessity evidence, and an honest record of
negative results. ORIGIN is not AGI.

## License

MIT, as declared in `pyproject.toml`.
