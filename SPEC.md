# SPEC.md - ORIGIN v1

Status: living specification. Protocol is frozen in `configs/protocol.json` before
held-out evaluation; every gate is mapped to evidence in `RESULTS.md`.

## 1. What ORIGIN is

ORIGIN v1 is a developmental intelligence system implemented from scratch in
Python/PyTorch. Its only initially learned capability is language: a compact
decoder-only transformer trained from scratch on a controlled compositional
grammar. Everything else - knowledge of specific worlds, predictive models,
causal beliefs, skills - must be acquired through experience, instruction and
imagination, coordinated by a brain-inspired architecture.

ORIGIN is **not** an LLM wrapper: the language model is tiny (~0.5M parameters),
trained locally on generated grammar, and is used only to turn instructions into
structured goals and to communicate. No pretrained model weights, no external AI
API, no hidden answers and no task-specific solution rules are used.

ORIGIN is **not AGI**. The deliverable is a runnable research system with measured
behaviour in small procedural worlds, ablations, baselines and honest negative
results.

## 2. Research basis (primary sources)

| Source | Idea used in ORIGIN |
|---|---|
| McClelland, McNaughton & O'Reilly (1995), *Why there are complementary learning systems in the hippocampus and neocortex*, Psychological Review 102(3):419-457, DOI 10.1037/0033-295X.102.3.419 | Fast episodic storage + slow semantic consolidation; replay to avoid catastrophic interference |
| McCloskey & Cohen (1989), *Catastrophic interference in connectionist networks*, Psychology of Learning and Motivation 24:109-165 | Why online learning needs replay/consolidation |
| Baars (1988), *A Cognitive Theory of Consciousness*, Cambridge University Press | Bounded global workspace that broadcasts selected information |
| Dehaene, Lau & Kouider (2017), *What is consciousness, and could machines have it?*, Science 358:486-492 | Attention/workspace and metacognition as functional access |
| Rao & Ballard (1999), *Predictive coding in the visual cortex*, Nature Neuroscience 2(1):79-87 | Predict-then-correct perception loop |
| Friston (2010), *The free-energy principle: a unified brain theory?*, Nature Reviews Neuroscience 11(2):127-138 | Prediction error as the driver of learning and action |
| Sutton (1991), *Dyna, an integrated architecture for learning, planning, and reacting*, ACM SIGART Bulletin 2(4):160-163, DOI 10.1145/122344.122377 | Interleaving real experience, model learning and imagined rollouts |
| Ha & Schmidhuber (2018), *World Models*, arXiv:1803.10122 | Learn a predictive model and plan inside it |
| Hafner et al. (2023), *Mastering diverse domains through world models* (DreamerV3), arXiv:2301.04104 | Uncertainty-aware imagination from a learned model |
| Pathak, Agrawal, Efros & Darrell (2017), *Curiosity-driven exploration by self-supervised prediction*, ICML 2017 | Prediction error / novelty as intrinsic motivation (building on Schmidhuber's 1991 curiosity proposal) |
| Harnad (1990), *The symbol grounding problem*, Physica D 42:335-346 | Words must be connected to sensorimotor categories, not only other words |
| Lake & Baroni (2018), *Generalization without systematicity*, ICML 2018, PMLR 80:4487-4499 | Held-out compositional splits to test systematic generalization |
| Kirkpatrick et al. (2017), *Overcoming catastrophic forgetting in neural networks*, PNAS 114(13):3521-3526, DOI 10.1073/pnas.1611835114 | Stability/plasticity trade-off, consolidation pressure |
| Pearl (2009), *Causality: Models, Reasoning, and Inference* (2nd ed.), Cambridge University Press | Intervention-based causal learning; counterfactuals are model-relative |
| Weng et al. (2001), *Autonomous mental development by robots and animals*, Science 291:599-600 | Open-ended, task-nonspecific developmental learning |
| Sutton & Barto (2018), *Reinforcement Learning: An Introduction* (2nd ed.), MIT Press | Formal vocabulary for acting/learning/planning |

Design consequences: separate fast episodic and slow semantic memory; keep a
bounded workspace; make prediction error the trigger for learning; plan with a
learned model but verify against reality; ground words through interaction;
evaluate compositional generalization on held-out combinations; and never treat
imagined rollouts as evidence of truth.

## 3. Innate priors vs acquired knowledge

| Innate structural prior (fixed, documented) | Acquired through experience (learned) |
|---|---|
| Language architecture and training objective | All language weights and vocabulary statistics |
| Path integration: position updates from compass moves | Which objects are where; the map itself |
| Tag schema (goal/target/color/relation fields) | Mapping from words to observed entities |
| Memory stores and consolidation rule structure | Episodic contents, semantic facts and their confidence |
| Ensemble predictor + Beta-Bernoulli hypothesis form | World dynamics, causal effect posteriors |
| Planning search procedure and uncertainty penalty | Which plans are predicted to work |
| Goal decomposition into an ordered clause queue | Procedural preferences (which strategy succeeded) |
| Observation schemas of the worlds | Every world-specific fact (layouts, wiring, object attributes) |

No world layout, wiring, seed or answer is encoded in code or in the language
corpus. Worlds are generated at run time; the agent receives only observations.

## 4. Architecture

```
                    instruction (text)
                          |
                 [Language LM]  --> structured goal clauses
                          |
  observation --> [Perception] --> [Working memory / attention]
                          |                    |
                          v                    v
                 [Episodic memory] <--> [Semantic memory]
                          |                    |
                          v                    v
                 [Learned world model] --> [Imagination / rollouts]
                          |                    |
                          v                    v
                    [Executive workspace: goals, metacognition, curiosity, budgets]
                          |
                          v
                    action --> world --> observation / reward / feedback
                          |
                          v
                 [Continual learner: online update, replay, belief revision]
                          |
                          v
                    [Procedural memory: skills / strategy]

Loop: perceive -> retrieve -> predict -> plan -> act -> observe -> learn -> reflect -> communicate
```

Modules (all in `origin/`):

- `language.py` - controlled grammar, tokenizer, `TinyTransformer`, training,
  constrained decoding, `InstructionParser`, leakage/ignorance audits.
- `memory.py` - episodic (capacity-limited, hashed embeddings, provenance),
  semantic (confidence, support, contradictions, consolidation), procedural
  (skills with success statistics), working memory (bounded softmax attention),
  and `MemoryManager` with JSON persistence.
- `worldmodel.py` - `EnsembleWorldModel` (3 MLPs, replay buffer, epistemic
  variance) and `CausalHypotheses` (Beta-Bernoulli switch->door posteriors,
  entropy-driven interventions, counterfactual charge).
- `imagination.py` - `RolloutPlanner`: bounded beam search over model rollouts
  with an explicit uncertainty penalty.
- `executive.py` - `ExecutiveWorkspace`: goal queue, attention updates,
  prediction-error tracking, confidence estimation, budget accounting,
  reflection.
- `worlds.py` - four procedural world families plus pure observation adapters.
- `agent.py` - `OriginAgent` closed loop and per-world policies; `RandomAgent`,
  `ReactiveAgent` baselines; ablations `memory`, `imagination`, `world_model`,
  `online`.
- `evaluator.py` - isolated episode runner, condition builder, frozen protocol,
  continual-learning sequence.
- `experiments.py` - cold-start and continual experiments, aggregation, plots.
- `cli.py`, `demo.py`, `report.py` - delivery surface.

## 5. Worlds and tasks

All worlds are partially observable, procedurally generated per seed, and
language-instructed. Success is computed by the world, never by the agent.

1. **gridnav** - 7x7 grid with walls, lava and a coloured target. Instruction:
   reach the target without stepping on lava.
2. **relations** - tabletop objects with shape/colour; instruction asks to place
   a target object in a named relation (left/right/inside/near) to a reference.
   Containers accept one object.
3. **causal** - 4 switches and 3 doors with hidden wiring; doors need 1-2
   controllers (charge/required is observable). Instruction: open the target
   door. The agent must intervene to identify controllers.
4. **multistep** - 7x7 grid with a coloured key, a locked door, a button and a
   goal. Instruction: find the key, open the door, reach the goal.

## 6. Scientific hypotheses

Directional predictions, stated before held-out runs:

- **H1 (language acquisition):** a from-scratch LM learns the controlled grammar
  and generalizes to held-out adjective-noun compositions above the trivial
  chance level.
- **H2 (grounding requires interaction):** full ORIGIN outperforms a
  language-only reactive agent on partially observable tasks, because words must
  be connected to observations and consequences.
- **H3 (memory):** disabling memory reduces success on multi-step navigation
  (gridnav/multistep) and retention across tasks.
- **H4 (world model + interventions):** on causal worlds, ORIGIN with a learned
  model and active interventions outperforms no-world-model and untrained-model
  variants in steps-to-success.
- **H5 (imagination):** uncertainty-aware imagined rollouts reduce unsafe moves
  (lava deaths) and/or steps-to-success with respect to the no-imagination
  ablation. This may be a partial or null effect; it will be reported honestly.
- **H6 (online learning / belief revision):** after a rule change, agents that
  update online recover faster than frozen agents.
- **H7 (continual retention):** replayed/consolidated experience reduces
  forgetting on a re-test of an earlier task.
- **H8 (metacognition):** predicted confidence correlates with actual success;
  ECE is reported for every condition (no hidden calibration tuning).

## 7. Protocol (frozen before held-out runs)

- Seed splits: train `[0..4]`, dev `[100,101]`, held-out `[200..204]` (5 seeds).
- Only dev seeds may be used for design decisions. Held-out seeds are run once
  per final configuration and all results are reported.
- Conditions: `random`, `reactive`, `language_only`, `origin`,
  `origin_no_memory`, `origin_no_imagination`, `origin_no_world_model`,
  `origin_no_online`.
- Matched access: every condition interacts with the same world instance for
  the same step budget; no condition sees hidden state or extra seeds.
- Metrics: success, steps, confidence, ECE, prediction error, world-model
  updates, memory items, planner rollouts, latency, lava deaths, parse success.
- Artifacts per run: protocol JSON, raw per-episode JSONL, aggregate JSON/CSV,
  plots, failure cases, model/memory checkpoints for the demo.
- No cherry-picking: aggregate over all seeds; failures are saved.

## 8. Acceptance gates

Gates are pre-registered here and evaluated in `RESULTS.md`. A failed gate is
reported as FAILED with its measured value; gates are never weakened after the
fact.

### Language
- **L1** dev exact-match parse accuracy >= 0.95.
- **L2** held-out-composition exact match >= 0.60 and token accuracy >= 0.90.
- **L3** ignorance: mean next-token entropy on world-fact probes > 2.0 nats and
  greater than the entropy after a familiar language prefix; top-1 probability
  on probes < 0.5.

### Engineering
- **E1** package installs and all unit/integration/E2E tests pass.
- **E2** leakage audit passes: no digits/metadata in instructions, no held-out
  composition in train, no hidden fields in observations.
- **E3** evaluator isolation: the agent receives only observation dictionaries
  and pure adapters; no world object/seed/wiring.
- **E4** resources: LM < 5M parameters, CPU-only run possible, peak process
  memory < 8 GB, single held-out cold-start matrix < 30 min on this machine.
- **E5** checkpoint/resume: memory, world model and hypotheses round-trip.
- **E6** determinism: same seed -> same world and same baseline action stream.

### Scientific
- **S1** all four worlds x eight conditions x five held-out seeds are executed
  (160 episodes) and every seed is saved.
- **S2** ORIGIN success > random success on at least 2 of 4 worlds.
- **S3** memory ablation is not better than ORIGIN on gridnav or multistep
  (directional H3).
- **S4** world-model ablation is not better than ORIGIN on causal (directional H4).
- **S5** online ablation retention <= ORIGIN retention in continual evaluation.
- **S6** calibration: ORIGIN ECE <= 0.30 (loose, pre-registered).
- **S7** every ablation is reported, including null and negative results.

### Delivery
- **D1** installable package with `origin` CLI (`train-lm`, `eval`, `demo`,
  `verify`, `report`).
- **D2** interactive grounded demo runs in every world.
- **D3** docs: README, SPEC, ARCHITECTURE, AGENTS, PROGRESS, RESULTS.
- **D4** RESULTS.md maps every gate to command, output and artifact.

## 9. Known limitations

- Worlds are symbolic and small; this is evidence about architecture, not about
  real-world embodied intelligence.
- The LM is tiny and the language is controlled; results do not transfer to
  natural language.
- The world model is an ensemble of MLPs over engineered observation features,
  not a raw-sensory generative model.
- Causal hypotheses are Beta-Bernoulli over a known switch/door vocabulary; the
  agent discovers the mapping, not the ontology.
- Five seeds give wide confidence intervals; only large effects are detectable.
- Imagination is bounded and its plans are not evidence of truth; every plan is
  checked against the next real observation.
- CPU-only PyTorch is used because the installed build has no CUDA, although the
  machine has an RTX 4070-class GPU with a 12 GB VRAM budget; the code falls back
  to CPU and stays well under the VRAM limit when CUDA is available.
