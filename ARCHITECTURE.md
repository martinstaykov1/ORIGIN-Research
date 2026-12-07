# ARCHITECTURE.md - ORIGIN v1

## Data flow (one decision)

1. **Perceive** - the world returns an observation dictionary: instruction text,
   local view or visible entities, inventory, feedback, available actions. No
   hidden state, seed or answer is included.
2. **Attend** - `ExecutiveWorkspace.update_attention` pushes salient entities,
   feedback and goals into bounded working memory (capacity 7). Salience is
   softmax-normalized.
3. **Retrieve** - `MemoryManager.retrieve(query)` returns similar episodes
   (hashed bag-of-words embeddings, cosine similarity + outcome bonus) and
   semantic facts whose subject/object/relation appear in the query.
4. **Predict** - `EnsembleWorldModel.predict(features)` returns the ensemble
   mean and variance for the action under consideration. Variance is epistemic
   uncertainty. Grid/relations/causal adapters produce the features.
5. **Plan** - `RolloutPlanner.plan` performs bounded beam search over imagined
   action sequences, scoring `value - uncertainty_penalty * accumulated_variance`.
   The executive enforces rollout budgets. For causal worlds, Beta-Bernoulli
   `CausalHypotheses` provide counterfactual charge predictions instead.
6. **Act** - the world policy (grid / relations / causal) selects an action from
   the current goal, memory, predictions and plan.
7. **Observe** - the world returns the next observation, reward and feedback.
8. **Learn** - the transition is added to the world-model replay buffer and the
   ensemble is updated online (unless ablated); causal hypotheses update from
   observed charge changes; semantic facts receive evidence.
9. **Reflect** - prediction error is compared to the prediction. Large errors
   raise surprise, lower confidence, add a metacognitive working-memory item and
   trigger re-planning. At episode end a reflection record is stored and
   repeated observations are consolidated into semantic memory.
10. **Communicate** - the language model can emit the structured goal it parsed;
    `demo` renders the observation/action/feedback stream.

## Modules

### language.py
- `TEMPLATES`: controlled grammar of instruction -> tag clauses across four
  world families. Held-out adjective-noun compositions are excluded from
  train/dev and appear only in test.
- `Vocab`: whitespace tokenizer, train-only vocabulary, `<pad|unk|bos|eos>`.
- `TinyTransformer`: pre-LN decoder-only transformer, 4 layers, d=128, 4 heads,
  tied embeddings (~0.5M parameters).
- `train_lm`: next-token training with loss only on tag tokens, warmup+cosine
  learning rate, checkpoint and metrics artifacts.
- `InstructionParser`: greedy constrained decoding over the tag schema.
- `leakage_audit`: checks for digits/metadata, held-out composition leakage,
  unexpected tags and instruction/tag consistency.
- `ignorance_probe`: next-token entropy on world-fact prompts vs a language
  control prompt.

### memory.py
- **Episodic**: capped store of observations/actions/outcomes with provenance,
  hashed-embedding retrieval.
- **Semantic**: `(subject, relation, object)` facts with confidence, support,
  contradictions, provenance. `observe` raises confidence; `contradict` performs
  belief revision by lowering it.
- **Procedural**: skills with steps, attempts, successes and success rate.
- **Working**: capacity-limited items with salience and softmax attention.
- **Manager**: coordinates stores, records episodes, consolidates repeated
  facts, persists to JSON.

### worldmodel.py
- `EnsembleWorldModel`: 3 independent MLPs, replay buffer (capacity 4000),
  regression or BCE heads, epistemic variance across members, save/load.
- `CausalHypotheses`: Beta-Bernoulli posteriors `P(door charge increases |
  switch pressed)`, entropy for active interventions, counterfactual charge.

### imagination.py
`RolloutPlanner` is task-agnostic: callers provide `dynamics`, `reward` and
`actions` callbacks. It enforces depth, branching and a hard rollout budget, and
returns the best scored rollout. Imagined plans are never treated as evidence:
after execution the real observation updates the model and error statistics.

### executive.py
`ExecutiveWorkspace` owns the goal queue (one `GoalState` per parsed clause),
working-memory attention, prediction-error history, confidence estimation,
curiosity/surprise counters, budget accounting and end-of-episode reflection.
Goal decomposition is the ordered clause queue; subgoals advance only when the
agent's own grounding check says they are satisfied.

### worlds.py
Four procedurally generated, partially observable families. Each exposes
`reset`, `step`, `observation`, `success`, `public_spec` and a pure `Adapter`.
Adapters never hold world state. Layouts are regenerated until the task is
solvable (target/key/door/goal connectivity). Causal doors expose observable
charge/required values; wiring stays hidden.

### agent.py
`OriginAgent` implements the loop above with per-world policies:
- grid/multistep: path integration, cognitive map, A* over known/unknown cells,
  frontier exploration, learned-model move vetoes and imagined rollouts.
- causal: intervention-driven hypothesis testing, semantic effect facts,
  counterfactual two-step planning, active exploration when uncertain.
- relations: attribute grounding, pick/place with predicted outcome checks.

Ablations remove memory, imagination, world model or online updates while
keeping the rest of the pipeline identical.

### evaluator.py
The evaluator owns the world and seed, passes only observations to the agent,
runs matched step budgets, and reads success from the world. `freeze_protocol`
records the seed splits, conditions, budgets and config digest. Continual runs
keep one ORIGIN agent across a task sequence and then re-test the first task.

## Design decisions and trade-offs

- **Symbolic worlds over pixels**: isolates cognitive architecture questions
  from perception learning, and keeps the whole system trainable on CPU.
- **Small ensemble over a single model**: uncertainty is required for active
  exploration and uncertainty-aware planning; three members are the cheapest
  honest estimate.
- **Beta-Bernoulli causal layer next to the neural ensemble**: interventions
  give interpretable, data-efficient posteriors; the ensemble handles dynamics.
- **Cognitive map explicitly stored**: path integration is declared as an innate
  prior; the map contents are acquired.
- **Frozen LM during agent learning**: language is the initially learned
  capability; continual learning happens in memory/world model/skills. This
  keeps the "language vs knowledge" distinction measurable.
- **No hidden answers**: goal satisfaction is checked by the agent from
  observations; the evaluator checks success independently from world state.

## Checkpointing

`OriginAgent.save/load` persists memory (JSON), world-model ensemble (torch),
causal hypotheses (JSON) and procedural mode. The LM checkpoint stores model
state, config, vocab size and step. `origin verify` exercises the round trip.

## Resource bounds

- LM < 5M parameters (enforced in `verify`).
- CPU-only operation; CUDA used when available.
- Ensemble MLPs: hidden 64, 3 members.
- Per-episode budgets: 80 steps, 32 planning rollouts, 400 model updates.
- Memory: 2000 episodic entries, 7 working items.
