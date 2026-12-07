# V3_PROTOCOL.md - frozen protocol (written before v3 tuning)

Branch `v3`. Preserves `v1-hybrid`, all v2 code, negative results and artifacts.
No pretrained knowledge model, external AI at runtime, world IDs, seed leaks,
task-specific policies, solution code or oracle access in agents.

## Splits and generators (frozen)

| split | seeds | use |
|---|---|---|
| dev | [100,101] | design and tuning only |
| validation | [150,151] | method selection, at most two revisions |
| held-out | [400..419] | 20 paired seeds, run once after freeze |

Generators: `gridnav_v2`, `multistep_v2`, `causal_v2` (existing v2 suite) plus
curriculum stages S0-S4: fully observable navigation, target navigation,
delayed reward, changed rules, partial observability. Every task/seed must pass
the evaluator-only solvability oracle before it enters the matrix.

## Budgets and matching

- 80 environment steps per episode; 80 episodes per condition per task.
- World-model updates: one gradient update per real transition for every
  model-based condition; replay-only controls get the same update count.
- Forward passes are counted and reported; model rollouts are compared with
  equal numbers of real replay updates, not unlimited imagination.
- Observations, feedback, prior data, interaction and update budgets are
  matched across conditions; runtime is measured.

## Conditions

random; count-based exploration; tabular Q-learning; experience-graph;
Dyna-Q; ORIGIN-v3 learner; frozen-learning; no-transfer; shuffled-prior;
no-imagination. All share the typed observation/action interface.

## Gates (reported independently)

- **Foundation**: >=80% held-out success on simple solvable tasks and positive
  learning AUC vs frozen/random.
- **Transfer**: target learning AUC better than from-scratch under a matched
  target budget and >=80% source performance retained, versus equally trained
  conventional baselines.
- **Novelty**: statistically supported benefit over the strongest matched
  conventional baseline on transfer or sample efficiency.
- Imagination is tested only after foundation, and must beat matched real replay.

## Rules

- At most two justified dev revisions; each is logged with its evidence.
- Never tune on held-out results. Paired bootstrap 95% intervals over the 20
  held-out seeds.
- Report every gate even when negative; no endless tuning or AGI claims.
- Decision after evaluation: continue / investigate novelty / pivot, from the
  measured gates.
