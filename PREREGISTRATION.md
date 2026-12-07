# PREREGISTRATION.md - controlled experiments (frozen design, not yet run)

Status: **preregistered, not executed.** These designs are fixed before any
fresh-seed data are collected. Dev tuning uses seeds [100,101]; held-out
evaluation uses fresh seeds [300..304], disjoint from every seed used so far
([0..4], [100,101], [200..204]).

Prerequisites recorded by `AUDIT.md`: the current per-world controllers are
hand-authored and the causal task is solvable by pressing every switch. P1 and
P2 must run on the unified model-based agent and the corrected causal task
(`causal_v2`: limited press budget and interference for wrong presses), not on
the current scripted policies. Running them earlier would repeat the invalid
S4 result.

## P1 - Does multi-step predictive planning beat matched reactive and memory-based agents?

### Question and hypothesis
Under identical observation access and update budgets, an agent that plans with
multi-step rollouts of its learned world model solves delayed-consequence tasks
more often than (a) a reactive agent and (b) a memory-only agent without
predictive planning.

### Task suite (fresh seeds 300-304, 5 seeds)
- `gridnav_v2`: navigation with a delayed hazard whose cost is only visible in
  a later observation.
- `multistep_v2`: key-door-goal with a delayed hazard on the return segment.
- `causal_v2`: switch/door wiring with a 3-press budget; wrong presses drain one
  charge from the target, so pressing everything fails.

### Conditions (matched interface, 5 seeds each)
1. `random`
2. `reactive` - language parse + current observation only, no memory.
3. `memory_only` - map/episodic memory, no learned predictive model.
4. `model_1step` - learned world model, greedy one-step prediction.
5. `model_multistep` - learned world model, bounded beam rollouts with an
   uncertainty penalty.

### Matching
- Same world instance per seed across conditions.
- Same maximum environment steps (80) and same action interface.
- Same number of world-model gradient updates per condition that has a model
  (`model_1step` and `model_multistep`); planning forward passes are counted and
  `model_multistep` is capped at 2x the forward passes of `model_1step`.
- Agent RNG seed fixed and independent of the world seed.

### Endpoints and analysis
- Primary: success rate (mean over 5 seeds, per task).
- Secondary: steps-to-success, hazard cost, world-model prediction error,
  planner forward passes, wall-clock latency.
- Report all seeds, mean +/- SE, and paired differences by seed.
- No stopping before 5 seeds; no excluding failed seeds.

### Falsification
The planning hypothesis is rejected if `model_multistep` is not better than both
`memory_only` and `model_1step` on at least two of the three tasks (paired by
seed), or if its advantage vanishes when forward passes are matched.

## P2 - Does online learning produce acquisition, retention, adaptation and transfer?

### Question
With a matched number of gradient updates, does an agent that learns online
retain an earlier task, adapt faster after a rule change, and transfer to a new
environment better than a frozen agent?

### Design (fresh seeds 300-304)
Four sequential phases on `causal_v2`, one agent per seed:
1. **Acquire A**: learn wiring A until success or 3 episodes.
2. **Retain A**: re-test A for 1 episode.
3. **Adapt B**: wiring changes to B; measure episodes-to-first-success.
4. **Transfer C**: new environment family (`gridnav_v2`) with the same memory and
   world-model sizes.

Conditions: `frozen` (no updates during phases), `online` (replay buffer,
bounded updates), `online_no_replay` (updates only from the latest transitions).
Update budgets are matched across online conditions; the frozen condition gets
the same forward-pass budget but no weight changes.

### Endpoints
- Acquisition: success during phase 1.
- Retention: success on the phase-2 re-test (`forgetting = acquire - retain`).
- Adaptation: episodes and environment steps to first success in phase 3.
- Transfer: success and steps in phase 4.
- Learning evidence: world-model prediction error and causal-posterior accuracy
  before vs after each phase; a condition that only executes a scripted policy
  (no measurable belief change) counts as no learning.
- Compute: gradient updates, forward passes, wall-clock, peak memory.

### Falsification
Online learning is unsupported if `online` is not better than `frozen` on
retention or adaptation (paired by seed), or if `online` and `online_no_replay`
are indistinguishable and neither shows belief improvement.

## Reporting rules
- Every condition and seed is reported, including failures.
- Negative and null outcomes are kept in `RESULTS.md`.
- A gate is never redefined after seeing data; post-hoc analyses are labelled
  post-hoc (as with the L3 probe and S6 calibration).
- Fresh seeds [300..304] are used once for the final analysis; dev tuning uses
  [100,101] only.
