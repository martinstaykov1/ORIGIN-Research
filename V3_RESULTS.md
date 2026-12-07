# V3_RESULTS.md - ORIGIN v3 (branch v3)

Protocol: `V3_PROTOCOL.md`. Run: 20 held-out seeds [400..419], 5 curriculum
stages, 10 conditions, 5 episodes per cell, 80-step cap. Artifacts:
`artifacts/v3_raw.jsonl`, `v3_aggregate.json`, `v3_gates.json`,
`v3_protocol_run.json`, `v3_run.log`. Amendment recorded in the run protocol:
5 episodes per cell instead of the 80-episode budget, because 80,000 episodes
exceed the available CPU budget; seeds, tasks and conditions are unchanged.

## Success rate (mean over 20 seeds x 5 episodes)

| stage | origin_v3 | dyna_q | q_learning | count_based | exp_graph | no_imag | frozen | no_transfer | shuffled | random |
|---|---|---|---|---|---|---|---|---|---|---|
| S0 relations | 1.00 | 0.90 | 0.90 | 0.90 | 1.00 | 0.90 | 0.25 | 1.00 | 0.90 | 0.88 |
| S1 causal | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.00 | 1.00 | 1.00 | 1.00 |
| S2 gridnav_v2 | 0.48 | 0.46 | 0.46 | 0.46 | 0.49 | 0.46 | 0.00 | 0.43 | 0.45 | 0.34 |
| S3 causal_v2 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.04 |
| S4 multistep_v2 | 0.29 | 0.15 | 0.21 | 0.21 | 0.29 | 0.15 | 0.00 | 0.29 | 0.07 | 0.12 |

## Gates (independent)

- **Foundation: PASS by the letter.** ORIGIN S0/S1 min success 1.00 (>=0.80)
  and +0.75 over frozen. Caveat: random also scores 0.88/1.00, so S0/S1 do not
  discriminate learning; the gate is weak evidence.
- **Transfer: NOT MEASURED.** No sequential source->target runner with matched
  target budget was executed; `no_transfer` only disables the skill cache and
  equals ORIGIN on S4 (0.29). The transfer gate is therefore unproven, not passed.
- **Novelty: FAIL.** ORIGIN (0.29) equals the strongest conventional baseline
  `experience_graph` (0.29) on S4 and does not beat it; no statistically
  supported benefit. The S4 gain over `dyna_q` (0.15) and `no_imagination`
  (0.15) comes from graph-based planning, which `experience_graph` already has.
- **Changed rules: FAIL.** S3 is 0.00 for every learner.
- **Imagination after foundation: FAIL.** ORIGIN 0.29 vs no-imagination 0.15 on
  S4 looks positive, but ORIGIN equals `experience_graph` 0.29, which uses no
  learned model or Q-learning. There is no evidence that imagined rollouts of
  the learned model add value over real graph replay at matched updates.

## Learning evidence

Positive: all learners beat frozen (0.00) on S2 and S4; ORIGIN 0.48 vs frozen
0.00 on S2 and 0.29 vs 0.00 on S4. Negative: no learner solves S3, and the
strongest simple baseline (`experience_graph`) matches ORIGIN on S4, so the
complex machinery (Q + Dyna + model) is not justified by measured benefit.

## Audited decision

**Investigate novelty / do not continue as-is.** Foundation passes weakly,
transfer is unproven and novelty fails against the strongest matched
conventional baseline. Per the protocol this is not a pivot (foundation did not
fail) and not a continue (transfer/novelty not demonstrated). The next
justified revision is to build the sequential transfer runner and remove
components that show no benefit (learned model rollouts) unless they beat
matched real replay.

No AGI claim is made.

## Persistent P2 transfer experiment (20 paired seeds [400..419])

Runner: DevCore connected to the persistent phase loop (acquire A x3 -> pre-transfer C -> adapt B -> retain A -> post-transfer C -> scratch C). Conditions: origin_v3, experience_graph, dyna_q, frozen, no_transfer, origin_keyword, origin_no_language. Artifacts: artifacts/v3_p2_transfer.json, artifacts/v3_p2_run.log.

| condition | acquire | pre C | adapt B | retain A | post C | scratch C |
|---|---|---|---|---|---|---|
| origin_v3 | 0.00 | 0.45 | 0.00 | 0.00 | 0.40 | 0.45 |
| experience_graph | 0.00 | 0.45 | 0.00 | 0.00 | 0.40 | 0.45 |
| dyna_q | 0.00 | 0.45 | 0.00 | 0.00 | 0.50 | 0.45 |
| frozen | 0.00 | 0.20 | 0.00 | 0.00 | 0.20 | 0.45 |
| no_transfer | 0.00 | 0.50 | 0.00 | 0.00 | 0.50 | 0.45 |
| origin_keyword | 0.00 | 0.50 | 0.00 | 0.00 | 0.45 | 0.45 |
| origin_no_language | 0.00 | 0.50 | 0.00 | 0.00 | 0.45 | 0.45 |

### Gate reassessment (learning AUC, not final success)

- Foundation: FAIL. Acquisition AUC on causal_v2 is 0.00 for ORIGIN and frozen alike; no learning signal. The earlier S0/S1 pass was on tasks that random also solves (0.88/1.00) and is not evidence of learning.
- Transfer: FAIL. Post-transfer 0.40 is below scratch 0.45; retention 0.00.
- Novelty: FAIL. ORIGIN minus experience_graph = 0.00, bootstrap 95% CI [0.00, 0.00].
- Imagination: FAIL. ORIGIN post 0.40 vs Dyna-Q 0.50.
- Language contribution: NONE MEASURED. LM-parsed ORIGIN 0.40 post-transfer vs keyword 0.45 and no-language 0.45; acquisition is 0 in all three. The language module parses instructions but does not contribute to acquired control in this implementation.

### Definitive recommendation

**DISCONTINUE this implementation (DevCore/v3) as a candidate developmental learner.** It fails the foundation, transfer and novelty gates, matches the simplest experience-graph baseline, is beaten by Dyna-Q after adaptation, and its language module adds no measurable capability. Preserve v1-hybrid, v2 and all v3 negative artifacts. Any future work should start from a redesigned learner, not from further tuning of this one.

