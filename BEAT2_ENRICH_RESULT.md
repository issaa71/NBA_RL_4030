# Strengthen-RL follow-up: does enriching the state help? — No (honest negative)

**Hypothesis.** The 78-D RL decision state lacks several features the shot-quality audit found
predictive (contest angle, lane occupancy, defender closing speed, speed-to-basket, touch-time).
Adding them might give the agent a larger genuine selection edge over the "shoot the best threes"
heuristic.

**What was done.** Built a backward-compatible, config-gated 83-D pipeline (5 features spliced into
the state at the release frame; `environment.py` + `dueling_q_network.py`/`q_network.py` route them
into the value/shoot heads when `continuous_dim>73`; existing 78-D agents still load — commit
`d61f9e6`). Regenerated the full enriched dataset (`processed_possessions_v3enrich.pkl`, gate-passing).
Retrained two configs on the 83-D state as clean A/Bs vs their 78-D versions.

**Result — no reliable improvement.** Skill = endorsed-PPP minus the rate-matched "shoot the best
threes" rule (game-bootstrap CI), v2 test set, NBA PPP 1.0226:

| config | 78-D skill | 83-D enriched skill | verdict |
|---|---|---|---|
| `dueling_outcome` (hybrid reward) | +0.060 [.020,.099] REAL | **−0.001 [−0.029,+0.027]** | regressed to ~tie |
| `dueling_model` (model reward) | +0.028 [.007,.048] REAL | **+0.038 [.019,.060]** REAL | +0.010, modest |

One config improved by ~+0.01, the other regressed to a tie — a split that's within plausible
single-seed variance. **Net: enriching the state does not reliably increase the RL's selection skill.**

**Why this is the expected outcome (not a failure of execution).**
- The enriched features are only populated at the **terminal (shot) frame** — so they inform the
  shoot-value estimate, not the mid-possession pass-vs-shoot decision.
- The feature-level lift was small to begin with (+0.0315 AUC over distance-only; absolute ~0.58).
- The deeper ceiling holds: the logged behavior policy is near-degenerate (every non-terminal action
  is pass-to-teammate-1), so there's limited decision structure for the agent to exploit.

**Conclusion.** The Beat-2 result stands as the honest ceiling: the regrounded RL out-selects NBA
(+0.19–0.32 PPP) with a modest, significant learned edge (4/5 configs) — and **state enrichment
does not push past that.** Reported as a negative because it is one.

Reproduce: `BEAT2D_CONFIG=config_beat2c_enrich_base.yaml venv/bin/python beat2d_skill_ci.py results_beat2c/<cfg>_enrich/dueling_dqn_weights.pth`
