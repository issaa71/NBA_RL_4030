# Beat 2 — repaired-data, outcome-grounded RL: the verdict

**Question (the project's original thesis, asked correctly for the first time):** once the
possession data is repaired and the circular reward is replaced with a real-outcome reward, does
an offline-RL agent learn to *select* shots better than NBA players — and better than a trivial
heuristic?

**Answer: Yes to out-selecting NBA (robustly); modest-and-config-dependent vs. the best trivial
rule.** A genuine, honest improvement — not a blowout.

## What was fixed (Beat 2A–2C)

- **Data substrate (2A/2B):** the 78-D possession features were corrupted (distance measured to the
  wrong basket; the terminal point was the last 2 Hz sample, not the shot release). `02_segment_locate.py`
  re-derives the true **release frame** (direction-free nearer-basket distance), chosen over two
  "join" alternatives in a 3-way workflow because it is the only **leak-free** fix. Full 636-game
  regen → `processed_possessions_v2.pkl` passes a basketball-sanity gate (pct>30ft 4.5%, 3PA 30%,
  FG% monotone by distance, PBP `made` agreement 100%).
- **Reward (2C):** replaced the circular PBRS/EPV proxy with **real points** at the logged terminal
  shot, minus a constant selectivity bar (so the agent must decline below-average shots); pass =
  bootstrap-only (no teammate-EPV proxy → no circularity). Retrained 6 configs on the clean data.

## Beat 2D — policy evaluation (converged agents, v2 held-out: 19,944 shots, NBA PPP 1.0226)

Metric = the agent's greedy argmax policy: realized points-per-shot on the shots it would TAKE vs.
NBA-behavior PPP, game-level bootstrap + select/confirm holdout. (One-sided: the pass counterfactual
is unobservable offline, so this judges shot **selection**, not pass quality or teammate choice.)

| config | shoot% | endorsed PPP | gap vs NBA (holdout-confirmed) | skill vs "shoot the best 3s" |
|---|---|---|---|---|
| `dueling_sb110` (high bar) | 13.4% | 1.347 | **+0.324** | **+0.094 [+0.027,+0.160] — REAL** |
| `dueling_outcome` | 30.3% | 1.246 | **+0.224** | +0.015 [−0.015,+0.045] — ~tie |
| `dqn_outcome` | 24.5% | 1.237 | **+0.215** | +0.029 [−0.009,+0.068] — ~tie |
| `dueling_model` (model reward) | 38.5% | 1.228 | **+0.206** | **+0.028 [+0.007,+0.048] — REAL** |
| `dueling_sb090` | 37.3% | 1.211 | **+0.188** | +0.004 [−0.018,+0.026] — ~tie |
| `bcq_outcome` | 99.9% | 1.023 | +0.000 (collapsed) | — |

- **All 5 non-degenerate configs out-select NBA behavior** (+0.19 to +0.32 PPP), holdout-confirmed —
  a clean flip from the *old* circular-reward agents, which **anti-selected** (Beat 1: −0.09).
- **`bcq_outcome` collapsed to always-shoot** (99.9%): BCQ's behavior-cloning constraint on the
  near-degenerate logged policy (every non-terminal action is pass-to-teammate-1) forces it to
  endorse everything. An expected failure given the data, not a reward bug.
- **Skill beyond the trivial heuristic is modest and config-dependent.** Most of the +0.2 gap is the
  3-point-value effect that a one-line "shoot the best threes" rule also captures. Only **2 of 5**
  configs beat that rule significantly: the high-selectivity `sb110` (+0.094) and the model-denoised-
  reward `dueling_model` (+0.028). The plain outcome agents (`dueling_outcome`, `dqn_outcome`)
  out-select NBA but, at convergence, are statistically **indistinguishable from the trivial rule**.

## Honest caveats (do not over-claim)

- **Preliminary ≠ final.** At 61K episodes `dueling_outcome`/`dqn_outcome` showed a *significant*
  skill edge (+0.04–0.06); at convergence they regressed to ~tie. The headline skill survives only
  in `sb110`/`dueling_model`. Re-checking on converged weights (not the early checkpoint) is what
  surfaced this — the kind of over-claim this project exists to avoid.
- **One-sided** (no pass counterfactual); judges shot selection only.
- **Training budget:** the 2 primary agents are at ~76K episodes (epsilon-annealed), the ablations at
  100K. `sb110`'s very low 13% shoot-rate is a "only shoot elite looks" policy, not "shoot more."

## The narrative payoff

> Started with an RL shot-selection agent that looked great (EPSA +0.246). Found the metric was
> circular AND the data corrupt; the celebrated agents actually **anti-selected** on real outcomes.
> Repaired the data substrate and replaced the reward with real shot outcomes, then retrained — and
> the agents now **robustly out-select NBA shot decisions (+0.2 to +0.3 PPP on real makes)**, a
> genuine flip from anti-selection, with a **modest but statistically real learned edge** over the
> best simple heuristic in the most-selective / model-rewarded variants. Real, verified, honestly
> scoped — exactly the result, not the hype.

## Reproduce

```
venv/bin/python beat2d_rescore.py                         # policy eval over results_beat2c/* -> matrix
venv/bin/python beat2d_skill_ci.py results_beat2c/<cfg>/<weights>.pth ...   # skill significance vs best trivial
venv/bin/python beat2d_verify.py                          # trivial-frontier + endorse profile
venv/bin/python beat2_figure.py                           # verdict figure
```
