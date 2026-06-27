# NBA Shot Selection — MODEL VERDICT (session 2026-06-23/24)

Written after a no-sacred-cows, open-ended re-examination of "improve the model." Every number below was
produced **firsthand this session** (reading the code, loading `processed_possessions.pkl`, scoring the
trained checkpoint, and parsing the raw play-by-play) and independently reproduced by an adversarial pass.
This is the companion to `MODEL_HANDOFF.md` — read both.

## TL;DR

**The bottleneck is the data pipeline, not the model.** No reward/architecture/algorithm change can credibly
improve `results_v9/pbrs_lr1e4`, because on this dataset **the features carry essentially no shot-outcome
signal** and **the evaluation never touches real outcomes**. The "+0.239 EPSA / ~6× better than NBA players"
headline is a *circular proxy*, not an outcome result. The genuinely better path is to **rebuild the
segmentation** and **re-ground the evaluation in real `shot_made`** — then a simple supervised shot-quality
model on *repaired* data is the right artifact, and the RL machinery is retired (or kept only as an honest
"sequential RL adds nothing here" demonstration).

## The evidence chain (all firsthand; game-level split; graded on real `shot_made`)

| # | Measurement | Result | Implication |
|---|---|---|---|
| 1 | Reward proxy `zone_fg×contest` vs real makes | **AUC 0.508**, logloss/Brier worse than base-rate | The quantity the RL system maximizes is uncorrelated with whether shots go in |
| 2 | **Trained `pbrs_lr1e4` `Q[shoot]`** vs real makes | **AUC 0.498**; logloss 0.6876 vs base-rate 0.6875 (*worse than a constant*) | The model itself can't tell a make from a miss. corr(Q, proxy)=0.45 → it faithfully regressed a meaningless proxy |
| 3 | Best supervised model on 9 hand features | **AUC 0.57** | Near-useless; clean NBA shot models reach 0.65–0.70 |
| 4 | Each spatial feature alone (distance, defender-dist, is_three, zone_fg) | **≈ 0.50** even in the clean <15 ft subset | No geometric signal survives |
| 5 | Only feature nominally above chance: `shot_clock` | AUC 0.54, but **statistical tie** (bootstrap CI touches 0) and **likely artifact** | Inverted FG% curve (early-clock worst), 23.4% exactly 24.0 |
| 6 | Processed data: shots placed > 30 ft | **43.8%** (bimodal spike at 38–50 ft) | Offensive-direction reflection (~45%/game) |
| 7 | **REAL play-by-play** distance vs makes (186,401 shots) | **AUC 0.588**, clean curve 58%@rim → 14%@30ft+, only 0.5% > 30 ft | The signal *exists in reality* — the pipeline destroyed it |

The eval ("EPSA", `evaluate_and_compare.py:103-116`) is just the cumulative PBRS-shaped reward built from the
same `_compute_epv`/`_compute_raw_shoot_reward` formulas the agent trains on; `shot_made` never enters, the
"Behavior" baseline is logged-action replay through the identical proxy, and the whole v9 sweep
(+0.232…+0.239) is one statistically-indistinguishable, in-sample number.

## Why the handoff's four claims all held — plus two sharper findings

- **Dead shot model** ✓ — `shot_model.predict_proba` is never called; the shoot reward is the deterministic
  `zone_fg_pct × point_value × contest_factor` (`environment.py:368-384`).
- **Circular EPSA** ✓ — see above; the metric is the training objective replayed.
- **~40% reflected data** ✓ — and **the corruption is two-layered**: (a) offensive-direction reflection
  (`determine_offensive_direction`, `02_segment_possessions.py:247-286`, sets a whole (team,quarter)'s
  direction from a single made-shot `ball_x`); **(b) broken shot-moment/shooter attribution** — even
  correctly-oriented near-basket shots show flat FG% vs distance, so the one-line direction fix (R10) is
  **insufficient** by itself.
- **Action-independent transitions** ✓ — a pass just does `current_step += 1` to the logged next point.
- **NEW — the 4-way pass choice is triply ungrounded:** identical reward across pass actions
  (`pass_distance_penalty=0`, `pass_reward=0`), `_compute_pass_reward` is dead code, and the data only ever
  logs binary `action ∈ {0=shoot, 1=pass}` (573,457 vs 100,299) with **no teammate-target label anywhere**.
  The real decision is **binary shoot-vs-continue**; the `Discrete(5)` MDP is mostly fiction.
- **NEW — the model is graded against reality for the first time and fails:** `Q[shoot]` is no better than a
  constant at predicting makes (row 2).

## Verdict on the current RL approach: **SCRAP as a shot-quality estimator; REFRAME the decision unit**

There is no target on this data for which the RL system demonstrably beats a trivial baseline, and the proxy
it optimizes is decorrelated from the one real outcome we have. Keeping it as a "recommender" is not
defensible. (Caveat acknowledged: `Q[shoot]` is an EPV-*advantage*, not a make-probability — but its proxy is
itself AUC 0.508 vs reality, so the policy optimizes noise either way.)

## Recommended path (in order)

1. **Re-ground evaluation in real outcomes (do first, parity-safe).** Replace EPSA with held-out
   **log-loss / Brier / ECE (calibration)** of P(make | state) on the 100,299 terminal shots, real `shot_made`
   label, game-level split, game-level bootstrap CIs. Co-primary = calibration (discrimination is near-chance).
   Re-score `pbrs_lr1e4` non-circularly on this (done: it ties the base rate).
2. **Rebuild the segmentation (the actual lever, parity-costly).** Robust per-(team,quarter) offensive
   direction (majority vote over many made-shot shooter positions) **and** correct shot-event attribution by
   anchoring terminal shots to the play-by-play (`pbp_2015_16.csv` carries true distance + outcome).
   **Falsifiable success test:** post-fix distance histogram goes unimodal and `corr(distance, shot_made)`
   becomes meaningfully negative (target distance-AUC ≈ 0.59, matching raw PBP).
3. **Reframe the artifact** to a calibrated **binary shoot-quality / "good-shot" detector** on repaired data
   (drop the 4-way pass head). A supervised model will likely match or beat any RL variant — which, stated
   honestly, *is* the publishable finding.
4. **If a sequential-RL story is required for the course:** a one-step IQL/Expected-SARSA *bandit* on
   {shoot, continue} with a realized-points terminal. Its expected tie with a supervised regressor is the
   rigorous proof that sequential RL adds nothing here.

## Honest framing guardrails (from the adversarial pass)

- Do **not** ship the current-data supervised model as a "detector": its only signal is `shot_clock`, the lift
  is a **statistical tie** with the base rate, and `shot_clock` is itself probably a segmentation artifact.
  Lead with the **audit + the geometry-repair plan**, not a near-null detector.
- Do **not** repeat the EPSA sin of reporting in-sample proxy numbers to 3 decimals as a ranking.
- The public-facing "~6× better than NBA players" claim is not an outcome result and should be retired or
  heavily caveated until step 1–2 are done.

## Reproduce

Scripts (in the session scratchpad): `verify_data.py` (distributions), `ceiling.py` / `ceiling2.py`
(supervised ceiling + near-basket subset), `rl_probe.py` (score the checkpoint vs `shot_made`),
`pbp_signal.py` (raw PBP signal), `shotclock.py` (ablation showing shot_clock is the only/suspect signal).
All run with `venv/bin/python` against the repo.
