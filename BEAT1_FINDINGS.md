# Beat 1 — outcome-grounded re-score of the RL sweep (verdict)

**Question:** under an honest, outcome-grounded metric (not the circular EPSA), does *any* of the
37 `results_v9/` offline-RL configs select shots better than NBA behavior on real outcomes?

**Answer: No.** No config exhibits genuine shot-selection skill. And the old-possession evaluation
substrate is itself corrupted, so no RL result on it is trustworthy — which is the prerequisite
finding for Beat 2 (corrected-data rebuild).

## Protocol (interrogated before running; see git history)

The first idea — "Q[shoot] AUC vs real makes" — was rejected: it grades the *value head*, not the
*policy*, against a target the head was never trained on (~0.5 expected by construction). Final
protocol reports BOTH as co-primary:
- **Track A (value-head diagnostic):** raw Q[shoot] AUC vs real `shot_made` (no Platt — monotone).
- **Track B (policy test, the real decision):** each agent's greedy argmax over 5 actions at every
  terminal taken shot (BCQ uses its BC mask). Endorse (a==0) vs decline (a∈1-4); realized
  points-per-shot = `shot_made × (3 if is_three else 2)`. Bar = **NBA-behavior PPP** (game-level
  bootstrap CI excluding the bar + a select/confirm holdout split). One-sided: the pass
  counterfactual is unobservable offline.

Reproduction sanity: `pbrs_lr1e4` Q-AUC = **0.498**, matching the documented value exactly.
Set: 19,944 held-out terminal shots, NBA PPP **1.1449**. 37 configs scored, 6 skipped (no weights).

## Finding 1 — the EPSA-winners ANTI-select (forensic payoff)

The whole `pbrs_*` family — the EPSA "winners," including the flagship `pbrs_lr1e4` — endorses
*worse* shots than it declines: endorsed PPP ≈ 1.05 vs NBA 1.145, gaps **−0.06 to −0.10**, all CIs
excluding zero below, holdout-confirmed. Mechanism: `pbrs_lr1e4` endorses ~75% the *same* shots as
the EV-proxy `zone_fg × contest`, and that proxy has a **negative** realized-PPP gap at every shoot
rate (−0.13 to −0.23). **The reward the project maximized is anti-correlated with real points**; the
circular metric hid it perfectly.

## Finding 2 — the apparent "selectors" are the 3-point multiplier on broken features

7 reward-shaping configs (`sb*`/`baseline_055`, higher `shoot_baseline` ⇒ lower shoot rate) post
endorsed-PPP **+0.07 to +0.12** above NBA, holdout-confirmed. Chased to ground, it is **not**
learned selection:
- They endorse **~92% three-pointers** at a logged **40 ft**, with realized FG% *lower* than what
  they decline (43.5% vs 45.2%) — higher PPP only because 3s pay 3.
- **Not player identity:** permuting the player-ID embedding inputs barely moves the gap (Δ≈0.00–0.03);
  endorsed vs declined shooter prior-FG% is flat (44.0 vs 44.4).
- **Dominated by a one-liner:** "shoot every 3" gives **+0.193** — bigger than all `sb*` gaps.

## Finding 3 — the substrate is corrupted

Those "threes" make at **44.6%** (real NBA 3P% ≈ 36%) and are logged at **40 ft** (a real 3 is
23.75 ft). `is_three` / `distance_to_basket` / `ball_handler_zone_fg_pct` are demonstrably broken —
which is why even a points-corrected EV-proxy frontier stays negative. **No PPP-based RL evaluation
on the old possession data can be trusted.**

## Verdict / implication

No genuine RL selection skill anywhere; the celebrated agents anti-select; the apparent winners are a
trivial points-multiplier artifact on corrupt features. **Beat 2 (fold corrected attribution into the
possession rebuild + an outcome-grounded reward) is the prerequisite to ask the RL question honestly.**

## Reproduce

```
venv/bin/python beat1_rescore.py --n_boot 2000   # all 37 configs, both tracks, holdout -> eval_cache/beat1_results.json
venv/bin/python beat1_verify.py                  # trivial-selector frontier check (note: proxy omits POINTS by design)
venv/bin/python beat1_anomaly.py                 # sb* characterization: profile + player-id ablation + corrected baselines
```
