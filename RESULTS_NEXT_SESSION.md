# RESULTS — Outcome-grounded re-evaluation session

**Branch:** `outcome-grounded-eval` (off `main`). Started from the verdict in
`NEXT_SESSION_HANDOFF.md`: *the data pipeline, not the model, is the ceiling.* This session
**executes** the §8 work plan (A→B→C→D) and records every number, plot, and decision-rule
pass/fail as it goes. Nothing here is pushed or deployed.

Split used everywhere: the env's **sorted-tail game split** (504 train / 127 test games,
80,355 train / 19,944 test shots, test FG% 44.71%) via `load_and_preprocess_dataset` — NOT
`test_game_ids.json`. All grading is on real `shot_made`; CIs are game-level bootstrap (2000×,
resample whole test games, seed 42).

---

## STEP A — Outcome-grounded evaluation `[parity-safe]` ✅ DONE

**Deliverable:** `evaluate_outcomes.py` (reusable + importable). Replaces the circular "EPSA"
(cumulative PBRS-shaped reward) with held-out **log-loss / Brier / ECE + reliability diagram /
AUC** on real `shot_made`, with game-level bootstrap 95% CIs and **paired** bootstrap CIs of the
difference vs the base-rate and vs `pbrs_lr1e4`. Re-scores `pbrs_lr1e4` (`Q[shoot]`, Platt-scaled
on train) as a first-class entry. Caches the per-shot table to `eval_cache/shot_table.npz` so
Step B never reloads the 864 MB pickle.

Run: `venv/bin/python evaluate_outcomes.py`  ·  Figure: `verdict_scripts/figures/stepA_reliability.png`

### Results (test = 19,944 shots, 127 games, realized FG% 44.71%)

| predictor | log-loss | Brier | ECE | AUC |
|---|---|---|---|---|
| base_rate (constant 0.4439) | **0.6875** | **0.2472** | 0.0031 | 0.5000 |
| logistic_distance | 0.6877 | 0.2473 | 0.0035 | 0.5070 |
| reward_proxy (zfg×contest, /3) | 1.5398 | 0.3983 | 0.3862 | 0.5078 |
| **pbrs_lr1e4** (Platt Q[shoot]) | **0.6876** | **0.2472** | 0.0038 | **0.5022** |

### Paired game-level bootstrap (predictor − reference); CI excluding 0 == significant

- **pbrs_lr1e4 − base_rate:** log-loss `+0.0001 [−0.0002, +0.0003]`, Brier `+0.0000 [−0.0001, +0.0002]`, AUC `+0.0022 [−0.0073, +0.0123]` → **TIE on every metric.**
- **logistic_distance − base_rate:** all metrics tie (AUC `+0.0070 [−0.0049, +0.0192]`).
- **reward_proxy − base_rate / − pbrs:** SIG **WORSE** on log-loss/Brier/ECE (it is an EV, not a probability, and is decorrelated from makes; AUC ~chance).

### Verdict (decision rule from handoff §6)

> The first honest, non-circular test of the trained model: **`pbrs_lr1e4` ties the base-rate**
> (log-loss 0.6876 vs 0.6875). Its value head is no better than a constant at predicting real
> makes. This reproduces handoff finding #2 (Q[shoot] AUC ≈0.498→**0.502** here) firsthand on the
> canonical split. The reliability diagram shows base_rate / logistic_distance / pbrs all collapse
> to a single calibrated-but-non-discriminating dot at the base rate; the reward proxy is badly
> miscalibrated. **The model carries no outcome signal; EPSA was measuring its own loss.**

---

## STEP B — Honest supervised baselines `[parity-safe]` ✅ DONE

**Deliverable:** `supervised_baselines.py`. Reuses the Step-A metric + cache (no pickle reload for
part i). Figure: `verdict_scripts/figures/stepB_shotquality_reliability.png`.

### (i) Calibrated shot-quality model — P(make | pre-shot state)

| model | log-loss | Brier | AUC | beats base-rate? | beats pbrs? |
|---|---|---|---|---|---|
| base_rate | 0.6875 | 0.2472 | 0.500 | — | — |
| pbrs_lr1e4 (Platt Q[shoot]) | 0.6876 | 0.2472 | 0.502 | tie | — |
| logistic_distance | 0.6877 | 0.2473 | 0.507 | tie | tie |
| **GBM 9-feat (calibrated)** | **0.6823** | **0.2446** | **0.561** | **SIG better** | **SIG better** |
| logistic shot_clock ONLY | 0.6857 | 0.2463 | 0.540 | SIG (brier) | SIG better |
| GBM 9-feat **− shot_clock** | 0.6859 | 0.2464 | 0.535 | SIG better | SIG better |
| logistic invariant, **no shot_clock** | 0.6879 | 0.2474 | **0.509** | **tie** | tie |

**Decision rule (handoff §6):** a model beats `pbrs_lr1e4` only if log-loss **and** Brier improve with
the paired game-level bootstrap CI excluding 0. The calibrated 9-feature GBM **does** clear that bar
(Δlog-loss −0.0054 [−0.0084,−0.0024], ΔBrier −0.0027 [−0.0041,−0.0012], both SIG).

**But the honest reading — corruption is the ceiling (do NOT manufacture a win):**
- The absolute gain is **negligible**: Δlog-loss ≈ 0.005 over a constant, AUC 0.561 (clean NBA shot
  models reach 0.65–0.70). It "wins" only because `pbrs_lr1e4` itself ties a constant.
- **The entire lift is carried by `shot_clock`** (the ablation row): `shot_clock` *alone* recovers
  AUC 0.540, while the reflection-invariant geometry features **without** `shot_clock` give AUC 0.509
  — a **statistical tie with the base-rate**. There is no geometric shot-quality signal.
- And `shot_clock` is itself a **suspect segmentation artifact** (open-Q #1; re-checked in Step D
  below). So the supervised "win" is a tie-plus-one-suspect-feature, **not** a credible detector.
- ⇒ Ship the model *with the audit*, never as a "shot-quality detector" headline (handoff §7 caveat).

### (ii) Binary shoot-vs-continue behavior cloning (the only real action label)

Test = 130,558 decision points, shoot-rate **15.3%** (so an all-continue classifier scores **84.7%
accuracy** — which is why accuracy is the wrong metric). Reported as **PR-AUC on the minority shoot
class**:

| model | PR-AUC(shoot) | baseline | lift | ROC-AUC |
|---|---|---|---|---|
| GBM | **0.219** | 0.153 | **1.43×** | 0.607 |
| logistic | 0.209 | 0.153 | 1.36× | 0.595 |

Modest but real **descriptive** signal — *when* players shoot is somewhat predictable (top feature:
`distance_to_basket`, 0.57 importance). This is imitation, not outcome quality; it does not contradict
the null on `shot_made`.

### (iii) Receiver-prediction model (F6, descriptive)

449,153 train / 107,353 test pass-steps. Majority-slot (nearest teammate) baseline **36.5%**; GBM
top-1 **38.2%** (**+1.6 pp only**). Who-received is barely predictable from the teammate
openness/FG/distance features — consistent with §5b (relative geometry / openness is corrupted; logged
players pass to the most-open teammate *below* chance). Descriptive and weak.

**Step B verdict:** every outcome-grounded result is a tie-or-negligible edge that collapses to the
base-rate once `shot_clock` is removed. **The honest finding is "corruption is the ceiling," exactly
as predicted.** The two descriptive models (shoot-vs-continue, receiver) carry mild action-imitation
signal but say nothing about shot quality.

---

## STEP C — Retract / recast stale claims `[parity-safe]` ✅ DONE (on-branch) + 🔶 web-demo flagged for review

Recast the circular-proxy claims to honest framing, using my firsthand Step-A numbers. **Applied on
this branch:**
- **`README.md`** — replaced "EPSA +0.246 / 55.4% agreement / 811 bad shots / 4,476 missed
  opportunities" with an evaluation caveat + the honest outcome table (pbrs ties base-rate); the
  Results table is now labelled "circular proxy — not outcome-grounded" and paired with the honest one.
- **`ARCHITECTURE.md`** — Results section marked RETRACTED as outcome claims; "Key Findings" rewritten
  to lead with "the evaluation, not the policy, was the problem." Architecture description kept (it is
  accurate).
- **`HANDOFF.md`** — "Best Models" EPSA section caveated as circular proxy.
- Kept the genuinely-true claims everywhere: per-entity Deep-Sets architecture, PBRS (policy-invariant;
  negative-Q-by-design), TS↔Python parity ≤1e-4.

**NOT applied — left for human review** (guardrail 3: do not modify the deployed web demo
`~/Documents/nba-rl-sim`): the web-demo `README.md` "+0.273 vs +0.044 / 127,353 decision points"
headline and the portfolio case-study page (`app/projects/nba-shot-selection/page.tsx`) carry the same
proxy claim. The exact proposed recast text is in **`WEB_DEMO_README_RECAST.md`** for a human to apply.

---
