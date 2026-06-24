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
