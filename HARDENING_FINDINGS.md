# Hardening the verified result — leak fix + robustness of the skill edge

This is the canonical record of the post-verdict hardening pass. The Beat-2 verdict
(`BEAT2_FINDINGS.md`) was: the repaired, outcome-grounded agents **out-select NBA**
(+0.19–0.32 PPP) and beat a trivial "shoot the best threes" rule by a **modest but
statistically significant** margin **in 4 of 5 configs**, on a **single** sorted-tail
game split. Two honest weaknesses remained, and this pass closes both:

1. a documented **selection-mask leak** in the Track-3 decision layer (shot model trained
   on a random split, scored on a game split), and
2. the skill claim rested on a **single train/test split** — was "4/5 significant"
   robust, or split-lucky?

**Bottom line: both hold up.** The leak fix barely moves the numbers, and a full 5-fold
cross-validated *retrain* confirms the single-split verdict was not split-lucky.

---

## B2 — sorted-tail refit of the shot-quality model (leak fixed)

`build_shot_model_v2.py` previously split shots with `train_test_split(random_state=42)`,
so the make-probability model saw ~80% of the decision-layer **test** shots during its own
training. It now trains on the decision layer's **sorted-tail game split** (the same one
`decision_layer.py` / `decision_ope.py` use), so its train games are disjoint from the
test games. `environment.py:load_and_preprocess_dataset` is unchanged for this path.

| metric | leaky random split | leak-free game split |
|---|---|---|
| make-model test AUC | 0.580 | **0.570** |
| decision-layer endorsed PPP (headline bar) | 1.208 | **1.197** |
| gap vs NBA (game-bootstrap CI) | +0.185 [.166,.205] | **+0.174 [.155,.194]** BEATS |
| rate-matched skill vs trivial | +0.061 [.042,.080] | **+0.054 [.035,.074] REAL** |
| OPE cross-checks (WIS / DR) | 1.235 / 1.218 | 1.221 / 1.207 (agree w/ realized 1.194) |
| Manski total-policy bound | [0.573, 2.149] | [0.584, 2.116] (still straddles NBA anchor) |

The ~0.01 AUC drop is the "mildly in-sample-optimistic" effect `DECISION_LAYER_FINDINGS.md`
predicted — **real but low-severity**. Every headline (beats NBA, beats trivial, partial
identification of the full policy) survives with small, honest shrinkage. The leak caveat in
`DECISION_LAYER_FINDINGS.md` is now **resolved**, not just bounded.

---

## B1a — within-held-out-test stability (edge is broad, not concentrated)

`beat2d_skill_folds.py`: holding each trained agent fixed, recompute the rate-matched skill
within K=5 **disjoint subsets** of the held-out test (×3 fold-assignment seeds = 15
estimates/config). This asks: is the +0.06 edge spread across held-out games, or driven by a
few? (It does **not** vary the train/test boundary — see B1b for that.)

| config | full skill | fold mean ± sd | folds positive |
|---|---|---|---|
| dueling_sb110 | +0.094 | +0.095 ± 0.069 | 13/15 |
| dqn_outcome | +0.061 | +0.060 ± 0.041 | 14/15 |
| dueling_outcome | +0.060 | +0.058 ± 0.044 | 14/15 |
| dueling_model | +0.028 | +0.029 ± 0.019 | **15/15** |
| dueling_sb090 | +0.004 | +0.004 ± 0.025 | 8/15 (noise) |

For the 4 significant configs the fold mean ≈ the full skill and 13–15/15 disjoint subsets are
positive → **broad, not concentrated**. The ~tie config (`sb090`) sits at a coin-flip 8/15,
exactly matching its non-significant CI.

---

## B1b — 5-fold cross-validated RETRAIN (train/test-boundary robustness)

**Why a retrain was required.** The agents were trained on a fixed 80% of games. A cheap
"eval on K random splits" is **statistically invalid** here: any re-partition moves training
games into the test set, so the agent would be scored partly on data it trained on
(in-sample optimism). The only valid boundary test is to **retrain one agent per fold**.

**Design** (`run_cv.py` / `eval_cv.py`, config-gated `cv_k/cv_fold/cv_seed` split in
`environment.py`): 5 game-disjoint folds (631 games → 127/126/126/126/126). For each fold k:
(1) refit a **fold-local** shot model on fold-k train games only — the hybrid/model rewards
both consult the model, so a global model would re-introduce the B2 leak per fold; (2) retrain
each of the 5 non-degenerate configs to the full **100K episodes** on fold-k train games;
(3) score the rate-matched skill vs the trivial rule on fold-k's **held-out** test games, with
a game-level bootstrap CI. **25 retrains, ~12.5h, all rc=0.** (`bcq` excluded — it collapsed
to always-shoot in Beat 2.)

### Result — significant in N/5 folds

| config | sig folds | skill mean ± sd | NBA gap mean | per-fold skill (f0..f4) |
|---|---|---|---|---|
| `dueling_model`   | **5/5** | +0.047 ± 0.013 | +0.195 | +.052 +.057 +.029 +.037 +.063 |
| `dueling_sb110`   | **4/5** | +0.090 ± 0.025 | +0.262 | +.077 +.055 +.103 +.130 +.085 |
| `dqn_outcome`     | **4/5** | +0.069 ± 0.027 | +0.227 | +.062 +.043 +.063 +.120 +.056 |
| `dueling_outcome` | **4/5** | +0.049 ± 0.028 | +0.211 | +.021 +.037 +.046 +.102 +.041 |
| `dueling_sb090`   | 3/5     | +0.028 ± 0.013 | +0.168 | +.017 +.028 +.036 +.047 +.012 |

### Verdict

- **Out-selecting NBA is boundary-robust: 25/25 config-folds beat NBA** (+0.16 to +0.30 PPP).
  Zero exceptions across every config and every split.
- **The skill edge over the trivial heuristic is real and modest, and NOT split-lucky.**
  Significant in **20/25 config-folds**; the **point estimate is positive in all 25** — no fold
  ever shows the agent worse than the heuristic. The 4 configs significant on the original split
  reproduce at **4–5/5 folds**; the one ~tie config (`sb090`) is the weakest at **3/5**, exactly
  consistent with its Beat-2 status. `dueling_model` (model-reward ablation) generalizes best —
  5/5 with the tightest spread.
- The non-significant folds are CIs grazing zero (e.g. `dqn` fold1 +0.043 [−0.005, +0.092]),
  not negatives.

**One-line honest claim (now boundary-validated):** *the regrounded agents out-select NBA shot
decisions in every cross-validation fold, and beat a strong trivial heuristic by a modest,
statistically significant margin in the large majority of independent train/test splits.*

---

## Scope unchanged

Hardening strengthens robustness; it does **not** lift the standing limits — still one-sided
(shot selection only; the pass counterfactual is unobservable offline), 2015-16 season, and
capped by the near-degenerate behavior policy.

## Reproduce

```
venv/bin/python build_shot_model_v2.py          # B2: leak-free sorted-tail refit (+ ref AUC)
venv/bin/python decision_layer.py ; venv/bin/python decision_ope.py   # B2 downstream re-run
venv/bin/python beat2d_skill_folds.py           # B1a: within-test fold stability
venv/bin/python run_cv.py                        # B1b: 5-fold CV retrain (~12h; launch detached)
venv/bin/python eval_cv.py                       # B1b: significant-in-N/5-folds verdict
```
