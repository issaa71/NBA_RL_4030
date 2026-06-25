# HANDOFF — next session (start here)

> **UPDATE (session 4): research-driven improvement → TRACK 0.647 → 0.672, BEST 0.672 → 0.733 AUC,**
> all verified (leakage-genuine, split-robust, calibrated; floater soft spot fixed). Driven by a cited
> shot-quality literature review + SOTA model selection (CatBoost/XGB/LGBM/HistGBM + Optuna; learner not
> the bottleneck) + an exhaustive A/B feature search: **shot type** (PBP `EVENTMSGACTIONTYPE`) is the big
> lever (+0.047); **team-spacing** features (+0.007, Sliz 2017); touch-time/median-contest/help-defender
> (+0.018); skill prior tested and rejected. Plus **NBA-team analytics** (shot-making/EFG+, shot-selection,
> defensive impact — face-validated). Full record: **`NBA_SHOT_QUALITY_REPORT.md`** + `MODEL_V3_IMPROVEMENTS.md`.
> The §0/§3 numbers below are the earlier (v2) baseline this improved on.

**Written 2026-06-24 (session 3). This supersedes `NEXT_SESSION_HANDOFF.md` as the entry point.**
Everything below was produced firsthand and committed to branch `outcome-grounded-eval`
(**not pushed, not deployed**). Numbers are reproducible from the scripts + caches noted.

---

## 0. TL;DR — the model is now built, pushed past the ceiling, and adversarially verified

Session 1 verdict: *"the data pipeline, not the model, is the ceiling."* Session 2 executed the fix and
proved a calibrated model reaches **AUC 0.636** where the RL model ties a coin flip (0.502). **Session 3
chased the documented headroom and shipped the model:**

> Re-segmenting the raw tracking with **rich, reflection-immune features** (shot angle, shooter velocity,
> contest angle, lane occupancy, closing speed, re-derived shot clock) yields a **deployable tracking-only
> shot-QUALITY model at AUC 0.647 (log-loss 0.6433, ECE 0.0089)** — which **passes the prior 0.636 ceiling
> without any play-by-play text** — and a **best model at AUC 0.671 (ll 0.6263, ECE 0.0117)**, at the
> practical NBA ceiling (0.62–0.68). The broken RL model is **0.502 (coin flip)**. A 6-skeptic adversarial
> workflow returned **SURVIVES_WITH_CORRECTIONS** — every metric independently reproduced; two minor
> wording fixes applied. Artifact: `eval_cache/shot_quality_model.pkl`; card: `MODEL_CARD.md`.

**Scope (honest):** "tracking-only" = the 14 quality FEATURE VALUES are tracking-derived; shot *detection*
(event, release frame, shooter) is still PBP-driven. A fully autonomous pipeline would add a tracking shot
detector + shooter identifier (not built).

**State of the work plan** (`NEXT_SESSION_HANDOFF.md` §8): **A, B, C, D done; the model is built, verified,
and productionized as a shippable artifact.** What remains is folding the corrected attribution into the
full 78-D possession rebuild (`02_segment_possessions.py`) and the human-reviewed web-demo parity re-export.

---

## 1. Document read-order

| Doc | Status | Use |
|---|---|---|
| **`HANDOFF_NEXT.md`** (this) | **CURRENT — start here** | State, the verified model, what's left |
| **`MODEL_CARD.md`** | **CURRENT** | The shipped model: variants, features, metrics, intended use, limits |
| **`SHOT_QUALITY_VERIFICATION.md`** | **CURRENT** | The 6-skeptic adversarial pass + the two applied corrections |
| `RESULTS_NEXT_SESSION.md` | CURRENT — full running record | Every number, plot, decision-rule pass/fail, Steps A→E |
| `NEXT_SESSION_HANDOFF.md` | prior session — still valid for the AUDIT | F1–F7 findings, the §8 plan, §9 parity contract, gotchas |
| `MODEL_VERDICT.md` | prior — 1-page audit summary | Context |
| `README.md`, `ARCHITECTURE.md`, `HANDOFF.md` (April) | recast on-branch | EPSA claims retracted; arch description still accurate |
| `WEB_DEMO_README_RECAST.md` | proposed text, NOT applied | Recast for `~/Documents/nba-rl-sim` + portfolio page (human review) |

---

## 2. What this session did (A → D.2)

- **A — outcome-grounded evaluation** (`evaluate_outcomes.py`). Replaced circular "EPSA" with
  log-loss/Brier/ECE + reliability + AUC on real `shot_made`, game-level bootstrap 95% CIs + paired-diff
  CIs. First honest score of `pbrs_lr1e4`: **ties / marginally loses to a constant** (raw `Q[shoot]` AUC
  0.498, below chance; Platt-prob 0.502). Caches `eval_cache/shot_table.npz`.
- **B — supervised baselines** (`supervised_baselines.py`). Best old-data model AUC 0.561, lift mostly
  from a suspect `shot_clock`; shoot-vs-continue PR-AUC 0.219 (descriptive); receiver 38.2% vs 36.5%.
  "Corruption is the ceiling" on the OLD data.
- **C — retracted stale claims** in README/ARCHITECTURE/HANDOFF (kept the true ones: per-entity arch,
  PBRS, parity ≤1e-4). Web-demo + portfolio recast prepared in `WEB_DEMO_README_RECAST.md`, **not applied**.
- **D — cheap retrofit** (`stepD_signal_recovery.py`): inconclusive on the old pickle (0.5% matchable;
  caught a contaminated "AUC 0.626"). Confirmed shot-attribution is broken (18.4% made-count integrity).
- **D.2 — REAL re-segmentation + verified model** (`stepD_resegment.py`, `stepD_model.py`,
  `stepD_model_full.py`). The breakthrough — see §3.
- **Adversarial verification:** a 5-agent workflow reproduced every Step-A/B/D number from cache and
  forced one real correction (the Step-B "shot_clock is everything" overclaim → "weak, not zero"). The
  D.2 model was separately leakage-controlled (§3).

---

## 3. The shipped model (the key result)

**Session 3 — enhanced re-segmentation** (`resegment_v2.py run` → `eval_cache/reseg_shots_v2.pkl`, 632
games, **74,277 shots**, **130 s** multiprocessed). Keeps the verified core (shooter = PBP `PLAYER1_ID`
by EVENTNUM; ball-at-rim release localization; **nearer-basket** direction-free distance) and adds, all at
the release frame and reflection-immune: shot **angle**, **shooter velocity** + speed-to-basket, **contest
angle**, **lane occupancy**, **closing speed**, defenders within 4/6 ft, re-derived shot/game clock.
Re-derived distance vs PBP: **mean |err| 3.08 ft (median 1.46, corr 0.82, n=71,514)**; **3.04% >30 ft**
(PASS the <5% gate); `is3_geom` ↔ PBP "3PT" 90.4%. (Release = **last in-hands frame within 3 s** of
arrival — a fix from real-play validation that also lifted distance corr 0.77→0.82 across the board.)

**Model** (`shot_quality.py --save`, calibrated `HistGradientBoostingClassifier`, calibration picked by CV
log-loss) — graded on real `shot_made`, same 126 held-out games, 12,551 test shots, paired game-level
bootstrap (CI excludes 0):

| model | log-loss | ECE | AUC | gain |
|---|---|---|---|---|
| RL `pbrs_lr1e4` | 0.6876 | — | **0.502** | ties chance |
| loc (track-dist + is3_geom, NO PBP text) | 0.6697 | 0.0042 | 0.587 | SIG > base-rate |
| + contest / lane | 0.6585 | 0.0083 | 0.614 | **SIG** |
| + velocity | 0.6520 | 0.0086 | 0.632 | **SIG** |
| **TRACK-ONLY (+ shot clock)** | **0.6432** | **0.0085** | **0.647** | **SIG — deployable, no PBP text** |
| **BEST (+ PBP true dist/is3)** | **0.6289** | **0.0109** | **0.671** | **SIG > track-only** |

Every feature group is individually significant **except shot angle** (no gain). **Skill prior HURTS
calibration (ECE 0.044) — dropped** (as in session 2). Reliability spans **~0.08→0.96 predicted** on the
diagonal. Figure: `verdict_scripts/figures/shot_quality_deliverable.png` (AUC progression / reliability /
importance). Artifact `eval_cache/shot_quality_model.pkl`; inference `predict_shot_quality.py`.

**Verification (trust these):**
- **Leakage control:** shuffled-train-label AUC **0.502** (6 seeds 0.488–0.526) vs real 0.647 → +0.145 gap.
- **Permutation importance:** distance ≫ lane > shot-clock > contest ≈ speed-to-basket > closing > speed.
- **Adversarial 6-skeptic workflow → SURVIVES_WITH_CORRECTIONS** (see `SHOT_QUALITY_VERIFICATION.md`):
  leakage/split/metrics/features/calibration lenses each independently reproduced the exact numbers and
  landed nothing; the re-seg lens forced two minor wording fixes (detection-scope; distance stats).
- **Real-play validation** (`realplay_check.py` / `realplay_viz.py`): sane on actual shots (wide-open rim
  0.80/actual 77%, contested 0.50/50%, open>contested every band, per-bin calibrated). It caught + fixed
  the half-court mis-localization bug. Residual: ~0.4% airball heaves still over-rated by TRACK-ONLY (BEST
  handles them). Figure `shot_quality_realplays.png`.
- **shot_clock sanity:** re-derived clock monotone (FG% 39%→47% late→fresh), 6.4% pinned at 24.0 — resolves
  the old "inverted shot_clock" artifact (open-Q #1).

*(Session 2's model — `stepD_model_full.py`, AUC 0.636 — is the lineage this improved on; superseded.)*

---

## 4. Honest caveats / open questions (do NOT over-claim)

- **AUC 0.647 / 0.671 is good, not magic.** Real NBA shot-quality models live in 0.62–0.68;
  make-probability is inherently noisy. Per-feature-group gains are **statistically significant but small in
  absolute terms** (Δlog-loss ≈0.008 each).
- **The RL-vs-repaired comparison is across the same GAMES but slightly different shot SUBSETS**
  (tracking-matched ≈12.5k vs the RL model's ≈20k terminal shots). All held-out, all real outcomes; the
  "0.502 → 0.647/0.671" jump is fair, but it's not the identical shot set.
- **"Tracking-only" scopes the FEATURES, not detection.** Shot detection (event, release frame, shooter)
  is still PBP-driven. A fully autonomous live pipeline would add a tracking shot-detector + shooter-id —
  not built/evaluated; deployed AUC under detector error is unquantified.
- **Only the SHOT table was rebuilt, not the full 78-D possession dataset.** The per-frame possession state
  (all 10 players, pass lanes) used by the RL env / web demo is NOT yet regenerated. See §5.
- **Layup/dunk distance = a 1.0 ft proxy** (PBP text has no number); `td` (tracking) partly compensates in
  TRACK-ONLY. **`is3_geom` ↔ PBP "3PT" disagree ~10%** (release geometry vs official call).
- **Headroom now chased** (angle/velocity/lane/clock added). Shot angle turned out to add no significant
  value; the gains came from lane occupancy, velocity, and the re-derived shot clock.

---

## 5. What's left (prioritized for the next session)

The model itself is **done, verified, and shipped as an artifact** (`eval_cache/shot_quality_model.pkl`,
`MODEL_CARD.md`, `predict_shot_quality.py`). What remains is the full-dataset rebuild + the deployed-surface
work:

1. **Productionize the full 78-D possession rebuild** — fold the corrected attribution (shooter = PBP
   `PLAYER1_ID`, ball-at-rim release localization, nearer-basket distance) + `robust_offensive_direction()`
   (in `stepD_signal_recovery.py`) into `02_segment_possessions.py`, **store EVENTNUM** on the terminal
   decision point, and regenerate `processed_possessions.pkl` with the **`<5% >30 ft` gate**. The
   shot-table rebuild + model are already done (`resegment_v2.py` is the reference implementation of the
   feature extraction to port). Re-run `evaluate_outcomes.py` to confirm the rebuilt features carry signal.
2. **(Optional) full autonomy** — the shooter-identifier cost is now **measured** (`autonomous_detect.py`:
   tracking-inferred shooter ~60% acc → deployed AUC 0.590, 0.630 on correct IDs; see
   `SHOT_QUALITY_VERIFICATION.md`). Remaining: better ball-possession tracking to lift shooter-id, and a
   fully-**unsupervised** shot DETECTOR (timing without PBP) — a harder CV problem. Marginal feature
   headroom is small (model is at the 0.62–0.68 ceiling).
3. **Coordinated parity re-export** (`NEXT_SESSION_HANDOFF.md` §9) — feature values shift, so re-derive
   `src/engine/*.ts` in `~/Documents/nba-rl-sim` (branch `rebuild/game-viewer`), regenerate golden
   vectors + games, `npm test` (gates ≤1e-6 / ≤1e-4). **Must be human-reviewed; do not auto-deploy.**
4. **Recast the deployed portfolio** — apply `WEB_DEMO_README_RECAST.md` to `~/Documents/nba-rl-sim/README.md`
   and reframe `~/Documents/portfolio/app/projects/nba-shot-selection/page.tsx`. The story is now
   *stronger*: not "the metric was circular," but "**here is the repaired, outcome-verified model
   (TRACK-ONLY AUC 0.647 deployable / BEST 0.671, calibrated) that replaces it.**" Lead with the
   forensic-audit-with-a-payoff narrative.

---

## 6. Environment & gotchas

- **Repo:** `~/Documents/School/AI4030/RL Project/NBA_Shot_Selection`. **venv:** `./venv` (use
  `venv/bin/python`; Python 3.14, torch 2.10, sklearn 1.8). **Branch:** `outcome-grounded-eval` (off main).
- **No `timeout` binary on macOS** — don't wrap commands in it.
- **Raw SportVU:** `~/Downloads/NBA-Player-Movements/data/2016.NBA.Raw.SportVU.Game.Logs/*.7z` (636 files,
  ~6 MB each). Needs `py7zr` (installed). `resegment_v2.py run` is **multiprocessed (8 workers → ~130 s
  for all 632 games)**; 4 games have corrupt `.7z` and are skipped.
- **The eval split** = env's sorted-tail last-20% of the 631 processed game_ids (504 train / 127 test),
  loaded from `eval_cache/shot_table.npz` (`gidtr`/`gidte`). Use it for any head-to-head. NOT
  `test_game_ids.json`. (The v2 model's test = 126 of those 127 games; 1 RL game has no re-seg shots.)
- **Caches** (`eval_cache/`, gitignored, regenerable): `shot_table.npz` (Step A table + RL Q[shoot]),
  `reseg_shots_v2.pkl` (74,277 shots, rich features — the current data), `shot_quality_model.pkl` (the
  saved artifact), `shot_quality_results.json`, `step*_results.json`. The 864 MB
  `processed_possessions.pkl` loads in ~1 min and needs several GB RAM.
- **PBP:** `pbp_2015_16.csv`. Shot events = `EVENTMSGTYPE` 1 (made) / 2 (missed); distance parsed from the
  description text (`NN'`); `PLAYER1_ID` = shooter; `PCTIMESTRING` = game clock.

---

## 7. Reproduce

```
cd "/Users/issaahmed/Documents/School/AI4030/RL Project/NBA_Shot_Selection"
venv/bin/python evaluate_outcomes.py        # A — outcome-grounded eval  -> shot_table.npz + figure
venv/bin/python supervised_baselines.py     # B — supervised baselines (reuses cache)
venv/bin/python stepD_signal_recovery.py    # D — cheap retrofit test + contamination controls
venv/bin/python stepD_model.py              # D.2 — PBP-anchored shot-quality model (AUC 0.624)
venv/bin/python stepD_resegment.py run      # D.2 — raw re-segmentation (~10 min -> reseg_shots.pkl)
venv/bin/python stepD_model_full.py         # D.2 — tracking-aware model (AUC 0.636, verified)
venv/bin/python resegment_v2.py run         # E — ENHANCED re-seg (~130s, 8 workers -> reseg_shots_v2.pkl)
venv/bin/python shot_quality.py --save      # E — best calibrated model (TRACK-ONLY 0.647 / BEST 0.671) + artifact
venv/bin/python predict_shot_quality.py     # E — inference smoke test (loads the artifact)
venv/bin/python make_figures.py             # E — 3-panel deliverable figure
venv/bin/python robustness_check.py         # E — split-robustness (TRACK 0.641±0.003 / BEST 0.665±0.002)
venv/bin/python autonomous_detect.py run    # E — infer shooter from tracking alone (~130s)
venv/bin/python autonomous_detect.py eval   # E — deployed AUC under tracking-inferred shooter (0.590)
venv/bin/python realplay_check.py           # E — real-shot sanity (categories vs actual FG%, red flags)
venv/bin/python realplay_viz.py             # E — render 6 real plays with the model's verdict
```

## 8. Key files (this session, committed)

```
# session 3 (the shipped model)
resegment_v2.py             # E — enhanced raw .7z re-seg, rich reflection-immune features [probe|run], multiprocessed
shot_features.py            # E — canonical release-frame feature formulas (shared by training + autonomous)
shot_quality.py             # E — canonical featurizer + calibrated model + ablation/leakage/importance [--save]
predict_shot_quality.py     # E — inference on the saved artifact (no train/serve skew)
robustness_check.py         # E — split-robustness across random game splits
autonomous_detect.py        # E — deployability: tracking-inferred shooter -> deployed AUC [probe|run|eval]
realplay_check.py           # E — real-shot sanity (categories vs actual FG%, calibration, red flags)
realplay_viz.py             # E — render real plays on the court with the model's verdict
passing_check.py            # E — "pass to the open guy?" counterfactual decision signal
shot_trace.py               # E — frame-by-frame gather->release->arrival strips (segmentation check)
feature_overlay.py          # E — overlay contest/lane/velocity on real release frames
deep_sense.py               # E — subgroup calibration + zone coherence (corner-3) + per-shooter
make_figures.py / model_behavior.py  # E — deliverable + behavior/realplay figures
MODEL_CARD.md               # E — the shipped model: variants, features, metrics, use, limits
SHOT_QUALITY_VERIFICATION.md# E — 6-skeptic adversarial pass + applied corrections + robustness + deployability
# session 1-2 (the audit + first repaired model)
evaluate_outcomes.py        # A — reusable outcome-grounded eval library + driver
supervised_baselines.py     # B — supervised baselines (shot-quality, shoot-vs-continue, receiver)
stepD_signal_recovery.py    # D — cheap retrofit + contamination controls + robust_offensive_direction()
stepD_resegment.py          # D.2 — raw .7z re-segmentation (correct attribution) [probe|run]
stepD_model.py / stepD_model_full.py  # D.2 — first repaired models (AUC 0.624 / 0.636)
RESULTS_NEXT_SESSION.md     # full running record (Steps A→E)
WEB_DEMO_README_RECAST.md   # proposed deployed-repo recast (human review)
verdict_scripts/figures/    # stepA/B/D + shot_quality_deliverable.png + shot_quality_reliability.png
eval_cache/shot_quality_model.pkl     # the saved artifact (both variants + calibrators + held-out metrics)
```

git: `git log --oneline main..HEAD`. Nothing pushed; nothing deployed.
