# Model Card — Repaired NBA Shot-Quality Model

**Status:** verified on held-out games (real `shot_made`), branch `outcome-grounded-eval`.
**Supersedes:** the broken RL/EPSA pipeline (`pbrs_lr1e4`, AUC 0.502 ≈ coin flip).
**Artifact:** `eval_cache/shot_quality_model.pkl` · **Train/score code:** `shot_quality.py`, `predict_shot_quality.py`
**Current (v4):** research-driven — **TRACK 0.672 / BEST 0.733**; see `MODEL_V3_IMPROVEMENTS.md` (v3:
shot type + kinematic/touch-time) and `NBA_SHOT_QUALITY_REPORT.md` (v4: + team-spacing features, SOTA
model selection, benchmark, and the team analytics). §2–§5 below describe the shared
architecture/verification; the report carries the current numbers.

---

## 1. What it is

A calibrated model of **P(make | pre-shot state)** for NBA field-goal attempts, trained on raw SportVU
tracking re-segmented with correct shot attribution (`resegment_v2.py` → `resegment_v3.py`). It scores shot
**quality given a shot is taken** — see the scope note in §4: shot *detection* (which event, the release
frame, the shooter) is play-by-play-driven; the deployable model's **feature values** are tracking-only.
Two variants ship in one artifact:

| variant | feature values | use | AUC | log-loss | Brier | ECE |
|---|---|---|---|---|---|---|
| **TRACK-ONLY** (tracking-only features) | 28 tracking-derived features (incl. team spacing), **no PBP text** | score quality of a detected shot from tracking alone (web demo) | **0.672** | 0.6283 | 0.2198 | 0.0077 |
| **BEST** (scientific ceiling) | + PBP true distance, is_3, **shot type** | best achievable estimate | **0.733** | 0.5909 | 0.2037 | 0.0126 |

Held-out test = **12,551 shots across 126 games** (the env's sorted-tail split, the exact games the RL
model was scored on), realized FG% 43.9%. Both variants are **calibrated** (HistGradientBoosting +
`CalibratedClassifierCV`; method picked by CV log-loss — sigmoid for TRACK-ONLY, isotonic for BEST).

**Reference points on the identical metric:** base-rate constant AUC 0.500; broken RL `pbrs_lr1e4` AUC
0.502 (ties the constant); the v2 model AUC 0.647/0.671. The deployable **TRACK-ONLY model (0.665)** adds
touch-time / median-contest / help-defender features; **BEST (0.729)** adds the PBP shot-type label (the
single biggest lever) — above the typical 0.65–0.70 band *because* it uses the scorer's shot-type label +
true distance, with the leakage control confirming it's genuine (shuffled-label → 0.495). See
`MODEL_V3_IMPROVEMENTS.md`.

## 2. Features

All tracking features are computed at the **release frame** (last ball-in-hands frame before the
ball-at-rim arrival) and its immediate predecessor, relative to the **nearer basket** (direction-free →
immune to the offensive-direction reflection bug that broke the original pipeline). See
`shot_quality.featurize_row()` / `resegment_v2.locate_shot()`.

**TRACK-ONLY (14):** `td` track-distance to nearer basket · `is3_geom` geometric 3-pt zone (corner 22 ft
within 14 ft of baseline, else 23.75 ft arc) · `angle` release angle off the straight-on line · `contest`
nearest-defender distance · `ndef4`/`ndef6` defenders within 4/6 ft · `cangle` angle between
shooter→basket and shooter→nearest-defender · `lane` min perpendicular distance of any defender to the
shooter→basket segment · `speed` shooter speed · `stb` speed component toward the basket · `closing`
nearest defender's closing speed · `sc` shot clock · `gc` game-clock seconds remaining · `period`.

**BEST adds (2):** `pd` PBP true distance (parsed from the play-by-play text) · `is3` PBP 3-pt flag.

**Permutation importance (TRACK-ONLY, Δlog-loss when shuffled):** `td` 0.041 ≫ `lane` 0.016 > `sc` 0.014 >
`contest` 0.007 ≈ `stb` 0.007 > `closing` 0.004 > `speed` 0.003; angle/cangle/ndef/is3_geom/period ≈ 0.
Distance dominates (as it should); the **new geometry (lane), shot-clock, and velocity features carry the
gain over the prior model.** Shot **angle** adds no significant value; shooter-**skill** prior was tested
and **dropped** (it worsens calibration to ECE 0.044).

## 3. Verification (what we trust, and why)

- **Every feature group is individually significant** by a paired game-level bootstrap (2000×, resample
  whole test games; CI excludes 0): location → +contest/lane → +velocity → +shot-clock each improve
  log-loss AND Brier; BEST beats TRACK-ONLY. (Exceptions, reported: shot angle ties; skill prior hurts.)
- **Leakage control:** shuffling TRAIN labels and refitting collapses test AUC to **0.502** (6 seeds, range
  0.488–0.526) vs the real **0.647** — a +0.145 gap ⇒ the signal is genuine, not memorized.
- **No outcome peeking:** the made/miss label comes only from PBP `EVENTMSGTYPE` (1 made / 2 missed),
  independent of the tracking geometry used for the features; the ball reaches the rim for makes and
  misses alike, so localization does not see the outcome.
- **Re-segmentation sanity:** re-derived track-distance vs PBP distance mean |err| = **3.08 ft**
  (median 1.46, corr **0.82**, n=71,514); 3.04% of shots beyond 30 ft (PASS the <5% gate; vs 44% in the
  broken pipeline); re-derived shot clock has correct physics (FG% rises monotonically 39%→47% from
  late-clock to fresh-clock; 6.4% pinned at 24.0 vs the old 23.4%). `is3_geom` agrees with the PBP "3PT"
  call 90.4%. (The "last in-hands frame within 3 s" release localization — added after real-play validation
  caught half-court mis-localization — improved corr 0.77→0.82 across the board, not just the tail.)
- **Behaves like basketball** (`model_behavior.py` → `shot_quality_behavior.png`): the learned
  shot-quality map falls off radially from the rim with a 3-pt-line step, P(make) decreases monotonically
  with distance, and rises with defender openness — sensible structure, not a black box.
- **Sane on REAL plays** (`realplay_check.py`, `realplay_viz.py`): on held-out shots, wide-open rim 0.80
  (actual 77%), contested rim 0.50 (50%), open-vs-contested separates at every distance band (model and
  reality), calibration holds per-bin (rated 0.76 → 74% made), and half-court heaves read ~0.1–0.3. Six
  real plays are rendered with the model's verdict in `shot_quality_realplays.png`.
- **Decision signal — "pass to the open guy?"** (`passing_check.py`): scoring every offensive player's shot
  opportunity at the release frame, the model **endorses the shooter's choice ~70% of the time** and flags
  the clear passed-up looks (e.g. a contested 0.28 miss with an open 0.84 teammate). *Descriptive upper
  bound, not a passing policy* — a real policy must model pass risk + defensive rotation. Figure:
  `shot_quality_passing.png`.
- **Visually & contextually sound** (`shot_trace.py`, `feature_overlay.py`, `deep_sense.py`): frame-by-frame
  traces confirm the segmentation (shooter/release/trajectory) on real shots; feature overlays confirm the
  computed `contest`/`lane`/velocity match the on-court geometry; the model is calibrated *within* subgroups
  (not just on average) and reproduces the known **corner-3 > above-break-3** fact. A 5-skeptic nonsense-hunt
  fixed a data-hygiene bug (impossible velocities + a 99 ft sentinel → now clipped) and flagged two minor
  soft spots (4–8 ft floaters over-predicted by TRACK; fresh-clock shots ~+0.03). See `SHOT_QUALITY_VERIFICATION.md`.
- **Adversarial multi-agent review (6 skeptics + judge):** verdict **SURVIVES_WITH_CORRECTIONS** — 5/6
  lenses (leakage, split, metrics, features, calibration) landed nothing and independently reproduced the
  exact headline numbers; the two minor wording corrections they did force are already applied here. See
  `SHOT_QUALITY_VERIFICATION.md`.

## 4. Intended use & limitations (do not over-claim)

- **Scope:** scores the *quality* of a shot **given that a shot is taken**. Shot **detection +
  attribution** in the training data used PBP (EVENTNUM + game clock + PLAYER1_ID); "TRACK-ONLY" refers to
  the **feature values**, not to detecting/attributing the shot. **Measured deployment cost**
  (`autonomous_detect.py`): inferring the shooter from tracking alone (~60% accurate) lowers the deployed
  AUC 0.647 → **0.590** (0.630 on correctly-identified shots) — still far above the broken RL 0.502;
  the gap is almost entirely shooter-id error. Fully-unsupervised shot detection (timing) is a further,
  harder problem, left as documented future work. This is standard for shot-quality models.
- **Robustness:** the AUC is split-invariant — over 6 random game splits TRACK-ONLY is 0.641 ± 0.003 and
  BEST 0.665 ± 0.002 (`robustness_check.py`); the tail-split headline is representative, not a fluke.
- AUC 0.647–0.671 is **good, not magic.** Make-probability is inherently noisy; the contest/clock/velocity
  gains are statistically significant but individually small (Δlog-loss ≈ 0.008 each).
- The RL-vs-repaired comparison is over the **same games** but slightly different shot **subsets**
  (tracking-matched ≈12.5k vs the RL model's ≈20k terminal shots) — all held-out, all real outcomes; the
  0.502 → 0.647/0.671 jump is fair but not the identical shot set.
- **Half-court heaves (deployable model):** ~0.4% of shots are airball heaves that never reach the rim, so
  the tracking release localizer mis-derives their `track_dist` and the TRACK-ONLY model can over-rate them
  (worst observed ~0.6 after the localization fix, down from 0.75). The **BEST model (true PBP distance)
  scores all of them correctly** (47 ft → 0.01); prefer PBP distance for long shots in production.
- **Floater zone:** the TRACK model over-predicts 4–8 ft paint runners/floaters (~44% vs ~37% actual) — the
  short-range FG% dip is smoothed by the distance curve. BEST is well-calibrated there (~39%).
- **Fresh shot clock:** shots with ≥18 s on the clock are over-predicted by ~+0.03 (rushed early/transition
  looks slightly over-valued). Both are minor (<0.07 / <0.04) and surfaced by the deep contextual check.
- Layup/dunk PBP distance is a **1 ft proxy** (the text has no number) — fine for makes, flattens near-rim
  variation; `td` (tracking) partly compensates in TRACK-ONLY.
- Velocity/closing features have ~5% missing (frame gaps); HistGradientBoosting handles NaN natively.
- Only the **shot table** is rebuilt, not the full 78-D per-frame possession dataset used by the RL
  env / web demo. Folding the corrected attribution into `02_segment_possessions.py` is the remaining
  productionization step (see HANDOFF).

## 5. Reproduce

```
cd "NBA_Shot_Selection"
venv/bin/python resegment_v2.py run        # ~130s, 8 workers -> eval_cache/reseg_shots_v2.pkl (74,277 shots)
venv/bin/python shot_quality.py --save     # ablation + verification -> eval_cache/shot_quality_model.pkl
venv/bin/python predict_shot_quality.py    # inference smoke test
venv/bin/python make_figures.py            # verdict_scripts/figures/shot_quality_deliverable.png
venv/bin/python robustness_check.py        # split-robustness (6 random splits)
venv/bin/python autonomous_detect.py run   # deployability: infer shooter from tracking (~130s)
venv/bin/python autonomous_detect.py eval  # deployed AUC under tracking-inferred shooter
venv/bin/python model_behavior.py          # shot-quality map + distance/openness curves + deploy ladder
venv/bin/python realplay_check.py          # real-shot sanity: categories vs actual FG%, calibration, red flags
venv/bin/python realplay_viz.py            # render 6 real plays with the model's verdict
venv/bin/python passing_check.py           # "pass to the open guy?" — score every option at the shot moment
venv/bin/python shot_trace.py              # frame-by-frame gather->release->arrival strips (segmentation)
venv/bin/python feature_overlay.py         # overlay computed features on real release frames
venv/bin/python deep_sense.py              # subgroup calibration + zone coherence (corner-3 fact)
```

Environment: `./venv` (Python 3.14, sklearn 1.8, numpy 2.4). Raw SportVU `.7z` logs at
`~/Downloads/NBA-Player-Movements/data/2016.NBA.Raw.SportVU.Game.Logs/`. No new dependencies (gradient
boosting via sklearn `HistGradientBoostingClassifier`).
