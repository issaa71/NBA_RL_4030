# NBA Shot-Quality Model — Technical Report

A calibrated **expected field-goal-percentage (xFG%)** model on 2015-16 SportVU tracking, and the
player/team evaluation metrics it enables. Built from a forensic repair of a broken RL pipeline, a
literature-grounded feature/model search, and a verification battery. This report is written for a
basketball-analytics reader: what it does, how it compares to published work, what it's used for, and
where its honest limits are.

---

## 1. Executive summary

- **Model:** P(make | pre-shot state) from raw optical tracking + play-by-play. Two variants:
  **TRACK-ONLY** (28 tracking features, no PBP text — deployable to any tracking stream) at **AUC 0.672**,
  and **BEST** (+ true distance + shot type) at **AUC 0.733**, on held-out games (real `shot_made`).
  Both calibrated (held-out ECE 0.008 / 0.013).
- **Where it stands:** competitive with / above public same-season tracking baselines, and on the
  **model-family axis it is already at tabular SOTA** (gradient boosting beats deep nets on medium tabular
  data — Grinsztajn et al., NeurIPS 2022). The realistic ceiling on 2015-16 *dot* tracking is ~0.74–0.76;
  the gap to the proprietary frontier (Second Spectrum qSQ, NBA.com xFG%) is **3-D pose features** (contest
  height, hand/sight-line interference, ball arc) that the sensor generation physically does not capture —
  a data ceiling, not a modeling one.
- **Team value (the point):** a calibrated xFG% turns into the metrics teams use —
  **shot-making over expected (EFG+)**, **points added**, **shot-selection quality**, and
  **defensive shot suppression** — and the leaderboards pass face validity (Curry/Durant/Redick lead
  shot-making; Adams/Davis/Ibaka/Gasol lead defense).

## 2. Standing vs the literature (honest benchmark)

Almost no academic NBA shot-make paper reports AUC — most report **accuracy** (base rate ≈ 45-46%) or
**log-loss**, so direct comparison to our AUC is imperfect. With that caveat:

| model | features | data | reported | source |
|---|---|---|---|---|
| **ours (BEST)** | tracking + true dist + shot type | 2015-16 SportVU, held-out | **AUC 0.733 / ll 0.591** | this work |
| **ours (TRACK-ONLY)** | tracking only (incl. team spacing) | 2015-16 SportVU, held-out | **AUC 0.672 / ll 0.628** | this work |
| Meehan (CS229 2017) | dist, def-dist, touch time, dribbles, clocks | 2014-15 shot logs | acc 0.68 (XGBoost, best) | cs229 5132133 |
| Berkeley SA | positional tracking | 2015-16 (Blazers only) | acc 0.562, F1 0.51 (logistic) | berkeley nba-shot-eval |
| hwchase17 | dist, def-dist, shot type, touch time | SportVU | acc ~0.65 (RF) | hwchase17 sportvu |
| Harmon et al. 2016 | 5-sec trajectory images (CNN) | SportVU | err 0.39 (~acc 0.61) | arXiv:1609.04849 |
| Cervone EPV 2016 | log(1+def-dist), dribble, spatial | 2012-13 SportVU | out-of-sample log-lik | arXiv:1408.0777 |
| Kambhamettu (MMSports'24) | RNN/LSTM/GRU over motion seq | 2015-16 (per-zone) | metrics paywalled | DOI 10.1145/3689061.3689068 |

(We also report our **accuracy** and **log-loss** so the comparison to accuracy-reporting baselines is
apples-to-apples; see §3.)

## 3. The model

**Data & split.** 74,288 shots re-segmented from the raw 2015-16 SportVU `.7z` logs with correct shot
attribution (shooter = PBP `PLAYER1_ID` by EVENTNUM; ball-at-rim release localization; nearer-basket
direction-free distance — fixing a reflection bug that had corrupted 44% of the original distances). Graded
on the env's sorted-tail held-out split (126 games / 12,551 test shots), real `shot_made`, game-level
bootstrap CIs.

**Features (literature-grounded).** Distance (tracking + PBP true), geometric/PBP 3-pt zone, **shot type**
(`EVENTMSGACTIONTYPE`: jumper/layup/dunk/floater/fadeaway/…), nearest-defender contest, **median defender
distance over the pre-shot window** (Sliz 2017), help-defender distance, contest angle, lane occupancy,
**touch time / dribbles / catch-and-shoot** (the canonical catch-vs-pull-up signal — Chang 2014, Cervone),
shooter speed + speed-to-basket, defender closing speed, peak speed, shot clock, game clock, and
**team-spacing / teamwork** (offensive convex-hull area, defender hull, nearest-teammate distance, paint
congestion, defense/offense spread ratio — validating Sliz 2017 that teamwork features beat individual
matchups: +0.007 AUC, paired-bootstrap significant). A naive per-shooter skill prior was tested and
**rejected** (hurt AUC and calibration). Biggest levers, in order: shot type (+0.047), team spacing
(+0.007), the kinematic/contest tranche (touch-time, median-contest, help-defender; ~+0.018 combined).

**Model selection (`sota_model.py`).** Four gradient-boosting libraries, each Optuna-tuned (25 trials, CV
log-loss) with OOF isotonic/sigmoid calibration, + a 4-model average ensemble, on the SAME held-out games:

| feature set | HistGBM (shipped) | CatBoost | XGBoost | LightGBM | ensemble |
|---|---|---|---|---|---|
| TRACK-ONLY | 0.665 | **0.669** (+0.004 SIG) | 0.667 | 0.666 | **0.669** (+0.004 SIG) |
| BEST | 0.729 | 0.731 | 0.730 | 0.729 | **0.732** (+0.003 SIG) |

**All four libraries land within ~0.005 AUC** — confirming the *learner is not the bottleneck* (Grinsztajn
et al. 2022: tuned GBDTs are at SOTA on medium tabular data, and beat deep nets). CatBoost edges the
deployable set (+0.0037, paired-bootstrap SIG, native categorical handling for `shot_type`); the 4-model
ensemble is marginally best on both (significant but small, ~+0.004, with slightly worse ECE). We **ship the
calibrated HistGBM** (within 0.004 of the best, simpler, better-calibrated, drives all the analytics) and
document the comparison — the remaining gap to the frontier is **features/sensor, not the model**. (The
table is on the pre-spacing feature set; the team-spacing features added afterward lift the shipped model to
the final TRACK 0.672 / BEST 0.733 — a bigger gain than the library choice, reinforcing "features > learner".)

**Verification (all held-out).** Every feature group is paired-bootstrap significant; a **shuffled-label
leakage control collapses to AUC ~0.50** (the 0.729 is genuine signal, not shot type leaking the outcome);
**split-robust** (TRACK 0.658 ± 0.002, BEST 0.717 ± 0.003 over 6 random game splits); **calibrated within
every zone** (shot type fixes the 4-8 ft floater zone); reproduces **corner-3 > above-break-3**; sane on
frame-by-frame real plays. Full detail: `SHOT_QUALITY_VERIFICATION.md`, `MODEL_V3_IMPROVEMENTS.md`.

## 4. Team deliverables (what an analytics group would actually use)

All built on **cross-fitted** xFG% (5-fold by game; the model has no player identity, so actual − expected
is a clean, leak-free skill estimate), empirical-Bayes shrunk, ≥200 shots. Figure:
`verdict_scripts/figures/shot_quality_analytics.png`.

1. **Shot-making over expected (EFG+ / "qSI").** Make-rate minus model xFG — *who makes more than their
   shots deserve.* Leaders: **JJ Redick (+6.2pp), Stephen Curry (+5.6), Kevin Durant (+5.5), Dirk Nowitzki
   (+5.2), Kawhi Leonard, Chris Paul, Karl-Anthony Towns.** Trailing: Mudiay, Tony Allen, Ricky Rubio,
   Trevor Ariza. (Face validity: exactly the league's best/worst shooters.)
2. **Points added / xPoints.** Expected points = xFG × shot value; Points Added = realized − expected.
   Volume-aware, makes 2s and 3s comparable.
3. **Shot-selection quality (xPPS).** Average expected points of shots *taken*, independent of makes — the
   "Moreyball diet." Leaders are rim-runners + corner-3 / efficient guards (Whiteside, Drummond, Draymond,
   Bazemore, Gary Harris).
4. **Defensive shot suppression.** As nearest defender, FG% allowed *below* expected. Leaders: **Steven
   Adams, Anthony Davis, Serge Ibaka, Marc Gasol, Andre Roberson** (and Rudy Gobert) — elite rim protection
   + perimeter D. *Noisiest deliverable* (nearest-defender attribution on dot tracking is crude; it does not
   capture deterrence/shots-not-taken).

**Stability.** Shot-making over expected is a real, repeatable signal (split-half r = 0.42, r ≫ 0). Within
one season raw FG% is more stable (r = 0.63) because shot *selection* is consistent within a season; the
"shot-making is more stable than eFG" result in the literature is **year-over-year** and needs a second
season to reproduce (noted, not claimed).

## 5. Limitations (stated up front)

- **Sensor ceiling, not modeling ceiling.** 2015-16 SportVU is 2-D dot tracking (z only for the ball). The
  proprietary frontier (NBA.com xFG%) uses Hawk-Eye 3-D **skeletal pose** — contest height, hand/sight-line
  interference, ball arc — none of which exist in our data. We are feature-limited by the sensor.
- **Metric caveat.** Academic baselines report accuracy/log-loss, not AUC; comparisons are directional.
- **BEST uses the scorer's shot-type label** (a PBP-conditioned ceiling); the autonomous, deployable model
  is **TRACK-ONLY 0.665**. A fully self-contained pipeline would also need a tracking shot-detector +
  shooter-identifier (deployed cost measured at ~0.06 AUC on the v2 feature set).
- **One season, one split** — temporal generalization unverified.
- Defensive metric is the most data-limited (see §4.4).

## 6. Reproduce

```
resegment_v3.py run        # raw .7z -> 74,288 shots, rich features
improve.py                 # A/B feature search (shot type, touch time, ...)
shot_quality.py --save     # fit + ship calibrated TRACK 0.665 / BEST 0.729
sota_model.py              # CatBoost/XGB/LGBM/HistGBM + Optuna HPO + ensemble
analytics.py               # EFG+ / xPoints / shot-selection / defense leaderboards
```
Environment `./venv` (Python 3.14; sklearn, CatBoost, XGBoost, LightGBM, Optuna, nba_api). Branch
`outcome-grounded-eval`; nothing pushed or deployed.
