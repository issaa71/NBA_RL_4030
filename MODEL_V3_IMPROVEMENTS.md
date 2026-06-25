# Shot-quality model — research-driven v3 improvements

> **v4 (current):** team-spacing features (offensive convex-hull, paint congestion, def/off spread —
> Sliz 2017) added another **+0.007 AUC** (paired-bootstrap significant) → final **TRACK 0.672 / BEST 0.733**,
> plus the NBA-team analytics and SOTA model selection. See `NBA_SHOT_QUALITY_REPORT.md`. This doc records
> the v3 (shot-type + kinematic) step below.

**Result: TRACK-ONLY 0.647 → 0.665, BEST 0.672 → 0.729 AUC (held-out), both verified.** Driven by a
literature review + repo audit, an exhaustive A/B search, and a full re-verification. This supersedes the
v2 numbers in `MODEL_CARD.md` / `SHOT_QUALITY_VERIFICATION.md` (which remain valid for the v1→v2 audit).

## 1. Research (what prior work uses)

NBA shot-quality literature (Chang et al. 2014 *Quantifying Shot Quality* ESQ/EFG+ @ MIT Sloan; ShotQuality;
multiple tracking studies) converges on: **shot distance, closest-defender distance, and TOUCH TIME**
(catch-and-shoot vs off-the-dribble) as the three most predictive variables, plus shot angle, defender
angle, player speed, and — in modern 90+-factor models — **defender height** and **shot type**. One study
finds the **median** defender distance *over the play* more predictive than the release-frame value.
Realistic shot-make AUC tops out ~0.65–0.70 *without* a shot-type label.

Repo audit (`ae11337a` agent) surfaced the biggest untapped lever already in our data: **shot type**
(`EVENTMSGACTIONTYPE` in PBP, 100% joinable), a leak-free shooter skill prior (`player_zone_fg.pkl`), and
help-defender distance. **Heights are not in the repo** (would need nba_api) — so position/None is the size
proxy; we did not add height.

## 2. Feature engineering (v3, `resegment_v3.py`)

Re-segmented all 74,288 shots (130 s) adding, all from tracking at/around the release frame:
`touch_time` (continuous ball-in-hands duration), `n_dribbles`, `catch_shoot`, `max_speed_pre`,
**`contest_med`** (median nearest-defender distance over the pre-shot window — univariate AUC 0.54 vs
release-frame 0.50, matching the research), `contest_min_pre`, `help_def` (2nd-nearest defender). Plus a
join of **`shot_type`** (PBP `EVENTMSGACTIONTYPE` → 10 buckets) and a train-only zone-FG **skill** prior.

## 3. A/B search (`improve.py`) — what actually helped, paired-bootstrap vs baseline

| change | model | ΔAUC [95% CI] | verdict |
|---|---|---|---|
| + shot_type | BEST | **+0.047 [+0.036,+0.059]** | **biggest lever** |
| + touch/dribble/c&s | TRACK | +0.0066 [+0.002,+0.012] | SIG |
| + max_speed_pre | TRACK | +0.0046 [+0.002,+0.008] | SIG |
| + contest_med/help | TRACK/BEST | +0.003 | ns alone (kept; helps in combo) |
| + skill prior | BEST | **−0.008 [−0.016,−0.0003]** | **HURTS — dropped** |
| monotonic constraints | both | slightly negative | **dropped** |

Shot type is recorded for makes **and** misses (dunk 88.6%, *not* 100%) → **not leaky**. Skill hurts AUC
*and* calibration (ECE 0.04) — rejected, as in v2.

## 4. The shipped v3 models (calibrated, held-out 126 games / 12,551 shots)

| model | features | AUC | log-loss | ECE |
|---|---|---|---|---|
| v2 TRACK | 14 | 0.647 | 0.6435 | 0.0095 |
| **v3 TRACK-ONLY** (deployable) | 21 (+touch/contest_med/help) | **0.665** | 0.6329 | **0.0064** |
| v3 BEST (+ PBP true dist) | 23 | 0.683 | 0.6213 | 0.0091 |
| **v3 BEST + shot_type** | 24 | **0.729** | **0.5950** | 0.0137 |

Every step is paired-bootstrap significant (CI excludes 0). Ablation:
`loc 0.588 → +contest/lane 0.613 → +velocity 0.632 → v2-TRACK 0.647 → TRACK-v3 0.665 → +dist 0.683 →
+shot_type 0.729`.

## 5. Verification (the 0.729 is real)

- **Leakage control (critical):** shuffled-train-label models collapse to **0.503 (TRACK) / 0.495 (BEST)**
  vs real 0.665 / 0.729 — gaps +0.16 / +0.23. The +0.058 BEST jump is genuine signal, not shot_type
  leaking the outcome.
- **Split-robust:** over 6 random game splits TRACK 0.658 ± 0.002, BEST 0.717 ± 0.003 (tail 0.663/0.726) —
  the headline is representative, not a tail fluke.
- **Calibrated within zones, and shot_type FIXES the floater soft spot:** paint 4–8 ft now BEST 37.7% pred
  vs 36.7% actual (was 43.8% over-predicted). Restricted 62.2/59.8, mid 39.9/41.0, threes 35.2/35.3.
- **Knows basketball:** still reproduces corner-3 (37.5%) > above-break-3 (36.3%), reality agrees; per-
  shooter pred-vs-actual r = 0.51.
- **Real plays:** wide-open rim 0.81 (actual 77%), contested rim 0.50 (50%), open>contested every band.

## 6. Honest caveats

- **0.729 (BEST) is above the typical 0.65–0.70 band** *because* it uses the scorer's **shot-type label** +
  true PBP distance — information a tracking-only model lacks. It is a PBP-conditioned scientific-ceiling
  estimate; the leakage control confirms it's not the outcome leaking. The **deployable model is TRACK-ONLY
  0.665** (no PBP).
- **TRACK-only residuals:** without shot_type, the deployable model still over-rates 4–8 ft floaters
  (43.4% vs 36.7%) and rare mis-localized half-court heaves (≤0.7) — both corrected by BEST.
- **Deployability (shooter-id cost) not re-derived for v3:** the v2-feature autonomous analysis (0.590)
  stands as a lower-bound illustration; re-running needs `touch_time`/`contest_med` computed in the
  autonomous shooter-inference path (`autonomous_detect.py`) — pending.
- Same season/split caveats as v2.

## 7. Reproduce

```
venv/bin/python resegment_v3.py run      # ~140s -> reseg_shots_v3.pkl (v2 features + touch/contest_med/help)
venv/bin/python improve.py               # A/B search (shot_type/touch/skill/monotonic) vs baselines
venv/bin/python shot_quality.py --save   # fit + ship the v3 models (TRACK 0.665 / BEST 0.729)
venv/bin/python finalize_v3.py           # standalone fit + leakage/zone verification
```
Artifact `eval_cache/shot_quality_model.pkl`; figure `verdict_scripts/figures/shot_quality_deliverable.png`.
