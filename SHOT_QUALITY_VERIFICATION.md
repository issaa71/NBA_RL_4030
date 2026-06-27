# Adversarial verification — repaired shot-quality model

**Verdict: `SURVIVES_WITH_CORRECTIONS`.** Six independent skeptic agents (each told to *refute*, working
read-only from the saved artifact + caches) attacked the headline along distinct lenses; a seventh judge
consolidated. Five lenses landed nothing and **independently reproduced the exact headline numbers**; one
lens (re-segmentation) landed two **minor wording corrections**, both applied. The model stands.

Workflow: `verify-shot-quality` (7 agents, ~272k tokens, 71 tool uses). Method per agent: load
`eval_cache/shot_quality_model.pkl` + `reseg_shots_v2.pkl`, rebuild the canonical `gidte` test split,
score, and recompute metrics with the agent's *own* code — not trusting the printed JSON.

## Lens-by-lens

| lens | landed? | what it proved |
|---|---|---|
| **leakage** | ❌ none | `locate_shot()` never reads `made`; the label is purely PBP `EVENTMSGTYPE` (1 made / 2 miss). The ball-at-rim arrival only *windows* the release search and is not a feature. Independent shuffled-train-label refit: real 0.6442 vs shuffled mean 0.5074 (+0.137 gap). Every \|corr(feature, made)\| is small (max: lane 0.15, td 0.12) — a leaked outcome would be ~1.0. |
| **split** | ❌ none | train/test game sets disjoint (504 vs 127, intersection ∅); 74,277 rows partition exactly into 61,726 + 12,551, 0 dropped; skill prior is train-only (and dropped from shipped models). |
| **metrics** | ❌ none | Reproduced with fresh sklearn code: TRACK AUC 0.6464 / ll 0.6433 / Brier 0.2264 / ECE 0.0089; BEST 0.6713 / 0.6263 / 0.2189 / 0.0117; base-rate AUC 0.5000; RL `pbrs_lr1e4` Platt AUC 0.5022, ll 0.6876 ties base-rate ll 0.6875. All within rounding. |
| **features** | ❌ none | All 14 TRACK features map only to tracking-derived keys (none read `pbp_dist`/`is3`/`made`); velocities use the *past* predecessor frame; `geom_is3` matches NBA geometry on 9 hand spot-checks and the PBP "3PT" label 89.7%. |
| **reseg** | ⚠️ **minor ×2** | 8/8 shooter spot-checks match PBP `PLAYER1_ID`; <5% >30 ft gate passes (3.78%). **Two corrections** (below). |
| **calibration** | ❌ none | ECE stable across binning (track 0.009–0.015); reliability spans wide and tracks the diagonal; per-game AUC stable (leave-one-game-out); "0.62–0.68 band" framing is honest, not an over-claim. |

## The two corrections (applied)

1. **Detection is PBP-driven; only the feature *values* are tracking-only.** Shot detection (which event
   is a shot, the release frame, the shooter id) uses PBP `EVENTNUM` + game clock (`PCTIMESTRING`) +
   `PLAYER1_ID`. The "tracking-only / deployable" headline is now scoped as **"tracking-only shot-QUALITY,
   conditional on a PBP-detected shot."** A fully autonomous pipeline would additionally need a
   tracking-based shot detector and shooter identifier — neither built nor evaluated. (Applied in
   `MODEL_CARD.md` §1/§4, `RESULTS_NEXT_SESSION.md` Step E.)

2. **Distance-agreement stats tightened to reproduced values.** `track_dist` vs PBP distance was 3.65 ft /
   corr 0.77 at review time (not the optimistic ~3.4 ft / ~0.8 from a single-game probe); the later
   release-localization fix (§3 below) further improved it to **3.08 ft / corr 0.82** (n=71,514). (Applied
   in `MODEL_CARD.md` §3, `RESULTS_NEXT_SESSION.md` Step E.)

## Confirmed (reproduced independently by the judge)

- TRACK-ONLY AUC 0.6464 / ll 0.6433 / Brier 0.2264 / ECE 0.0089; BEST 0.6713 / 0.6263 / 0.2189 / 0.0117.
- Signal genuine: judge's own refit gave real 0.6456 vs shuffled-label 0.4959 (+0.150 gap).
- Clean split, no outcome side-channel, sound attribution (8/8), honest calibration, per-group significance.

## Honest remaining headroom (from the judge)

- Gains are real but small in absolute terms (~0.008 log-loss per feature group); AUC 0.646–0.671 sits at
  the top of the realistic NBA band — modest practical margin over a good distance+is3 baseline.
- A fully autonomous live tracking-only pipeline (shot detector + shooter identifier) is unbuilt; deployed
  AUC under detector/identifier error is unquantified.
- ~9% of shots have \|track_dist − pbp_dist\| > 10 ft (argued to be genuine driving/running shots caught
  mid-drive, not a bug); effect of that tail on label-frame alignment not separately stress-tested.
- `geom_is3` ↔ PBP "3PT" disagree ~10% (release-point geometry vs official call); impact near the arc not
  isolated.
- Verified on one 2015-16 season and one tail split; seasonal/split-robustness unverified.

---

## Follow-up: two of those open items, now closed

### 1. Split-robustness (`robustness_check.py`) — the AUC is not a tail-split artifact

The canonical head-to-head vs the RL model stays on the env's sorted-tail split (the split the RL model
was scored on). Supplementing it with **6 random game-level 80/20 splits** (AUC is calibration-invariant,
so raw HistGBM is fit):

| | tail split | 6 random splits (mean ± sd) | range |
|---|---|---|---|
| TRACK-ONLY | 0.647 | **0.641 ± 0.003** | 0.635–0.644 |
| BEST | 0.669 | **0.665 ± 0.002** | 0.662–0.667 |

The result is essentially split-invariant; the tail-split headline is representative, sitting a hair
above the random-split mean.

### 3. Real-play validation — does it make sense on ACTUAL shots? (`realplay_check.py`, `realplay_viz.py`)

Statistics and synthetic grids can hide nonsense. So we scored **real** re-segmented shots and
interrogated them like a coach. The model behaves:

| real-shot category (held-out) | model P(make) | **actual FG%** |
|---|---|---|
| wide-open rim (<4 ft, def ≥5 ft) | 0.803 | **77.1%** |
| contested rim (<4 ft, def <2 ft) | 0.497 | **49.6%** |
| open long-2 (18–23 ft, def ≥6 ft) | 0.434 | **43.0%** |
| contested long-2 (18–23 ft, def <3 ft) | 0.343 | **34.8%** |
| open 3 (def ≥6 ft) | 0.403 | **38.7%** |
| contested 3 (def <3 ft) | 0.316 | **28.5%** |
| half-court+ heave (≥32 ft) | 0.285 *(track)* / 0.089 *(best)* | **10.5%** |

- **Contested < open at every distance band**, in the model *and* in reality (e.g. 16–23 ft: open
  model 0.43 / actual 43% vs contested 0.35 / actual 36%).
- **Calibrated on real plays**, not just in aggregate: shots the model rated ~0.25/0.36/0.43/0.57/0.76
  went in 25/36/42/58/74% of the time.
- The highest-rated real shots are open layups (P≈0.95, made); the lowest are long contested jumpers.
- `realplay_viz.py` renders six real plays on the court (all 10 players + ball) with the model's verdict
  vs the outcome → `verdict_scripts/figures/shot_quality_realplays.png`.

**A real bug this surfaced, and the fix.** Real-play validation caught the deployable model over-rating
**half-court heaves** (a 47-ft shot scored 0.75). Root cause: the re-segmentation's release-search window
(1.2 s) was shorter than a long shot's flight time, so ~23% of long shots were mis-localized to a near-rim
frame → a tiny, wrong `track_dist`. Fixed (`resegment_v2.locate_shot`): take the **last in-hands frame
within 3 s** of arrival. Result: the >30 ft gate tightened 3.78% → **3.04%**, the worst heave dropped
0.75 → ~0.6, and the headline metrics were unchanged (TRACK 0.647 / BEST 0.671). **Residual caveat:** ~0.4%
of shots (airball heaves that never reach the rim) still mis-localize and are over-rated by the
tracking-only-distance model; the **BEST model (true PBP distance) scores all of them correctly** (47 ft →
0.01). For production, prefer PBP distance for long shots when available.

### 2. Deployability — cost of a tracking-only shooter identifier, measured (`autonomous_detect.py`)

The review flagged that a fully-autonomous tracking-only pipeline (which would need its own shot detector
**and** shooter identifier) is unbuilt, so the deployed AUC was unquantified. This **quantifies the
dominant component — the shooter identifier**. Shot *timing* stays PBP-anchored (knowing *when* a shot
happened is reliable); the **shooter is inferred from tracking alone** (the player who comes nearest the
ball in the ~2 s pre-arrival window — the last sustained ball-handler), the release is re-localized for
that inferred shooter exactly as training does, and the 14 features are recomputed and scored.

| scenario | shooter-id acc | deployed AUC | log-loss | ECE |
|---|---|---|---|---|
| PBP-attributed shooter (reference) | 100% | **0.647** | 0.6432 | 0.009 |
| **tracking-inferred shooter — ALL** | 60.3% | **0.590** | 0.6798 | 0.048 |
| └ shooter-id correct | — | **0.630** | 0.6536 | 0.014 |
| └ shooter-id wrong | — | 0.538 | 0.7195 | 0.109 |

(Held-out test games, 12,560 shots; window swept — shooter-id plateaus at ~61% for the nearest-ball
heuristic.) Reading: on correctly-identified shots the model holds at **0.630**, near the 0.647 reference,
so the **0.056 AUC deployment cost is almost entirely shooter-id error** — wrong-id shots drop to ~chance
(0.538) because the features are computed for the wrong player. Even fully tracking-only, **0.590 still
decisively beats the broken RL pipeline (0.502) and the base rate (0.500)** — the model degrades
gracefully. Closing the gap needs ball-possession tracking (not a single-frame nearest-player rule);
fully-**unsupervised** shot DETECTION (timing, without PBP) is a separate, harder CV problem left as
documented future work. Reproduce: `venv/bin/python autonomous_detect.py run && … eval`.

### 4. "Pass to the open guy?" — the model finds the better look (`passing_check.py`)

The shot-quality model scores a *shot*, but applied counterfactually it answers a decision question. At each
real release frame we score the shooter's shot **and each offensive teammate's hypothetical shot from where
they stand** (same 14 features). Over **979 real shots, the model agrees with the shooter's choice ~70% of
the time**; in ~30% a teammate had a nominally better look (Δ ≥ 0.08). The clear-cut cases are exactly what
a coach yells about — e.g. the shooter took a contested **0.28** jumper and **missed** while a teammate had
an open **0.84** look at the rim (rendered in `verdict_scripts/figures/shot_quality_passing.png`: red ★
shooter, green ★ open teammate, arrow = the pass the model prefers).

**Honest caveat (this is descriptive, not a passing policy):** 30% is an **upper bound**, not a
"wrong-decision rate." The "open" teammate is frequently a big standing under the rim who is open *because*
the defense collapsed on the ball; a real pass takes ~0.5 s during which the defense rotates, and some
"open" teammates aren't viable targets (the pass would be a turnover). A real shoot-vs-pass policy must
model pass risk and defensive reaction. What this *does* show: the verified shot-quality model carries a
sensible decision signal — it overwhelmingly endorses the shots players take and flags the egregious passed-
up looks — which is exactly what the retired RL agent claimed to do but couldn't (it tied a coin flip).
Reproduce: `venv/bin/python passing_check.py`.

---

## Deep visual & contextual sense-checks — "does it actually make sense?"

Good metrics can hide nonsense. So I went under the hood: frame-by-frame traces, feature overlays, subgroup
calibration, known-fact coherence, and a 5-skeptic nonsense-hunting workflow. **Verdict: contextually
sound.** The dive caught + fixed one real data-hygiene bug and surfaced two minor, honestly-documented soft
spots; nothing pathological.

### V1. The segmentation is right — frame-by-frame (`shot_trace.py`) + at scale
Everything rests on localizing the right shooter / release frame / trajectory. Gather→release→arrival strips
of three real shots confirm it (`verdict_scripts/figures/trace_{contested,catchandshoot,layup}.png`):
- **Contested 20-footer:** shooter 20.7 ft from the *correct* hoop (track_dist 20.7 vs PBP 21), a defender
  2.3 ft away, the ball rises from his hands (z 3→11) and arcs to the rim (z 13 apex). ✓
- **Corner-3:** shooter parked in the corner (~22 ft, the corner-3 distance), ball arcs to a 15 ft apex. ✓
- **Layup:** shooter at the rim, ball up and through. ✓

At scale, the skeptic's independent re-parse of all 74,288 shots is a **strong confirmation**: shooter ==
PBP `PLAYER1_ID` on **100%** of rows (made/is3 also 100%), `track_dist` == distance(release, nearer basket)
on **every** row (max diff 0.000), **0** releases on the far side of midcourt, and a raw 6-game trace
reproduces the release coords from the `.7z` 100% and finds a real ball-at-rim frame for 92% of shots — so
the errors are release-frame *offsets*, not fabricated shots. **Honest caveat:** the track-distance tail is
concentrated in **blocked shots** (0.45% get physically off-court release coords — a batted ball corrupts
localization) and **layups/drives** (mis-localized >8 ft ~14.5% of the time — the drive grabs a non-release
frame, giving a true rim attempt a too-large `track_dist`). Both are TRACK-only weaknesses the BEST model
(true PBP distance) corrects, and the restricted-area zone stays well-calibrated (60.8% vs 59.8% actual)
because mis-localized layups simply fall into the mid bins rather than biasing the rim bin.

### V2. Features mean what they claim (`feature_overlay.py`)
On real release frames the **contest-line length equals `contest`**, the ✕-marked defenders sit exactly in
the lane (matching `lane_dist`), the velocity arrow points the right way, and the shooter→basket line equals
`track_dist`. The geometry matches the numbers (`shot_quality_features.png`).

### V3. Calibrated WITHIN subgroups, not just on average (`deep_sense.py`)
Every subgroup hugs the calibration diagonal (layups, mid, long-2, threes; contested vs open). Predicted vs
**actual** FG% by zone:

| zone | n | actual | pred TRACK | pred BEST |
|---|---|---|---|---|
| restricted (<4 ft) | 2798 | 59.8% | 60.8% | 61.8% |
| paint (4–8 ft) | 1334 | **36.7%** | **43.8%** | 39.2% |
| mid (8–16) | 1673 | 41.0% | 40.8% | 39.8% |
| long-2 (16–22) | 2009 | 39.9% | 40.3% | 39.8% |
| corner 3 | 799 | 37.7% | 37.9% | 38.5% |
| above-break 3 | 2783 | 34.7% | 36.8% | 34.3% |

### V4. It knows basketball
Reproduces the shot-landscape ordering (rim > mid > three) **and the subtle fact that corner-3 (37.9% pred)
beats above-break-3 (36.8% pred)** — and reality agrees (37.7% vs 34.7%). Per-shooter predicted quality
correlates **r = 0.49** with actual FG% across 203 high-volume shooters (the model has no player identity, so
this is pure shot-context discrimination).

### V5. Nonsense hunt (5-skeptic workflow) — findings
- **FIXED — velocity/sentinel/coord hygiene.** Raw tracking emitted impossible velocities (`shooter_speed`
  up to **751 ft/s**, `speed_to_basket` to −682) from glitch frames, a 99 ft "no lane defender" sentinel fed
  as a magnitude, and **0.45% off-court release coords** from blocked shots. Now **clamped to physical ranges
  in `featurize_row`** (speed ≤30, contest ≤40, lane ≤15, release on-court). Headline unchanged (TRACK 0.647
  / BEST 0.672; the coord clamp is exactly a no-op since `is3_geom` is inert); leakage control still genuine
  (shuffled 0.494 vs 0.647).
- **CAVEAT — floater over-prediction.** The TRACK model rates 4–8 ft paint runners/floaters **43.8% vs 36.7%
  actual** (the short-range "floater dip" below the layup→mid interpolation is smoothed). BEST (true distance)
  is fine (39.2%). A documented soft spot of the deployable model.
- **CAVEAT — early-shot-clock over-prediction.** Fresh-clock (≥18 s) shots predicted ~+0.03 over actual
  (rushed early/transition looks slightly over-valued); game-clustered CI excludes 0 but the magnitude is small.
- **NOTED — `is3_geom` ≈ inert** (toggling it moves P by ~0; `track_dist` already encodes the arc at matched
  distance). Harmless dead weight.
- **NOTED — `closing_speed` rises with make-probability.** Counterintuitive but **real, not a sign bug**: a
  defender *closing* means they were late, i.e. the shot was open at release — a genuine catch-and-shoot signal.
- **track_dist tail** (8.4% of shots > 10 ft off PBP) — the half-court/airball residual already documented
  above; the model's "confidently wrong" shots are **calibrated noise** (P>0.7 shots miss ~21% — a true ~79%
  group; P<0.2 shots make ~18%), not systematic failure.

**Net:** the model localizes shots correctly, computes legitimate features, is calibrated within subgroups,
reproduces known NBA facts, and its residual errors are defensible — with the **4–8 ft floater zone** and
**airball half-court heaves** (TRACK-only) the honest soft spots, both handled better by the BEST model.
Reproduce: `shot_trace.py`, `feature_overlay.py`, `deep_sense.py` (+ the `deep-sense-check` workflow).
