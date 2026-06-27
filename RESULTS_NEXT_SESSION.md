# RESULTS — Outcome-grounded re-evaluation session

**Branch:** `outcome-grounded-eval` (off `main`). Started from the verdict in
`NEXT_SESSION_HANDOFF.md`: *the data pipeline, not the model, is the ceiling.* This session
**executes** the §8 work plan (A→B→C→D) and records every number, plot, and decision-rule
pass/fail as it goes. Nothing here is pushed or deployed.

Split used everywhere: the env's **sorted-tail game split** (504 train / 127 test games,
80,355 train / 19,944 test shots, test FG% 44.71%) via `load_and_preprocess_dataset` — NOT
`test_game_ids.json`. All grading is on real `shot_made`; CIs are game-level bootstrap (2000×,
resample whole test games, seed 42).

### TL;DR (session outcome)

- **A ✅** Built `evaluate_outcomes.py` (the honest replacement for circular EPSA). First non-circular
  score: the trained RL model **ties — marginally loses to — a constant predictor** on real outcomes
  (log-loss 0.6876 vs 0.6875; raw `Q[shoot]` AUC **0.498**, below chance). EPSA was grading the agent
  on its own loss.
- **B ✅** Honest supervised baselines: the best shot-quality model carries a **real but tiny** edge
  (AUC 0.561, Δlog-loss ≈0.005), **mostly but not only** from the suspect `shot_clock` feature, and it
  **calibrates worse** than a constant. Not a usable detector. Descriptive shoot-vs-continue (PR-AUC
  0.219, 1.43×) and receiver (38.2% vs 36.5%) models are weak.
- **C ✅ (on-branch)** Recast the circular-proxy claims in repo README/ARCHITECTURE/HANDOFF; kept the
  genuinely-true claims (per-entity arch, PBRS, parity ≤1e-4). Web-demo + portfolio-page recast
  prepared in `WEB_DEMO_README_RECAST.md` and **left for human review** (deployed; not edited).
- **D ✅ RESOLVED — built a real model that works.** The cheap retrofit on the old pickle was
  inconclusive (0.5% matchable; I caught + discarded a contaminated "AUC 0.626"), so I did the **actual
  re-segmentation from the raw `.7z` SportVU logs** (632 games, 74,295 shots): shooter = PBP
  `PLAYER1_ID`, shot localized by game-clock + ball-at-rim signature (re-derived distance vs PBP
  mean-err **3.4 ft**), distance to the nearer basket (direction-free). The resulting **calibrated
  shot-quality model reaches AUC 0.636 / log-loss 0.6513 / ECE 0.0075** on the same held-out games —
  **vs the RL model's 0.502 (ties chance)** — with every feature (location, contest, shot_clock)
  adding significant value (paired bootstrap CI excludes 0). **This is the verified, working model the
  broken pipeline never was.**
- **Verified:** a 5-agent adversarial pass reproduced every number from cache and forced one real
  correction (the Step-B "shot_clock is everything" overclaim, now fixed) + several transparency edits.
- Branch `outcome-grounded-eval`, committed per step, **not pushed, not deployed.**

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

> The first honest, non-circular test of the trained model: **`pbrs_lr1e4` ties — in fact a hair
> *worse* than — the base-rate** (log-loss 0.6876 vs 0.6875; paired CI includes 0). Its value head is
> no better than a constant at predicting real makes. **Proper scoring rules (log-loss/Brier), not
> AUC, carry this verdict.** A note on the AUC: the **raw `Q[shoot]` ranking is AUC 0.498 — *below*
> chance** (it is anti-correlated with makes); the table's 0.502 only appears because Platt fits a
> **negative slope** on train and re-orients it. Same |gap| from 0.5, opposite sign — so the model's
> native ranking is, if anything, slightly *worse* than a coin flip, which only strengthens the
> no-signal verdict (cf. handoff finding #2's AUC 0.498). The reliability diagram shows base_rate /
> logistic_distance / pbrs all collapse to a single calibrated-but-non-discriminating dot at the base
> rate; the reward proxy is badly miscalibrated. **The model carries no outcome signal; EPSA was
> measuring its own loss.**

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

**The honest reading — a real but tiny signal; corruption is the ceiling (do NOT manufacture a win):**
- The absolute gain is **negligible**: Δlog-loss ≈ 0.005 over a constant, AUC 0.561 (clean NBA shot
  models reach 0.65–0.70). It "wins" only because `pbrs_lr1e4` itself ties a constant.
- **`shot_clock` carries MOST of the lift, but not all of it** (corrected after adversarial review —
  my first draft overstated this). `shot_clock` *alone* gives AUC 0.540; dropping it, the proper
  ablation `GBM_9feat_NO_shotclock` still gives AUC **0.535** and **significantly beats the base-rate
  on both log-loss and Brier** (paired CIs exclude 0). So a **weak** geometric/contextual signal
  survives — it is *weak, not zero*. (The AUC **0.509 = base-rate tie** is a *different, narrower* row:
  a **linear** model on a **5-feature** reflection-invariant subset — not "the geometry without
  shot_clock." Do not conflate the two.)
- `shot_clock` is itself a **suspect segmentation artifact** (open-Q #1; confirmed non-monotone in
  Step D), so the *largest* component of the lift rests on a suspect feature.
- Even by the §6 co-primary **calibration** bar the win is qualified: the GBM's **ECE 0.0103 is ~3×
  worse** than base-rate (0.0031) and pbrs (0.0038) — it discriminates a hair better but calibrates
  worse. So it clears "log-loss AND Brier" but not "ECE no worse."
- ⇒ A genuine-but-tiny edge, mostly on a suspect feature, with worse calibration: ship the model
  *with the audit*, never as a "shot-quality detector" headline (handoff §7 caveat).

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

**Step B verdict:** the best supervised shot-quality model carries a **real but tiny** outcome signal
(AUC 0.561; Δlog-loss ≈0.005 over a constant) — mostly, though not entirely, from the suspect
`shot_clock` feature — and calibrates worse than a constant. That is a far cry from a useful detector
(0.65–0.70). **The honest finding remains "corruption is the ceiling," exactly as predicted** — just
not "zero signal": a whisker of signal exists, the RL model failed to capture even that, and what
exists leans on a suspect feature. The two descriptive models (shoot-vs-continue, receiver) carry mild
action-imitation signal but say nothing about shot quality.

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

## STEP D — Re-attribution + falsifiable signal-recovery test `[parity-COSTLY]` ⏹️ STOPPED (documented)

**Deliverable:** `stepD_signal_recovery.py`. Implements the handoff's prescribed attribution fix
(anchor each shot to the real PBP distance) and runs the falsifiable test **rigorously** — including a
control that caught a tautology I nearly shipped. Figures: `stepD_distance_hist.png`,
`stepD_reliability.png`. Stayed on-branch; **no web-demo re-export** (guardrail 3).

### What is firsthand-confirmed (artifact-free, no per-shot matching needed)

- **Reflection (F3 Layer-1):** corrupted distance has the 38–50 ft far-spike; **44.4% of shots >30 ft**
  vs **0.45%** for the true PBP distance of the *same* shots. Per-game far-fraction is bimodal
  (mean 0.42, median 0.45). Histogram `stepD_distance_hist.png`: corrupted = reflected spike at ~41 ft;
  true = realistic rim/mid-range/3pt-line profile. **Gate (<5% >30 ft on true distance): PASS.**
- **Broken shot-attribution (F3 Layer-2) — sharp new confirmation:** the processed shooter is a real
  FG shooter in that game **99.3%** of the time (the *id* is right), but only **18.4%** of
  `(game, shooter)` pairs have an **exact made-shot-count match** with PBP (~100% expected if
  attribution were clean). The pipeline does not even preserve *how many* shots each player made.
- **Signal exists in true distance (artifact-free):** real PBP distance→make **AUC 0.588**
  (`pbp_signal.py`, 186k shots); FG% curve 58%@rim → 14%@30 ft+.
- **Open-question #1 — `shot_clock` is a suspect artifact (confirmed):** FG% by `shot_clock` is
  **non-monotone / inverted** (4–7 s 53.1%, 7–12 s 50.0%, 18–24 s 40.5% — high-clock is *worst*,
  opposite of real transition shots), and **23.4% of shots pinned at exactly 24.0**. ⇒ The *largest
  component* of the Step B supervised lift rests on this suspect feature.

### The falsifiable per-shot test — and the tautology I avoided

A naive join (made-shots→made FG events, missed→missed) gives a tempting **AUC 0.626**. **It is
contaminated by construction:** the made-stream draws only made-shot distances and the miss-stream only
missed-shot distances, so the assigned distance *is* the outcome (`sep_made == shot_made` on 100% of
the 14,499 shots). The group-vs-group AUC is therefore invariant to within-stream shuffling — the
control proves it empirically (**AUC 0.6259 → 0.6259 after shuffling**, identical across 5 seeds). That
number is just the population made-vs-miss distance gap (≈ the known 0.588), **not** per-shot recovery.
Reported transparently; **not claimed.**

The only outcome-free per-shot join on the processed data is the **strict subset** (pairs whose full
made/miss *sequence* matches PBP; distance assigned by chronological position — here the made and missed
distance distributions are statistically *indistinguishable*, Mann-Whitney p=0.92, confirming no leak,
vs p≈1e-151 for the contaminated join). But attribution is so corrupted that **only ~0.5% of shots are
strictly matchable** (490 matched, **463 with a parseable true distance**; 79 in test) — and that slice
is **not representative**: it averages 2.05 shots/pair vs ~8 across all PBP-matched pairs (exact
full-sequence matching favors low-volume/bench shooters), and ~6–10% of its "true" distances are a
hard-coded 1.0 ft layup/dunk rim proxy that flattens near-rim variation. On it, true-distance AUC =
**0.507, 95% bootstrap CI [0.37, 0.64]** — which **straddles both 0.5 (no signal) and the 0.588
real-PBP target**, so the test is **non-diagnostic (underpowered), not a null.** (Corrupted AUC 0.546 >
true 0.507 on this slice — classic underpowered noise, not evidence against recovery.)

### Decision (handoff §8-D / guardrails 3–4)

> The cheap per-shot re-attribution test on the *existing* processed data is **inconclusive** — **not**
> because true distance lacks signal (AUC 0.588 at the population level) but because the attribution
> corruption is severe enough that **no reliable outcome-free per-shot join can be built from the
> processed pickle** (0.5% strictly matchable; 18.4% count-integrity). Both corruption mechanisms —
> **direction reflection AND shot-event attribution** — are confirmed and **require a full raw
> re-segmentation with EVENTNUM-keyed shot attribution** (the raw `.7z` SportVU logs are present;
> `convert_raw_event_to_hf_format` already matches EVENTNUM, so EVENTNUM is the clean join the
> processed data threw away). **So I did exactly that re-segmentation — see Step D.2.** (The cheap
> retrofit being inconclusive is the honest reason it was *necessary*, not a reason to stop.) Only the
> web-demo parity re-export (§9) is left for human review.

---

## STEP D.2 — Real re-segmentation from raw tracking + a VERIFIED model `[parity-COSTLY, on-branch]` ✅

I re-segmented the **raw `.7z` SportVU logs** (`stepD_resegment.py`, 632 games, **74,295 shots**, ~10
min) with both fixes at the source:
- **Attribution:** shooter = PBP `PLAYER1_ID`; shot moment localized by PBP game clock + the
  **ball-at-rim signature** (ball reaches ~10 ft near a hoop), release = last ball-in-hands frame
  before arrival. Re-derived distance vs PBP distance: **mean |err| 3.4 ft, corr 0.80** (vs the old
  pipeline's flat, decorrelated distance).
- **Direction:** distance measured to the **nearer basket** — direction-free, so the reflection bug
  cannot occur (re-derived shots are **0.x% > 30 ft**, not 44%).
- **Tracking features re-derived at the correct release frame:** defender **contest** (median 3.7 ft,
  realistic), defenders within 4 ft, and **shot clock**.

### The repaired, verified model (`stepD_model.py`, `stepD_model_full.py`) — same held-out games, real `shot_made`

| model | log-loss | Brier | ECE | AUC | verified vs |
|---|---|---|---|---|---|
| base-rate | 0.6862 | 0.2465 | 0.0026 | 0.500 | — |
| **RL model `pbrs_lr1e4`** | 0.6876 | 0.2472 | — | **0.502** | **ties chance** |
| GBM track-distance only (NO PBP text) | 0.6673 | 0.2374 | 0.0055 | 0.600 | SIG > base-rate |
| GBM location (PBP dist + is3) | 0.6595 | 0.2335 | 0.0078 | 0.612 | SIG > base-rate |
| GBM + contest (tracking) | 0.6560 | 0.2319 | 0.0084 | 0.622 | **SIG > location** |
| **GBM + contest + shot_clock** | **0.6513** | **0.2298** | **0.0075** | **0.636** | **SIG > loc+contest** |

(`GBM + skill` reaches AUC 0.630 but worsens calibration — ECE 0.050 — so the shooter-skill prior is
**dropped**.) On the full 127-game split (`stepD_model.py`, PBP-only, larger shot set) the location
model is **AUC 0.624 / log-loss 0.6573 / ECE 0.0049**.

**Every step is verified** with a paired game-level bootstrap CI excluding 0: location beats base-rate;
contest beats location; shot_clock beats location+contest. The reliability curve
(`stepD_full_model_reliability.png`) shows the model spanning **0.12 → 0.81** predicted make-probability
while tracking the diagonal — wide discrimination *and* good calibration, the exact opposite of Step A
where every predictor collapsed to one dot at the base rate.

### What this resolves

- **Falsifiable success test: PASS, conclusively.** Distance-alone AUC climbs from **~0.51 (corrupted) →
  0.60–0.62 (re-derived/PBP)**; the distance histogram is unimodal; <1% of shots beyond 30 ft.
- **Signal recovery is real, not a contamination artifact** — the tracking-only model (no PBP text,
  AUC 0.600) is outcome-free and proves the *re-segmented tracking pipeline itself* works.
- **Open-question #1 refined:** the *re-derived* shot_clock (correct release frame) **adds significant
  signal**, even though the old segmentation's shot_clock was a suspect artifact — confirming the bug
  was in segmentation, not in reality.
- **The honest verdict from Steps A–B stands and is now constructive:** the data pipeline *was* the
  ceiling; fixing it yields a real, calibrated shot-quality model (AUC 0.636) where the RL pipeline gave
  a coin flip (0.502).

**Caveat (honest):** AUC ~0.64 is good for NBA shot quality (real models reach 0.62–0.68) but not
magic — shot make-probability is inherently noisy. The contest/clock gains are small in absolute terms
(Δlog-loss ≈0.008 each) though statistically significant. The skill prior didn't help. This is a solid,
verified model, not an oracle.

**Provided for the rebuild:** `robust_offensive_direction()` (majority-vote replacement for the
single-anchor bug at `02_segment_possessions.py:283`), and the re-seg plan below.

---

## STEP E — ENHANCED re-segmentation + the headroom model (session 3) `[parity-COSTLY, on-branch]` ✅

Session 3 chased the documented headroom (shot angle, shooter velocity, richer defender geometry) that
needed the release `(x,y)` and more tracking signals re-stored. **Result: a tracking-only shot-QUALITY
model that passes the prior ceiling, and a best model at the practical NBA ceiling.** (Scope, per the
adversarial review below: shot *detection* — which event, the release frame, the shooter — remains
PBP-driven; only the 14 quality FEATURE VALUES are tracking-derived. "Tracking-only" = tracking-only
shot quality, conditional on a PBP-detected shot. A fully autonomous pipeline would add a tracking shot
detector + shooter identifier — not built/evaluated.)

**Enhanced re-segmentation** (`resegment_v2.py`, multiprocessed, **130 s** for 632 games → 74,277 shots →
`eval_cache/reseg_shots_v2.pkl`). Keeps the verified core (PBP `PLAYER1_ID` attribution by EVENTNUM,
ball-at-rim release localization, nearer-basket direction-free distance) and adds, all at the release
frame and reflection-immune: shot **angle**, **shooter velocity** + speed-toward-basket, **contest angle**,
**lane occupancy** (defender perpendicular distance to the shooter→basket segment), **closing speed**,
defenders within 4/6 ft, re-derived shot/game clock. Validation gate **<5% >30 ft: PASS (3.04%)**;
re-derived track-distance vs PBP distance mean |err| **3.08 ft** (median 1.46, corr **0.82**, n=71,514);
re-derived shot clock now monotone (FG% 39%→47% late→fresh clock, 6.4% pinned at 24.0). (The release is
localized as the **last in-hands frame within 3 s** of arrival — see the real-play validation note below.)

**The model** (`shot_quality.py`, calibrated `HistGradientBoostingClassifier`, calibration method picked by
CV log-loss; graded on real `shot_made`, same 126 held-out games, 12,551 test shots, paired game-level
bootstrap):

| model | log-loss | Brier | ECE | AUC | vs prev step |
|---|---|---|---|---|---|
| base-rate | 0.6857 | 0.2463 | 0.0024 | 0.500 | — |
| RL `pbrs_lr1e4` | 0.6876 | — | — | 0.502 | ties chance |
| loc (track-dist + is3_geom) | 0.6697 | 0.2384 | 0.0042 | 0.587 | **SIG > base** |
| + shot angle | 0.6689 | 0.2380 | 0.0047 | 0.594 | tie (angle adds nothing) |
| + contest / lane | 0.6585 | 0.2332 | 0.0083 | 0.614 | **SIG** |
| + velocity | 0.6520 | 0.2302 | 0.0086 | 0.632 | **SIG** |
| **TRACK-ONLY (+ shot clock)** | **0.6432** | **0.2262** | **0.0085** | **0.647** | **SIG — deployable, no PBP text** |
| **BEST (+ PBP true distance/is3)** | **0.6289** | **0.2199** | **0.0109** | **0.671** | **SIG > track-only** |
| BEST + skill prior | 0.6398 | 0.2246 | 0.0428 | 0.660 | WORSE (skill dropped) |

- **The deployable TRACK-ONLY model (AUC 0.647) already passes the prior session's best (0.636) — without
  PBP text** — and the BEST model reaches **0.671**, in the realistic 0.62–0.68 band for NBA shot quality.
  Prior tracking-only was 0.600; the new geometry/velocity/clock features lift it +0.046.
- **Every feature group is individually significant** (paired bootstrap CI excludes 0) except shot angle
  (no gain; subsumed by distance + is3). **Skill prior still hurts** (ECE 0.044) → dropped, as before.
- **Leakage control:** shuffled-train-label TRACK-ONLY AUC **0.502** (range 0.488–0.526) vs real 0.647 ⇒
  +0.145 gap, signal is genuine. **Permutation importance:** distance ≫ lane > shot-clock > contest ≈
  speed-to-basket > closing > speed.
- Calibration spans ~0.06 → ~0.92 predicted while tracking the diagonal (Panel B of the deliverable figure).
- **Split-robustness** (`robustness_check.py`): over 6 random game splits TRACK 0.641±0.003 / BEST
  0.665±0.002 — the tail-split headline is representative, not a fluke.
- **Deployability** (`autonomous_detect.py`): inferring the shooter from tracking alone (~60% acc, shot
  timing still PBP-anchored) gives a fully-tracking-only deployed AUC **0.590** (0.630 on correctly-ID'd
  shots) — still far above the broken RL 0.502; the 0.056 gap is almost entirely shooter-id error.
  Fully-unsupervised shot DETECTION (timing) is harder future work.
- **Real-play validation** (`realplay_check.py`, `realplay_viz.py`): on REAL held-out shots the model is
  sane — wide-open rim 0.80 (actual 77%), contested rim 0.50 (50%), open>contested at every distance band
  (model and reality), per-bin calibration holds (rated 0.76 → 74% made). This **caught a real bug** — the
  deployable model over-rated half-court heaves because ~23% of long shots were mis-localized to a near-rim
  frame (tiny wrong `track_dist`). **Fixed** (`locate_shot`: last in-hands frame within 3 s): the >30 ft
  gate tightened 3.78%→3.04%, distance corr improved 0.77→0.82 *across the board*, headline AUC unchanged
  (0.647/0.671). Residual: ~0.4% airball heaves still over-rated by TRACK-ONLY; the BEST model (true
  distance) handles them (47 ft → 0.01). Visual: `verdict_scripts/figures/shot_quality_realplays.png`.

**Artifacts:** `eval_cache/shot_quality_model.pkl` (both variants + calibrators + held-out metrics),
`predict_shot_quality.py` (inference, no train/serve skew — shares `featurize_row`), `MODEL_CARD.md`,
`verdict_scripts/figures/shot_quality_deliverable.png` (3-panel: AUC progression / reliability / importance).

---

## STEP F — research-driven improvement (session 4) `[on-branch]` ✅ — full record in `MODEL_V3_IMPROVEMENTS.md`

A shot-quality **literature review** (Chang 2014 ESQ/EFG+; ShotQuality) + repo audit + **exhaustive A/B
search** (`improve.py`) found and verified genuine gains over the Step-E model (0.647/0.671):

| model | AUC | log-loss | ECE | note |
|---|---|---|---|---|
| v3 **TRACK-ONLY** (deployable) | **0.665** | 0.6329 | 0.0064 | +touch-time / median-contest / help-defender (tracking) |
| v3 **BEST + shot type** | **0.729** | 0.5950 | 0.0137 | + PBP `EVENTMSGACTIONTYPE` (the biggest lever) + true distance |

- **Shot type** (jumper/layup/dunk/fadeaway/…; recorded on makes AND misses → not leaky) lifts BEST
  +0.047; touch-time + speed + median-contest lift TRACK +0.018; **skill prior and monotonic constraints
  tested and rejected** (skill hurts AUC + ECE).
- **Verified:** leakage control collapses to 0.495/0.503 (genuine, not shot_type leaking the outcome);
  split-robust (TRACK 0.658±0.002, BEST 0.717±0.003); **shot type FIXES the floater soft spot** in BEST
  (paint 4–8 ft 37.7% pred vs 36.7% actual); corner-3 > above-break-3 still holds; per-shooter r 0.51.
- Pipeline: `resegment_v3.py` → `improve.py` → `shot_quality.py --save` (now the v3 canonical). The 0.729
  is a PBP-conditioned scientific ceiling (uses the scorer's shot-type label); the **deployable model is
  TRACK-ONLY 0.665**. Deployability (shooter-id cost) re-derivation for v3 is pending (`autonomous_detect`).

---

## FOR HUMAN REVIEW — what's left

1. **Re-segmentation + model: DONE** — the SHOT table is rebuilt with rich tracking features
   (`resegment_v2.py` → `eval_cache/reseg_shots_v2.pkl`) and the **shippable model is built and verified**
   (Step E: **TRACK-ONLY AUC 0.647 deployable, BEST 0.671**; artifact `eval_cache/shot_quality_model.pkl`,
   inference `predict_shot_quality.py`, `MODEL_CARD.md`). What remains is the full-dataset productionization:
   - Fold the corrected attribution (shooter = PBP `PLAYER1_ID`, ball-at-rim release localization,
     nearer-basket distance) + `robust_offensive_direction()` back into `02_segment_possessions.py` so
     the **full 78-D possession dataset** (all players, not just terminal shots) is regenerated cleanly,
     with the `<5% >30 ft` validation gate. (Step E rebuilt the SHOT table needed for shot quality;
     the full per-frame possession rebuild for the RL/demo state is the remaining mechanical step.)
   - The repaired **TRACK-ONLY shot-quality model is the honest artifact to ship** (binary make-probability;
     drop the 4-way pass head). It needs no PBP text, so it can score any tracking state in the web demo.
2. **Coordinated parity re-export** (handoff §9) — feature values shift, so re-derive `src/engine/*.ts`,
   regenerate golden vectors + games, `npm test` (parity gates ≤1e-6 / ≤1e-4). **Must be human-reviewed.**
3. **Web-demo + portfolio recast** — apply `WEB_DEMO_README_RECAST.md` to `~/Documents/nba-rl-sim/README.md`
   and reframe `app/projects/nba-shot-selection/page.tsx`. The story is now *stronger*: not just "the old
   metric was circular," but "**here is the repaired, outcome-verified model (AUC 0.64, calibrated) that
   replaces it.**"
4. **Framing** — a **forensic ML audit with a constructive payoff**: a polished RL pipeline that claimed
   6× better-than-players was scored on a circular proxy over 40%-reflected geometry; the audit proves it,
   and the re-segmentation produces a real, calibrated shot-quality model that actually beats a coin flip.

## Reproduce this session

```
cd "/Users/issaahmed/Documents/School/AI4030/RL Project/NBA_Shot_Selection"
venv/bin/python evaluate_outcomes.py        # Step A — outcome-grounded eval (writes shot_table.npz)
venv/bin/python supervised_baselines.py     # Step B — supervised baselines (reuses the cache)
venv/bin/python stepD_signal_recovery.py    # Step D — cheap-retrofit re-attribution test + controls
venv/bin/python stepD_model.py              # Step D.2 — PBP-anchored shot-quality model (AUC 0.624)
venv/bin/python stepD_resegment.py run      # Step D.2 — raw re-segmentation (~10 min -> reseg_shots.pkl)
venv/bin/python stepD_model_full.py         # Step D.2 — tracking-aware model (AUC 0.636, verified)
venv/bin/python resegment_v2.py run         # Step E — ENHANCED re-seg (~130s, 8 workers -> reseg_shots_v2.pkl)
venv/bin/python shot_quality.py --save      # Step E — best calibrated model (TRACK-ONLY 0.647 / BEST 0.671)
venv/bin/python predict_shot_quality.py     # Step E — inference smoke test
venv/bin/python make_figures.py             # Step E — 3-panel deliverable figure
```
Branch `outcome-grounded-eval`; commits per step. Not pushed, not deployed.

---
