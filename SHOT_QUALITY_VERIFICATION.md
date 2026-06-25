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

2. **Distance-agreement stats tightened to reproduced values.** `track_dist` vs PBP distance:
   mean \|err\| **3.65 ft** (median 1.63, corr **0.77**, n=71,503) — not the optimistic ~3.4 ft / ~0.8
   carried over from a single-game probe. (Applied in `MODEL_CARD.md` §3, `RESULTS_NEXT_SESSION.md` Step E.)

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
| TRACK-ONLY | 0.646 | **0.641 ± 0.002** | 0.637–0.643 |
| BEST | 0.670 | **0.668 ± 0.003** | 0.663–0.672 |

The result is essentially split-invariant; the tail-split headline is representative, sitting a hair
above the random-split mean.

### 2. Deployability — cost of a tracking-only shooter identifier, measured (`autonomous_detect.py`)

The review flagged that a fully-autonomous tracking-only pipeline (which would need its own shot detector
**and** shooter identifier) is unbuilt, so the deployed AUC was unquantified. This **quantifies the
dominant component — the shooter identifier**. Shot *timing* stays PBP-anchored (knowing *when* a shot
happened is reliable); the **shooter is inferred from tracking alone** (the player who comes nearest the
ball in the ~2 s pre-arrival window — the last sustained ball-handler), the release is re-localized for
that inferred shooter exactly as training does, and the 14 features are recomputed and scored.

| scenario | shooter-id acc | deployed AUC | log-loss | ECE |
|---|---|---|---|---|
| PBP-attributed shooter (reference) | 100% | **0.646** | 0.6433 | 0.009 |
| **tracking-inferred shooter — ALL** | 60.3% | **0.582** | 0.6823 | 0.052 |
| └ shooter-id correct | — | **0.625** | 0.6554 | 0.015 |
| └ shooter-id wrong | — | 0.528 | 0.7230 | 0.115 |

(Held-out test games, 12,560 shots; window swept — shooter-id plateaus at ~61% for the nearest-ball
heuristic.) Reading: on correctly-identified shots the model holds at **0.625**, near the 0.646 reference,
so the **0.064 AUC deployment cost is almost entirely shooter-id error** — wrong-id shots drop to ~chance
(0.528) because the features are computed for the wrong player. Even fully tracking-only, **0.582 still
decisively beats the broken RL pipeline (0.502) and the base rate (0.500)** — the model degrades
gracefully. Closing the gap needs ball-possession tracking (not a single-frame nearest-player rule);
fully-**unsupervised** shot DETECTION (timing, without PBP) is a separate, harder CV problem left as
documented future work. Reproduce: `venv/bin/python autonomous_detect.py run && … eval`.
