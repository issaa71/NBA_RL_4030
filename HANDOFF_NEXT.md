# HANDOFF — next session (start here)

**Written 2026-06-24 (session 2). This supersedes `NEXT_SESSION_HANDOFF.md` as the entry point.**
Everything below was produced firsthand this session and committed to branch `outcome-grounded-eval`
(7 commits, **not pushed, not deployed**). Numbers are reproducible from the scripts + caches noted.

---

## 0. TL;DR — the headline changed

Last session's verdict was *"the data pipeline, not the model, is the ceiling — corruption is the
ceiling."* This session **executed the fix and proved the constructive half:**

> The corruption **was** the ceiling. After re-segmenting the raw tracking with correct shot
> attribution, a simple **calibrated shot-quality model reaches AUC 0.636 (log-loss 0.6513, ECE
> 0.0075, well-calibrated)** on held-out games — where the trained RL model (`pbrs_lr1e4`) **ties a
> coin flip (AUC 0.502)**. A real, verified model now exists. The RL/EPSA pipeline is retired.

**State of the work plan** (`NEXT_SESSION_HANDOFF.md` §8): **A, B, C done; D done** (cheap retrofit
was inconclusive → did the real raw re-segmentation → verified model). What remains is *productionizing*
the repaired pipeline and the human-reviewed web-demo parity re-export.

---

## 1. Document read-order

| Doc | Status | Use |
|---|---|---|
| **`HANDOFF_NEXT.md`** (this) | **CURRENT — start here** | State, the verified model, what's left |
| `RESULTS_NEXT_SESSION.md` | CURRENT — full running record | Every number, plot, decision-rule pass/fail, Steps A→D.2 |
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

## 3. The verified model (the key result)

**Re-segmentation** (`stepD_resegment.py run` → `eval_cache/reseg_shots.pkl`, 632 games, **74,295
shots**, ~10 min):
- shooter = PBP `PLAYER1_ID` (joined by EVENTNUM — the clean key the old pickle threw away);
- shot moment localized by PBP game-clock (`PCTIMESTRING`) + the **ball-at-rim signature** (ball reaches
  ~10 ft near a hoop), release = last ball-in-hands frame before arrival. Re-derived distance vs PBP
  distance: **mean |err| 3.4 ft, corr 0.80**;
- distance to the **nearer basket** → direction-free (immune to the reflection bug; <1% of shots > 30 ft
  vs the old 44%);
- contest (nearest defender at release), defenders-within-4ft, and shot_clock re-derived at the release frame.

**Model + verification** (`stepD_model.py` PBP-only; `stepD_model_full.py` tracking-aware) — graded on
real `shot_made`, same held-out games as the RL model, paired game-level bootstrap (CI excludes 0):

| model | log-loss | ECE | AUC | gain |
|---|---|---|---|---|
| RL `pbrs_lr1e4` | 0.6876 | — | **0.502** | ties chance |
| GBM track-distance only (NO PBP text) | 0.6673 | 0.0055 | 0.600 | SIG > base-rate |
| GBM location (PBP dist + is3) | 0.6595 | 0.0078 | 0.612 | SIG > base-rate |
| GBM + contest | 0.6560 | 0.0084 | 0.622 | **SIG > location** |
| **GBM + contest + shot_clock** | **0.6513** | **0.0075** | **0.636** | **SIG > loc+contest** |

Every feature addition is individually significant. **Skill prior (per-shooter zone FG%) HURTS
calibration (ECE 0.05) — dropped.** Reliability curve `verdict_scripts/figures/stepD_full_model_reliability.png`
spans 0.12→0.81 predicted on the diagonal (wide + calibrated).

**Verification done this session (trust these):**
- **Leakage control:** shuffled-train-label models average AUC ~0.51 (6 seeds, range 0.48–0.54) vs the
  real model 0.636 (bootstrap CI [0.626, 0.645]). 0.12-AUC gap ⇒ signal is genuine, not leakage.
- **No-PBP control:** tracking-derived distance alone (no PBP text) still hits AUC 0.600.
- **shot_clock sanity:** re-derived clock is clean (7.5% pinned at 24.0 vs old 23.4%); FG% rises
  monotonically with clock (35%@late → 47%@early) — correct physics. The old "inverted shot_clock" was a
  segmentation artifact, not reality (resolves open-Q #1).

---

## 4. Honest caveats / open questions (do NOT over-claim)

- **AUC 0.636 is good, not magic.** Real NBA shot-quality models live in 0.62–0.68; make-probability is
  inherently noisy. Contest/clock gains are **statistically significant but small in absolute terms**
  (Δlog-loss ≈0.008 each).
- **The RL-vs-repaired comparison is across the same GAMES but slightly different shot SUBSETS**
  (tracking-matched subset ≈12k vs all-PBP ≈21k vs old-pkl terminal shots ≈20k). All held-out, all real
  outcomes; the high-level "0.502 → 0.636" is fair, but it's not the identical shot set.
- **Only the SHOT table was rebuilt, not the full 78-D possession dataset.** The repaired model is a
  shot-quality model; the per-frame possession state (all 10 players, velocities, pass lanes) used by the
  RL env / web demo is NOT yet regenerated. See §5.
- **Headroom not chased:** shot ANGLE (corner-3 vs top-of-key) was not added (would need the raw release
  (x,y) re-stored — `stepD_resegment.py` currently stores only `track_dist`/contest/clock). Likely +0.01–0.02 AUC.
- **Layup/dunk distance = a 1.0 ft proxy** (PBP text has no number for them); fine for makes but flattens
  near-rim variation.

---

## 5. What's left (prioritized for the next session)

1. **Productionize the re-segmentation** — fold the corrected attribution (shooter = PBP `PLAYER1_ID`,
   ball-at-rim release localization, nearer-basket distance) + `robust_offensive_direction()` (provided
   in `stepD_signal_recovery.py`) into `02_segment_possessions.py`, and **store EVENTNUM** on the
   terminal decision point. Regenerate the full 78-D `processed_possessions.pkl` with a **`<5% >30 ft`
   validation gate**. Re-run `evaluate_outcomes.py` to confirm the rebuilt features carry signal.
2. **Ship the repaired shot-quality model as the artifact** (drop the 4-way pass head; the real decision
   is binary shoot-vs-continue). The current best is `GBM(dist+is3+contest+shot_clock)`; consider adding
   shot angle (re-store release (x,y) in `stepD_resegment.py` first).
3. **Coordinated parity re-export** (`NEXT_SESSION_HANDOFF.md` §9) — feature values shift, so re-derive
   `src/engine/*.ts` in `~/Documents/nba-rl-sim` (branch `rebuild/game-viewer`), regenerate golden
   vectors + games, `npm test` (gates ≤1e-6 / ≤1e-4). **Must be human-reviewed; do not auto-deploy.**
4. **Recast the deployed portfolio** — apply `WEB_DEMO_README_RECAST.md` to `~/Documents/nba-rl-sim/README.md`
   and reframe `~/Documents/portfolio/app/projects/nba-shot-selection/page.tsx`. The story is now
   *stronger*: not "the metric was circular," but "**here is the repaired, outcome-verified model
   (AUC 0.64, calibrated) that replaces it.**" Lead with the forensic-audit-with-a-payoff narrative.

---

## 6. Environment & gotchas

- **Repo:** `~/Documents/School/AI4030/RL Project/NBA_Shot_Selection`. **venv:** `./venv` (use
  `venv/bin/python`; Python 3.14, torch 2.10, sklearn 1.8). **Branch:** `outcome-grounded-eval` (off main).
- **No `timeout` binary on macOS** — don't wrap commands in it.
- **Raw SportVU:** `~/Downloads/NBA-Player-Movements/data/2016.NBA.Raw.SportVU.Game.Logs/*.7z` (636 files,
  ~6 MB each). Needs `py7zr` (installed). Re-segmentation ≈0.9 s/game (~10 min for all).
- **The eval split** = env's sorted-tail last-20% of the 631 processed game_ids (504 train / 127 test),
  loaded from `eval_cache/shot_table.npz` (`gidtr`/`gidte`). Use it for any head-to-head. NOT
  `test_game_ids.json`.
- **Caches** (`eval_cache/`, gitignored, regenerable): `shot_table.npz` (Step A per-shot table + RL
  Q[shoot]), `reseg_shots.pkl` (74k re-segmented shots), `step*_results.json`. The 864 MB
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
venv/bin/python stepD_resegment.py probe    # quick 1-game attribution sanity check
```

## 8. Key files (this session, committed)

```
evaluate_outcomes.py        # A — reusable outcome-grounded eval library + driver
supervised_baselines.py     # B — supervised baselines (shot-quality, shoot-vs-continue, receiver)
stepD_signal_recovery.py    # D — cheap retrofit + contamination/permutation controls + robust_offensive_direction()
stepD_resegment.py          # D.2 — raw .7z re-segmentation (correct attribution) [probe|run]
stepD_model.py              # D.2 — PBP-anchored shot-quality model + verification
stepD_model_full.py         # D.2 — tracking-aware model (contest/clock) + per-feature verification
RESULTS_NEXT_SESSION.md     # full running record
WEB_DEMO_README_RECAST.md   # proposed deployed-repo recast (human review)
verdict_scripts/figures/    # stepA/B/D reliability + stepD distance histogram + full-model reliability
```

git: `git log --oneline main..HEAD` (7 commits). Nothing pushed; nothing deployed.
