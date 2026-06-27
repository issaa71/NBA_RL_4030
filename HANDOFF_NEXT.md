# HANDOFF — next session (start here)

> **STATUS (2026-06-27): ALL SIX TRACKS COMPLETE. The audit→repair→verified→HARDENED arc is on
> `main`; the web demo now ships the VERIFIED agents and is green. Only two OUTWARD-FACING ship
> steps remain (both your call).**
>
> - **`main` = `5c6fff8`** (PR #1 merged): audit + repaired RL + 5-fold-CV hardening + supervised model.
> - **Branch `outcome-grounded-eval` is 4 commits ahead of `main`** (post-merge): the Phase D docs
>   (`PHASE_D_PLAN.md`), `scripts/rebake_parity.py`, and the handoff/status updates. Docs+script only —
>   `main` already has all the research.
> - **Demo repo `~/Documents/nba-rl-sim`** (branch `rebuild/game-viewer`, commit **`49bd235`**): ships
>   the verified `results_beat2c` agents, **11/11 parity tests green**, `tsc` clean. **LOCAL — not
>   pushed, not deployed.**
>
> **THE ONLY THINGS LEFT (§3):** (1) merge the 4 branch commits → `main`; (2) push `nba-rl-sim` +
> `vercel` deploy. Whole story: **`PROJECT_REPORT.md`** + **`HARDENING_FINDINGS.md`**.

---

## 0. TL;DR — what is true now

The original RL agent's "EPSA +0.246" was a **circular** metric over **corrupt** data. This work
audited it, repaired the data substrate, retrained on a real-outcome reward, then **hardened** the
result and shipped it:

> **The regrounded RL out-selects NBA shot decisions by +0.19 to +0.32 PPP** on held-out games — a
> clean flip from the old agents' **anti-selection (−0.09)**. The learned edge *beyond* a "shoot the
> best threes" heuristic is modest but, under a **full 5-fold cross-validated retrain (25 agents)**,
> **out-selects NBA in 25/25 folds and beats the trivial rule in 20/25** (significant in 4–5/5 folds
> for each of the 4 strong configs; positive in all 25) — *not split-lucky*. Honest scope: one-sided
> (shot selection only), 2015-16 season.

Plus the standalone **supervised shot-quality model** (AUC **0.672** tracking-only / **0.733** with
PBP, calibrated, leakage-controlled).

---

## 1. The full arc (✅ = done & on `main` unless noted)

| Track | Result | Where |
|---|---|---|
| **Beat 1 — audit** | 37 configs re-scored on real outcomes: EPSA "winners" anti-select; substrate corrupt. | `BEAT1_FINDINGS.md` |
| **Beat 2A/B — repair** | `02_segment_locate.py` re-derives the true release frame; 636-game regen passes the basketball gate. | `BEAT2_FINDINGS.md` |
| **Beat 2C/D/E — retrain** | Real-outcome reward; all 5 configs out-select NBA (+0.19..+0.32); skill significant 4/5 (single split). | `BEAT2_FINDINGS.md` |
| **Track 3 — decision layer** | EV-greedy + OPE (FQE/WIS/DR + Manski); shoot-selection beats NBA+trivial; pass branch partially identified. | `DECISION_LAYER_FINDINGS.md` |
| **THIS SESSION ↓** | | |
| **A — hygiene** | Fixed clone-break (`bcq_agent.py` was imported by tracked code but uncommitted); deleted 7 dead scripts; gitignored ~1.2GB regenerables. | `25bca10` ✅ |
| **B2 — leak fix** | Refit `shot_probability_model_v2` on the **sorted-tail game split** (was random → saw ~80% of decision-layer test). Headline survives (AUC 0.580→0.570; skill +0.061→+0.054, still REAL). | `88cb8c7`/`00ca41d` ✅ |
| **B1 — CV hardening** | Within-test stability (13–15/15 folds positive) + **5-fold CV retrain (25 agents)**: 25/25 beat NBA, 20/25 beat trivial. Not split-lucky. | `HARDENING_FINDINGS.md` ✅ |
| **C — merge** | PR #1 → `main`. | `5c6fff8` ✅ |
| **D — demo** | nba-rl-sim now ships the verified agents; **11/11 parity green**; dead explorer removed. Re-baked the live fixtures WITHOUT the (gone) raw `.7z` via `scripts/rebake_parity.py`. | `nba-rl-sim 49bd235` (local) |

---

## 2. Document read-order

| Doc | Use |
|---|---|
| **`PROJECT_REPORT.md`** | **START HERE** — the whole arc in one page (now CV-validated) |
| **`HARDENING_FINDINGS.md`** | the B2 leak fix + B1 CV — every number JSON-verified |
| `BEAT1_FINDINGS.md` / `BEAT2_FINDINGS.md` | audit / repair+retrain verdict |
| `DECISION_LAYER_FINDINGS.md` | EV-greedy decision layer + OPE (leak now resolved) |
| `PHASE_D_PLAN.md` | the TS-sim re-export — DONE; has the deploy step + the re-bake design |
| `MODEL_CARD.md` | the supervised shot-quality model |
| README / ARCHITECTURE / older `*_HANDOFF.md` | history (some pre-audit; trust the docs above) |

---

## 3. THE PLAN FOR NEXT SESSION — only 2 items, both OUTWARD-FACING

**Everything technical is done and validated. Both remaining steps publish/promote work and should
not be done without an explicit go-ahead.**

1. **Merge `outcome-grounded-eval` (4 commits) → `main`.** Brings the Phase D docs + `rebake_parity.py`
   onto `main`. Pure docs/script catch-up — `main` already has all the research. `gh pr create`/merge or
   fast-forward. *(Low stakes; optional.)*
2. **Deploy the demo.** `cd ~/Documents/nba-rl-sim && git push origin rebuild/game-viewer`, then promote
   the Vercel deploy (or `vercel --prod`). This makes the **live site serve the verified agents**.
   - The tracked `model_weights.{dueling,dqn}.json` + `golden_vectors.json` carry the new agents.
   - **No Blob re-upload needed** — the game frames are agent-independent; only the gitignored test
     `*.parity.json` changed (and those were re-baked locally, validated by `npm test`).
   - Smoke first: `npm run dev` and click through a game; confirm the recommendations look sane.

*(Optional, low-ROI research extensions, documented in `HARDENING_FINDINGS.md`/`HANDOFF`: multi-season
validation; better tracking-based shooter-id. The model is at the real-world ceiling and the RL edge
is capped by the near-degenerate behavior policy — don't expect large gains.)*

---

## 4. Environment & gotchas (lessons — read before long jobs)

- **Repo:** `~/Documents/School/AI4030/RL Project/NBA_Shot_Selection`. **venv:** `./venv`
  (`venv/bin/python`; Python 3.14, torch 2.10 MPS, sklearn 1.8). **Branch:** `outcome-grounded-eval`.
- **Long training survives ONLY if detached:** `subprocess.Popen([...], start_new_session=True)`. Plain
  background bash (and harness `run_in_background` waiters) get **killed when the agent goes idle for the
  user** — so a completion-waiter can't survive a multi-hour wait; poll on re-entry instead.
- **The Mac sleeps on battery** (hit "Low Power Sleep" at 1% during the CV; training pauses ~2h until AC).
  For long unattended jobs: keep on **AC**, and `caffeinate -i -w <pid>` (detached) prevents idle sleep
  until the job's PID exits, then auto-releases.
- **Training progress: use `tail stdout.log` + the weight-file mtime, NOT `grep "Episode" | tail`** — the
  log is block-buffered and lags badly. `training_history.json` is written only at job END.
- **5-fold CV (`run_cv.py`):** ~68 min/config to 100K, `batch_size=3`, ~12h for 25 agents (longer if it
  sleeps). **Resumable** (skips folds already at 100K). Outputs under `results_cv/` (gitignored).
  `eval_cv.py` → the N/5-folds verdict. `beat2d_skill_folds.py` → within-test stability.
- **Data (gitignored, regenerable):** `processed_possessions_v2.pkl` (corrected substrate, 116,928 poss /
  100,299 shots), `shot_probability_model_v2.pkl` (now sorted-tail, leak-free), `pbp_2015_16.csv`.
- **⚠ Raw SportVU `.7z` are GONE** from `~/Downloads/NBA-Player-Movements/data/2016.NBA.Raw.SportVU.Game.Logs/`
  (only viz scripts remain). So `export_full_games.py` can't run. To re-bake demo parity, use
  **`scripts/rebake_parity.py`** — it re-scores the agent at the existing sample indices from the
  full-precision `{gid}.json` frames (team ids recovered from the `players` map). If you ever restore the
  `.7z`, the original export pipeline works again.
- **Logged behavior policy is degenerate** (non-terminal action = 100% pass-to-teammate-1) → offline RL
  learns shoot-vs-pass only; caps everything.
- **`nba-rl-sim` layout:** `public/data/games/00*.json` + `*.parity.json` are **gitignored (Vercel Blob)**;
  `model_weights.*.json` (public/data) + `golden_vectors.json` (src/test/fixtures) are **tracked**. The
  `live.ts`/`app.py` nearer-basket distance fix is **NOT needed** (parity contracts are closed,
  self-consistent TS↔Python systems). The **explorer** UI/engine is dead (removed).

## 5. Reproduce

```
# --- the verified result (on main) ---
venv/bin/python beat1_rescore.py                                   # audit: 37 configs anti-select
venv/bin/python 02_segment_locate.py --out processed_possessions_v2.pkl   # repair (shard for speed)
venv/bin/python run_beat2c.py ; venv/bin/python beat2d_rescore.py # retrain + policy eval (out-selects NBA)

# --- this session's hardening ---
venv/bin/python build_shot_model_v2.py                            # B2: sorted-tail (leak-free) refit
venv/bin/python decision_layer.py ; venv/bin/python decision_ope.py        # B2 downstream re-run
venv/bin/python beat2d_skill_folds.py                             # B1a: within-test fold stability
# B1b: 5-fold CV retrain (~12h; launch DETACHED) then evaluate
venv/bin/python -c "import subprocess;subprocess.Popen(['venv/bin/python','run_cv.py'],start_new_session=True)"
venv/bin/python eval_cv.py                                        # -> significant-in-N/5-folds verdict

# --- Phase D demo (re-export to nba-rl-sim) ---
venv/bin/python scripts/export_demo_data.py                       # weights + golden vectors (verified agents)
venv/bin/python scripts/rebake_parity.py                          # re-bake 6 game parity fixtures (no .7z)
# copy export_demo/model_weights.*.json -> nba-rl-sim/public/data/ ; golden_vectors.json -> src/test/fixtures/
cd ~/Documents/nba-rl-sim && npm test                             # 11/11 green
```

git: core arc on `main` (`5c6fff8`); branch 4 commits ahead (Phase D docs/script). Demo `49bd235`
local. **Merged; demo built + validated; NOT pushed/deployed.**
