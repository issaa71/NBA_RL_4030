# HANDOFF — next session (start here)

> **STATUS (2026-06-27): the audit→repair→verified→HARDENED arc is COMPLETE and MERGED to `main`.**
> PR #1 (https://github.com/issaa71/NBA_RL_4030/pull/1) is **MERGED** (merge commit `5c6fff8`).
> Hardening done: the decision-layer leak is fixed and a 5-fold CV retrain confirms the skill edge
> isn't split-lucky (out-selects NBA 25/25 folds, beats trivial 20/25) — see **`HARDENING_FINDINGS.md`**.
> Repo clone-break fixed; large data/weights gitignored (regenerable). Whole story: **`PROJECT_REPORT.md`**.
> **Only remaining track: Phase D — TS-sim parity re-export (`~/Documents/nba-rl-sim`, branch
> `rebuild/game-viewer`): fix `src/engine/live.ts` distance-to-nearer-basket, regenerate weights +
> golden vectors + parity fixtures from `results_beat2c/`, `npm test` against the ≤1e-6/≤1e-4 gates.**

---

## 0. TL;DR — what is true now

The original RL agent's "EPSA +0.246" was a **circular** metric over **corrupt** data. This work
audited it, repaired the data substrate, retrained on a real-outcome reward, and landed a **verified**
result:

> **The regrounded RL out-selects NBA shot decisions by +0.19 to +0.32 PPP** on held-out games
> (real outcomes, holdout-confirmed) — a clean flip from the old agents' **anti-selection (−0.09)**.
> The learned edge *beyond* a "shoot the best threes" heuristic is **modest but statistically
> significant in 4 of 5 configs** (+0.03 to +0.09). Honest scope: **one-sided** (shot selection only;
> the pass counterfactual is unobservable offline), 2015-16 season, single split.

Plus the standalone **supervised shot-quality model** (AUC **0.672** tracking-only / **0.733** with
PBP, calibrated, leakage-controlled) — the other deliverable.

---

## 1. What this session did (the arc)

| Beat / Track | Result | Commit |
|---|---|---|
| **Beat 1 — audit** | Re-scored all 37 RL configs on real outcomes: EPSA "winners" **anti-select**; apparent selectors were the 3-pt multiplier on corrupt features. No genuine skill; substrate corrupt. (`BEAT1_FINDINGS.md`) | `f7f7799` |
| **Beat 2A/B — repair** | `02_segment_locate.py` re-derives the true shot **release frame** (only leak-free fix of 3 tried); full 636-game regen passes a **basketball-sanity gate** (`validate_resegment.py`: <5% >30ft, 3PA 30%, FG% monotone, 100% PBP agreement). | `a76e801` |
| **Beat 2C/D/E — retrain** | Reward = **real shot points** (no circular EPV). All 5 non-degenerate configs **out-select NBA (+0.19..+0.32)**; skill significant in **4/5**. `bcq` collapsed (BC head mis-learned shoot). (`BEAT2_FINDINGS.md`) | `bc157ee`,`789d641`,`7c30282` |
| **Track 2 — strengthen RL** | Backward-compatible 83-D state enrichment + retrain. **Honest negative — doesn't reliably help.** (`BEAT2_ENRICH_RESULT.md`) | `d61f9e6`,`c539dcc` |
| **Track 3 — decision layer** | EV-greedy policy on the shot-quality model + honest OPE (FQE/WIS/DR + Manski bounds). Verifiable shoot-selection beats NBA + trivial; **pass branch partially identified → no "beats NBA" claim**. Mostly repackages the model. (`DECISION_LAYER_FINDINGS.md`) | `6a2fb16` |
| **Track 1 — ship** | `PROJECT_REPORT.md` (unified narrative); web demo (`app.py`/`index.html`) recast — false EPSA labels retired, verified agents added; portfolio page recast in its own repo. | `f1360a0`,`ae50702` |

---

## 2. Document read-order

| Doc | Use |
|---|---|
| **`PROJECT_REPORT.md`** | **START HERE** — the whole arc in one page |
| `BEAT1_FINDINGS.md` | the audit (37 configs re-scored, anti-selection, corrupt substrate) |
| `BEAT2_FINDINGS.md` | the repair + retrain verdict (out-selects NBA, 4/5 significant) |
| `BEAT2_ENRICH_RESULT.md` | strengthen-RL negative (state enrichment doesn't help) |
| `DECISION_LAYER_FINDINGS.md` | EV-greedy decision layer + OPE (circularity-clean, honest bounds) |
| `MODEL_CARD.md` | the supervised shot-quality model (variants, metrics, limits) |
| `HANDOFF_NEXT.md` (this) | status + the next-session plan |
| README / ARCHITECTURE / older `*_HANDOFF.md`, `step_*_recap.md` | history (some pre-audit; trust the docs above) |

---

## 3. THE PLAN FOR NEXT SESSION (prioritized)

**Everything technical is done. What remains is human-review + deployment decisions — none of which
should be done autonomously.**

1. **Review & merge PR #1 → `main`.** It's mergeable, no CI. Read `PROJECT_REPORT.md` + skim the Beat/Track
   findings. This brings the entire audit + repaired RL + supervised model onto `main`. *(Your call.)*
2. **Deploy the recast public surfaces (after review).**
   - Web demo: `app.py` + `templates/index.html` are recast (verified agents, false EPSA labels gone) but
     **deployment-facing — review before deploy.** Smoke-run locally first (`uvicorn app:app`).
   - Portfolio page: `~/Documents/portfolio/app/projects/nba-shot-selection/page.tsx` was recast to the
     verified story **but is uncommitted in its own repo** — review, commit there, and deploy (it's a
     separate Next.js repo; `npm`/build were NOT run).
3. **TS-sim parity re-export (only if you deploy the interactive sim).** `~/Documents/nba-rl-sim`
   (`rebuild/game-viewer`) was **NOT touched** this session. If the deployed sim should use the corrected
   features / verified agents, re-derive `src/engine/*.ts`, regenerate golden vectors + games, `npm test`
   (≤1e-6/≤1e-4 gates), human-review. This is the one piece of the original plan still genuinely open.
4. **Hardening — DONE 2026-06-26 (`HARDENING_FINDINGS.md`):**
   - ✅ Refit `shot_probability_model_v2` on the **sorted-tail game split** — the Track-3 selection-mask
     leak is fixed; every headline survives (AUC 0.580→0.570, skill +0.061→+0.054, still REAL).
   - ✅ **5-fold CV retrain** (25 agents) for train/test-boundary robustness: out-selects NBA in 25/25
     config-folds; beats the trivial heuristic in 20/25 (4–5/5 folds for the 4 significant configs,
     3/5 for `sb090`); positive in all 25. The single-split verdict was not split-lucky.
   - Still open (low ROI): multi-season validation; better tracking-based shooter-id for full autonomy.
     The model is at the real-world ceiling (0.62–0.75) and the RL edge is capped by the near-degenerate
     behavior policy, so don't expect large gains.

---

## 4. Environment & gotchas (lessons from this session)

- **Repo:** `~/Documents/School/AI4030/RL Project/NBA_Shot_Selection`. **venv:** `./venv` (use
  `venv/bin/python`; Python 3.14, torch 2.10, sklearn 1.8). **Branch:** `outcome-grounded-eval`.
- **No `timeout` binary on macOS**; **zsh errors on globs with no match** (`rm -f foo_*` fails if none
  exist — guard or skip).
- **Long training (>~30-40 min) gets killed if run as a plain background shell.** Launch DETACHED:
  `subprocess.Popen([...], start_new_session=True)` survives. It will NOT auto-notify on completion → poll.
- **Don't trust `grep "Episode N" stdout.log | tail`** for training progress — the log is block-buffered
  and lags badly (looked "stalled at 61,310" while actually at 76K). Use `tail` + the **weight-file mtime**.
- **Data files (gitignored, regenerable):** `processed_possessions_v2.pkl` (corrected, 116,928 poss /
  100,299 shots — the current substrate), `processed_possessions_v3enrich.pkl` (83-D enriched),
  `shot_probability_model_v2.pkl`, `player_zone_fg.pkl`, `pbp_2015_16.csv`. Raw SportVU `.7z`:
  `~/Downloads/NBA-Player-Movements/...` (636 games; 4 corrupt, skipped).
- **Logged behavior policy is degenerate:** non-terminal action is **100% pass-to-teammate-1** (verified)
  → offline RL can only learn shoot-vs-pass selection, not teammate choice; this caps everything.
- **Retrained agents** (results_beat2c/, gitignored weights): the 78-D matrix (`dueling_outcome`,
  `dqn_outcome` @100K, `dueling_model`, `dueling_sb090`, `dueling_sb110`, `bcq_outcome`) + the 83-D enriched
  (`*_enrich`). 76K/61K backups kept as `weights_*.pth`.

## 5. Reproduce the headline

```
venv/bin/python beat1_rescore.py                                  # audit: 37 configs anti-select
venv/bin/python 02_segment_locate.py --out processed_possessions_v2.pkl   # repair (shard for speed)
venv/bin/python validate_resegment.py --pkl processed_possessions_v2.pkl --label full   # basketball gate
venv/bin/python run_beat2c.py                                     # retrain on real-outcome reward
venv/bin/python beat2d_rescore.py                                 # policy eval: out-selects NBA (5/5)
venv/bin/python beat2d_skill_ci.py results_beat2c/<cfg>/<w>.pth   # skill vs trivial (4/5 significant)
venv/bin/python decision_layer.py ; venv/bin/python decision_ope.py        # Track 3 decision layer + OPE
```

git: `git log --oneline main..HEAD`. PR #1 open; **nothing merged, nothing deployed.**
