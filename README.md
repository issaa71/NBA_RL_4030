# NBA Shot Selection — Reinforcement Learning

**AISE 4030 Phase 3 — Group 11**
Evan Park, Issa Ahmed, John Kaniuk, Trent Jones, Aaqil Kassam Murji
Western Engineering, 2026

---

## Overview

An offline RL system that learns when to shoot and who to pass to in NBA possessions. Trained on 116,928 real possessions from the 2015-16 SportVU tracking dataset (631 games). The agent observes a 78-dimensional state (all 10 player positions, velocities, shooting stats, pass lane features, and player ID embeddings) and chooses from 5 actions: shoot or pass to one of 4 teammates.

**Verified models** (`results_beat2c/`): the regrounded RL agents **out-select NBA shot decisions by
+0.19–0.32 PPP** on real held-out outcomes. *(The legacy `results_v9/pbrs_lr1e4` agent — once called
"best" by the circular EPSA — actually **anti-selects** on real outcomes; kept only for before/after.)*

> **The honest arc of this project** (full story in **`PROJECT_REPORT.md`**): the RL agent was scored on
> a **circular** metric over **corrupt** data; a forensic audit proved the celebrated agents *anti-select*
> on real outcomes (Beat 1). The fix repaired the data substrate (release-localized, passes a
> basketball-sanity gate) and replaced the reward with **real shot outcomes**, then retrained — and the
> RL now **out-selects NBA (+0.19–0.32 PPP)** (Beat 2). The learned edge over a trivial heuristic was then
> **hardened with a full 5-fold cross-validated retrain (25 agents): out-selects NBA in 25/25 folds, beats
> the trivial rule in 20/25 — not split-lucky** (`HARDENING_FINDINGS.md`), and a decision-layer data leak
> was fixed. It also yields a standalone **verified shot-quality model (AUC 0.672 deployable / 0.733
> best)**. Honest scope: one-sided shot-selection, 2015-16. **Now merged to `main`; the web demo
> (`~/Documents/nba-rl-sim`) ships the verified agents — 11/11 parity tests green.** See
> `BEAT1_FINDINGS.md`, `BEAT2_FINDINGS.md`, `HARDENING_FINDINGS.md`, `MODEL_CARD.md`.

> **⚠️ Evaluation caveat (2026-06 audit).** The headline "EPSA" metric is a **circular proxy**: it
> is the cumulative PBRS-shaped *reward* the agent trains on (`evaluate_and_compare.py:103-116`) and
> never looks at a real shot outcome. Re-scored honestly on realized `shot_made` over the held-out
> 127-game split, the trained value head **does not beat a constant predictor** (log-loss 0.6876 vs
> base-rate 0.6875; AUC 0.502 — a statistical tie). The "55.4% agreement with NBA players / 811 bad
> shots / 4,476 missed opportunities / ~6× better than players" figures all derive from that same
> proxy and are **retracted as outcome claims.** The architecture contributions below are unaffected.
> Full audit + the honest evaluation: `RESULTS_NEXT_SESSION.md`, `NEXT_SESSION_HANDOFF.md`,
> `evaluate_outcomes.py`.

## Key Contributions

- **Potential-Based Reward Shaping (PBRS) with EPV** — Novel for basketball RL. Uses max(teammate EPVs) as potential function, theoretically preserving optimal policy (Ng et al., 1999).
- **Per-entity Q-value architecture** — Each teammate scored individually through shared Deep Sets heads. No published basketball RL paper does this.
- **Type-aware advantage normalization** — Prevents 4-vs-1 pass bias in Dueling DQN by normalizing pass advantages within the pass group only.

## Results

**These EPSA numbers are the circular proxy, NOT an outcome metric — see the caveat above.** They
rank policies by their own cumulative shaped reward (the training objective replayed), so the
ordering is in-sample and statistically indistinguishable; `shot_made` never enters. Retained only
for provenance.

| Model | EPSA *(circular proxy — not outcome-grounded)* | Pass% | Shoot% |
|---|---|---|---|
| Dueling DQN (PBRS) | +0.246 | 68% | 32% |
| DQN (PBRS) | +0.208 | 64% | 36% |
| Behavior (NBA) | +0.042 | 85% | 15% |

**Honest, outcome-grounded result** (real `shot_made`, held-out 127-game split, game-level
bootstrap CIs — `evaluate_outcomes.py`):

| Predictor | log-loss | Brier | AUC | vs base-rate |
|---|---|---|---|---|
| base-rate (constant) | 0.6875 | 0.2472 | 0.500 | — |
| **Dueling DQN, Platt(Q[shoot])** | 0.6876 | 0.2472 | 0.502 | **tie / marginally worse (CI includes 0)** |

(The raw `Q[shoot]` ranking is AUC **0.498** — *below* chance, anti-correlated with makes; the 0.502
above is after a negative-slope Platt re-orientation. Proper scoring rules, not AUC, carry the verdict.)

The trained model carries no measurable shot-outcome signal on this data; the diagnosed ceiling is
the segmentation pipeline, not the algorithm. Best weights: `results_v9/pbrs_lr1e4/dueling_dqn_weights.pth`

## The repaired model — a real, verified shot-quality model (the constructive payoff)

The audit's diagnosis was *the segmentation pipeline, not the algorithm, is the ceiling.* We **fixed it
and proved the constructive half.** Re-segmenting the raw SportVU tracking with correct shot attribution
(shooter = PBP `PLAYER1_ID` by EVENTNUM; ball-at-rim release localization; nearer-basket direction-free
distance — immune to the reflection bug that corrupted 44% of the old distances) and rich, reflection-immune
release-frame features (shot angle, shooter velocity, contest angle, lane occupancy, closing speed,
re-derived shot clock) yields a **calibrated P(make) model that actually works** — graded on real
`shot_made`, same held-out games as the RL model:

| model | log-loss | ECE | AUC |
|---|---|---|---|
| broken RL `pbrs_lr1e4` | 0.6876 | — | 0.502 *(coin flip)* |
| **TRACK-ONLY** — tracking only (incl. team spacing), no PBP text *(deployable)* | **0.6283** | **0.0077** | **0.672** |
| **BEST** — + PBP true distance + **shot type** | **0.5909** | 0.0126 | **0.733** |

**Verified:** every feature group is significant (paired game-level bootstrap); a shuffled-label control
collapses to AUC ~0.50 (the gains are genuine, not leakage — critical for the shot-type jump); a
**6-skeptic adversarial review** returned *SURVIVES_WITH_CORRECTIONS*; the AUC is split-invariant
(TRACK 0.658 ± 0.002, BEST 0.717 ± 0.003 over 6 random splits); it is sane on **real plays** (wide-open rim
0.81/actual 77%, contested 0.50/50%) and behaves like basketball (corner-3 > above-break-3, radial
shot-quality map, distance/openness curves). The v3 gains are research-driven: **shot type** (PBP
`EVENTMSGACTIONTYPE`, the biggest make-rate lever) plus tracking **touch-time / median-contest /
help-defender** features; a shooter-skill prior was tested and *rejected* (hurts calibration). See
`MODEL_V3_IMPROVEMENTS.md`. Applied counterfactually to every option at the shot moment, the model also
recovers a sensible **pass-vs-shoot** signal (endorses the shooter ~65% of the time, flags the egregious
passed-up looks) — the decision the RL agent claimed to make but couldn't.

→ **`MODEL_CARD.md`** (the shipped model), **`SHOT_QUALITY_VERIFICATION.md`** (adversarial review +
robustness + deployability), figures in `verdict_scripts/figures/shot_quality_{deliverable,behavior}.png`.
Build: `resegment_v2.py run` → `shot_quality.py --save` → `predict_shot_quality.py`.

## Project Structure

```
environment.py            # Gymnasium env, 78D state, PBRS rewards
q_network.py              # Per-entity QNetwork (Deep Sets)
dueling_q_network.py      # Per-entity DuelingQNetwork + type-aware normalization
dqn_agent.py              # DQN agent (Double DQN, CQL)
dueling_dqn_agent.py      # Dueling DQN agent
replay_buffer.py          # Experience replay with terminal oversampling
training_script.py        # Training loop with best-checkpoint saving
evaluate_and_compare.py   # Evaluation + comparison plots
app.py                    # FastAPI web visualization backend
templates/index.html      # Canvas frontend for court visualization
demo.py                   # CLI demo for presentations
00_pull_player_stats.py   # Pull per-player zone FG% from nba_api
02_segment_possessions.py # Process SportVU tracking data into possessions
config.yaml               # All hyperparameters
test_components.py        # 28 unit tests

# --- the repaired shot-quality model (the constructive result) ---
resegment_v2.py           # enhanced raw re-segmentation: correct attribution + rich tracking features
shot_features.py          # canonical release-frame feature formulas (single source of truth)
shot_quality.py           # calibrated model + ablation + leakage/importance verification [--save]
predict_shot_quality.py   # inference on the saved artifact (no train/serve skew)
robustness_check.py       # split-robustness across random game splits
autonomous_detect.py      # deployability: tracking-inferred shooter -> deployed AUC
make_figures.py / model_behavior.py  # deliverable + behavior figures
# sense-checks (does it make sense, visually + contextually?)
shot_trace.py             # frame-by-frame gather->release->arrival strips (segmentation foundation)
feature_overlay.py        # overlay contest/lane/velocity on real release frames
deep_sense.py             # subgroup calibration + zone coherence (corner-3 fact) + per-shooter
realplay_check.py / realplay_viz.py  # real-shot categories vs actual FG% + rendered plays
passing_check.py          # "pass to the open guy?" counterfactual decision signal
evaluate_outcomes.py      # outcome-grounded eval library (replaces the circular EPSA)
MODEL_CARD.md             # the shipped model card
```

## Setup

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Usage

```bash
# Train
python training_script.py --agent dueling --config config.yaml

# Evaluate (generates comparison plots)
python evaluate_and_compare.py

# Web visualization
uvicorn app:app --port 8001
# Open http://localhost:8001

# CLI demo
python demo.py --agent both --num 5
```

## Architecture

**State (78D):** 73 continuous features + 5 player IDs mapped through `nn.Embedding(450, 8)`.

**Network:** Deep Sets backbone with per-entity scoring:
- Defender phi (shared): `(x,y,vx,vy)` per defender -> mean pool -> 32D
- Teammate phi (shared): `(x,y,vx,vy,openness,fg%,dist,lane features + embedding)` per teammate -> 32D each (NOT pooled)
- Shoot head: context + defender pool -> Q(shoot)
- Pass head (shared): teammate phi + context + defender pool -> Q(pass_i)

**Reward (PBRS):** Potential function = max(teammate EPVs) excluding ball handler. Shoot reward = `bh_epv - phi(s)`. Pass reward = `gamma * phi(s') - phi(s)`.

**Training:** 100K episodes, Double DQN, LR=1e-4, gamma=0.95, linear epsilon decay over 40K episodes, hard target sync every 100 episodes, CQL alpha=0.0.

## Data

SportVU 2015-16 tracking data from [linouk23/NBA-Player-Movements](https://github.com/linouk23/NBA-Player-Movements). Play-by-play from [sumitrodatta/nba-alt-awards](https://github.com/sumitrodatta/nba-alt-awards). Player FG% from [nba_api](https://github.com/swar/nba_api).

## References

- Ng, Harada & Russell (ICML 1999) — Potential-based reward shaping
- Wang et al. (ICML 2016) — Dueling DQN
- van Hasselt et al. (AAAI 2016) — Double DQN
- Cervone et al. (JASA 2014/2016) — Expected Possession Value
- Chen et al. (CIKM 2022) — ReLiable: offline RL on SportVU
- Yanai et al. (AAAI 2022) — Q-Ball: DQN for player evaluation
