# NBA Shot Selection RL Project — Roadmap

AISE 4030 Phase 3 — Group 11

## Timeline

- **Phase 2 (Trent):** Built initial environment with mock data, 5D state, basic DQN
- **Phase 3 start (Trent):** Wrote data pipeline (01-05 scripts), connected SportVU tracking data, built 12D state environment, added Dueling DQN architecture, shot probability model
- **Phase 3 completion / v2 (Issa + Claude, April 1 2026):** Redesigned state to 11 features, fixed broken features, implemented EPV rewards, Double DQN, retrained, generated all comparison plots
- **v3 (April 1 2026):** Deep research identified 8 design flaws. Fixed all 8: contest-adjusted reward, baseline centering (0.375), CQL offline RL penalty, game-level train/test split, EPSA metric, terminal oversampling, real-data decision maps, Discrete(2) action space
- **v4 (April 2 2026):** Full spatial upgrade — 48D state with all 10 player positions, ball-handler velocity, per-teammate stats, player ID embeddings (nn.Embedding). Rewrote pipeline to load 636 games from local .7z files (GitHub: linouk23/NBA-Player-Movements). 116,928 possessions (6.5x more data). Discrete(5) with differentiated per-teammate pass rewards

---

## What We Did (Step by Step)

### Step 0: Setup
- Installed `nba_api`, `scikit-learn`, `seaborn`, `pytest`
- Archived old mock-data results to `old_results/`
- Initialized git repo, created `.gitignore`

### Step 1: Pull Player Zone FG% from nba_api
- **File created:** `00_pull_player_stats.py`
- Pulled per-player FG% across 7 distance zones (0-5ft, 5-9ft, 10-14ft, 15-19ft, 20-24ft, 25-29ft, 30+ft) using `ShotChartDetail` endpoint for 2015-16 season
- 286 of 287 players in our data had stats
- **Output:** `player_zone_fg.pkl`
- League averages: 58.4% at rim, 40.3% midrange, 34.6% on threes

### Step 2: Rebuild Data Pipeline
- **File modified:** `02_segment_possessions.py`
- Switched from `small` (25 games) to `medium` config (100 games, 46K events)
- Removed broken features: `player_id` (normalization exploded to ~3600), `score_diff` (all zeros), `game_clock` (weak signal without score context), `ball_handler_fg_pct` (constant 0.45)
- Added: `ball_handler_zone_fg_pct`, `best_open_teammate_dist_to_basket`, `best_open_teammate_zone_fg_pct`
- Tracked teammate player IDs (not just positions) for zone FG% lookup
- **Result:** 17,902 possessions, avg 5.7 steps, 417 unique zone FG% values

### Step 3: Rebuild Shot Model
- **File modified:** `03_build_shot_model.py`
- Added `ball_handler_zone_fg_pct` as 4th feature (20% importance)
- AUC improved from 0.49 (inverted) to 0.515
- Shot model ultimately not used in v2 (replaced by EPV reward)

### Step 4: Update Environment to 11D State
- **File modified:** `environment.py`
- New 11-feature state with corrected observation bounds (closest_defender_dist 0-50 not 0-30)
- Min-max normalization to [0, 1] for all features

### Step 5: Config + Agent Updates
- **Files modified:** `config.yaml`, `dqn_agent.py`, `dueling_dqn_agent.py`
- `state_dim: 12 → 11`
- Linear epsilon decay over 10K episodes (was multiplicative 0.995, hit minimum by episode 900)
- `grad_clip: 10.0 → 1.0`
- `min_replay_size: 1000 → 500`
- `num_episodes: 50000 → 20000`

### Step 6: Fix Training Logging
- **Files modified:** `training_script.py`, `utils.py`
- Added `episode_lengths` and `episode_epsilons` tracking (rubric requires all 4 metrics)

### Step 7: Train v1
- Both agents trained 20K episodes on M5 MPS
- **Results were bad** (see v1 results below)

### Step 8: Research + Diagnosis
- Launched research agents to study RL literature on this dataset
- Found ReLiable (CIKM 2022) and Q-Ball (AAAI 2022) used same SportVU data
- Diagnosed "pessimistic bootstrap collapse" — agent learned to never shoot
- Root cause: miss penalty (-1.0) made shooting look risky, pass (0.0) was always safe

### Step 9: Implement Fixes (v2)
- **Expected Points reward** in `environment.py`: `zone_fg_pct * point_value` instead of stochastic make/miss
- **Pass penalty** in `config.yaml`: `pass: 0.0 → -0.05`
- **Miss penalty removed**: `missed_shot: -1.0 → 0.0`
- **Double DQN** in both agents: online net selects action, target net evaluates
- **Target update frequency**: `10 → 100` episodes
- **Truncation fix** in `training_script.py`: store `terminated` not `done` to prevent incorrect Q-bootstrap zeroing

### Step 10: Train v2 + Evaluate
- Retrained both agents 20K episodes
- Generated all comparison plots in `comparison_plots/`
- Created `evaluate_and_compare.py` (baselines + 6 plots + decision maps)
- Created `demo.py` for live presentation
- Created `test_components.py` (27 tests)

---

## Key Decisions

| Decision | Why |
|---|---|
| Remove player_id from state | Normalization produced values ~3600, not learnable |
| Remove score_diff | All zeros — never computed from play-by-play |
| Remove game_clock | Weak without score_diff context |
| Add zone-specific FG% (from nba_api) | Per-player shooting ability by distance is the key signal |
| Add best_open_teammate features | Agent needs to evaluate pass targets, not just current shooter |
| Linear epsilon decay over 10K | Multiplicative 0.995 reached min by ep 900 — no exploration |
| EPV reward instead of stochastic | Shot model AUC 0.515 injected pure noise; EPV gives clean signal |
| Pass penalty -0.05 | Prevents "always pass" degenerate policy |
| Double DQN | Reduces overestimation of pass Q-values |
| target_update_freq 100 | Freq 10 was too aggressive, target net nearly identical to online |

---

## Results

### v1 (stochastic make/miss, pass=0, standard DQN)

| Policy | Mean PPP | Std |
|---|---|---|
| Always Shoot | 0.670 | 1.884 |
| Random | 0.472 | 1.625 |
| Behavior (NBA) | 0.426 | 1.754 |
| Dueling DQN | **0.120** | 1.189 |
| DQN | **0.068** | 1.215 |

**Problem:** Both agents learned to never shoot (pessimistic bootstrap collapse).

### v2 (EPV reward, pass=-0.05, Double DQN, target_freq=100)

| Policy | Mean PPP | Std |
|---|---|---|
| **Dueling DQN** | **0.660** | 0.606 |
| **DQN** | **0.647** | 0.623 |
| Always Shoot | 0.435 | 0.449 |
| Behavior (NBA) | 0.219 | 0.737 |
| Random | 0.175 | 0.562 |

**Both agents beat all baselines.** Dueling DQN +52% over always-shoot.

---

## 11-Feature State Vector

| # | Feature | Range | Source |
|---|---|---|---|
| 0 | grid_zone | 0-49 | Half-court 10x5 grid |
| 1 | distance_to_basket | 0-50 ft | Euclidean from basket |
| 2 | closest_defender_dist | 0-50 ft | Nearest defender |
| 3 | num_defenders_within_6ft | 0-5 | NBA "contested" definition |
| 4 | best_teammate_openness | 0-50 ft | Most open teammate's defender dist |
| 5 | num_open_teammates | 0-4 | Teammates with defender > 6ft |
| 6 | shot_clock | 0-24 s | Seconds remaining |
| 7 | is_three_point_zone | 0-1 | Beyond 22ft from basket |
| 8 | ball_handler_zone_fg_pct | 0-1 | Player's FG% in this distance zone (nba_api) |
| 9 | best_open_teammate_dist_to_basket | 0-50 ft | Distance of best pass target |
| 10 | best_open_teammate_zone_fg_pct | 0-1 | Pass target's FG% at their distance (nba_api) |

All features normalized to [0, 1] via min-max scaling in `environment.py`.

---

## v3 Changes (April 1, 2026)

Deep research (Claude) identified 8 design flaws. All fixed:

### Step 11: Contest-Adjusted, Baseline-Centered Reward (Flaws 1+3)
- `reward = (zone_fg_pct * point_value * min(def_dist/6, 1.0)) - 0.375`
- Defender proximity now affects reward (linear contest factor)
- Centered at dataset mean EPV (0.375) so below-average shots are negative

### Step 12: CQL Offline RL Penalty (Flaw 4)
- Added Conservative Q-Learning penalty to both agents' loss functions
- `loss = td_loss + alpha * (logsumexp(Q) - Q_data)`
- Grid search: alpha={0.1, 0.5, 1.0}, winner: alpha=0.1

### Step 13: Game-Level Train/Test Split (Flaw 5)
- Split by game_id instead of index to prevent within-game leakage
- Added game_id to each decision point in pipeline

### Step 14: Evaluation Fixes (Flaws 6, 7, 8)
- Relabeled PPP → EPSA (Expected Points per Shot Attempt)
- Terminal transition oversampling (3x in replay buffer)
- Real-data decision maps (aggregate from test possessions, not synthetic states)

### Step 15: Best-Checkpoint Saving
- Save model weights when eval EPSA improves, not at end of training
- Prevents late-training degradation from overwriting peak performance

### v3 Results
| Policy | Mean EPSA |
|---|---|
| Dueling DQN | +0.172 (best checkpoint) |
| DQN | +0.161 (best checkpoint) |
| Always Shoot | -0.061 |
| Random | -0.087 |
| Behavior (NBA) | -0.334 |

---

## v4 Changes (April 2, 2026)

### Step 16: Full Spatial State (48D)
- Added all 5 defender positions (sorted by distance to ball-handler)
- Added all 4 teammate positions (sorted by distance to ball-handler)
- Added per-teammate openness, zone FG%, distance to basket (all 4, not just best)
- Added help defender distance (2nd closest defender)
- Added ball-handler velocity (vx, vy from consecutive frame displacement)
- Added shot clock urgency: max(0, (7 - shot_clock) / 7)
- State: 43 continuous features + 5 player IDs = 48D total

### Step 17: Player ID Embeddings
- nn.Embedding(450, 8) for ball-handler + 4 teammates
- Compact ID remapping at load time (raw NBA IDs → 0-447)
- Network splits state: first 43 dims → continuous, last 5 → embedding lookup
- Concatenated (43 + 40 = 83D) feeds into MLP [512, 256, 128]

### Step 18: Full 636-Game Dataset
- Cloned linouk23/NBA-Player-Movements from GitHub (raw .7z game files)
- Downloaded play-by-play CSV and merged with tracking data
- Rewrote pipeline to process one game at a time (memory-safe)
- 116,928 possessions from 631 games (6.5x more than v3's 17,902)

### Step 19: Differentiated Pass Rewards
- Discrete(5): shoot + pass_to_teammate_{1-4} (sorted by distance to BH)
- Pass reward based on target teammate's EPV: `(tm_fg * pts * tm_contest) - 0.375) * 0.3 + pass_penalty`
- Agent learns WHO to pass to, not just whether to pass

### Step 20: Failed Optimization Attempt + Diagnosis
- Changed 6 things at once: n_step=3, CQL=0.01, soft targets, batch=256, buffer=200K
- Performance collapsed from +0.14 to -0.05 EPSA
- Deep research diagnosed: CQL too low (disabled conservatism), n-step toxic for 5.7-step episodes, soft targets destabilize embeddings
- Reverted to: 1-step TD, CQL=0.1, hard sync, batch=64, buffer=100K
- Lesson: never change more than 2 hyperparameters at once

### v4 Results (training in progress)
- Dueling DQN: +0.078 EPSA (100K episodes, 116K possessions)
- DQN: training now

---

## What's Left

- [ ] Final v4 evaluation + comparison plots
- [ ] Court visualization with real-time Q-value overlay (using linouk23/NBA-Player-Movements animation)
- [ ] Report (6-8 pages, Google Docs → PDF)
- [ ] Presentation (10-12 slides)
- [ ] Q&A prep (Bellman equation, Dueling DQN intuition, EPV reward, v1→v4 evolution, CQL, embeddings)
- [ ] AI Usage Log + Team Contributions appendices

---

## References

- ReLiable (Chen et al., CIKM 2022) — Offline DQN on same SportVU data
- Q-Ball (Yanai et al., AAAI 2022) — DQN on SportVU for player evaluation
- PlayBest (Chen et al., CIKM 2024) — Diffusion model on SportVU, miss penalty = 0
- POINTWISE/EPV (Cervone et al., 2014/2016) — Expected possession value framework
- Sandholtz & Bornn (2020) — MDP shooting strategy analysis
- Double DQN (van Hasselt et al., AAAI 2016) — Fixes overestimation bias
- Dueling DQN (Wang et al., ICML 2016) — V(s) + A(s,a) decomposition
