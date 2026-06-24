# HANDOFF — NBA Shot Selection RL Project
## For the next Claude Code session — April 4, 2026

### What This Project Is
AISE 4030 Phase 3 at Western Engineering. Group 11. DQN vs Dueling DQN for NBA shot selection using SportVU 2015-16 tracking data. **Deadline: April 5, 2026.**

### What's Done
1. **Full RL pipeline:** 116,928 possessions from 631 games, 78D state with pass lane features, player embeddings
2. **Novel per-entity Q-value architecture:** Each teammate scored individually (not mean-pooled). No published basketball RL paper does this.
3. **PBRS reward with EPV potential:** Theoretically grounded (Ng et al., 1999). Novel for basketball RL. No pass penalty needed.
4. **CQL=0.0:** Proven that any CQL > 0 crushes terminal shoot Q-values
5. **Type-aware advantage normalization** in Dueling DQN
6. **Volume-adjusted FG%:** <15 3PT attempts → 0%
7. **Web visualization:** FastAPI + Canvas at localhost:8000 with model selector, scoreboard, direction detection
8. **20+ trained models** with comprehensive experiment results

### Best Models
> **⚠️ EPSA is a circular proxy (2026-06 audit), not an outcome metric.** It is the agent's own
> cumulative PBRS-shaped reward; `shot_made` never enters. Re-scored honestly on real outcomes the
> best model ties a constant predictor (log-loss 0.6876 vs 0.6875, AUC 0.502). The "+0.239" ranking
> is in-sample and statistically indistinguishable across the v9 sweep. See `NEXT_SESSION_HANDOFF.md`
> (the current authoritative doc) and `RESULTS_NEXT_SESSION.md`.
- **Best overall:** `results_v9/pbrs_lr1e4/dueling_dqn_weights.pth` (Dueling; EPSA +0.239 *proxy, retracted*)
- **DQN baseline:** `results_v9/pbrs_dqn_nodist/dqn_weights.pth` (EPSA +0.228 *proxy, retracted*)
- All results in `results_v9/RESULTS_SUMMARY.md` (EPSA proxy only)

  *(Earlier drafts here quoted "58% pass / 84% shoot" splits that sum to >100% — dropped as garbled
  artifacts of the retracted proxy; see README/ARCHITECTURE for the consistent ~33% shoot / 67% pass.)*

### Critical Architecture Details
- **State:** 78D (73 continuous + 5 player IDs). Layout in `environment.py:88-140`
- **Networks:** Per-entity architecture in `q_network.py` and `dueling_q_network.py`. Shoot head + shared pass head.
- **Rewards:** PBRS in `environment.py:step()`. Φ(s) = max(teammate EPVs) excluding ball handler.
- **Direction detection:** `app.py:determine_direction_from_settled_possessions()` — Q1 settled possessions, team clustered on side = DEFENDING (inverted logic)
- **Config:** `config.yaml` — all hyperparameters. Key: `cql.alpha=0.0`, `rewards.pass=0.0`, `rewards.pass_distance_penalty=0.0`

### What's NOT Done (Priority Order)
1. **Report (6-8 pages)** — Biggest gap. 25% of grade. Required sections: Introduction, Background, Methodology, Evaluation Environment, Results & Discussion, Conclusion, References. Content exists in ROADMAP.md and ARCHITECTURE.md but both are outdated (v4/v5 era). Need full rewrite for v10.
2. **Presentation slides (10-12)** — 10% of grade. Problem → Algorithms → Architecture → Results → Analysis → Conclusion.
3. **Live demo prep** — Pick 2-3 good game moments. The web viz IS the demo. Update `app.py` MODELS dict with best weights.
4. **evaluate_and_compare.py** — Generate the 4 required comparison plots (learning speed, loss convergence, final performance, stability). Needs updating for 78D state and new architecture.
5. **Code cleanup** — Docstrings (rubric requires them), README.md update, requirements.txt, remove junk files. 10% of grade.
6. **AI usage log** — 5% of grade. Required appendix.
7. **Team contributions appendix** — Required.
8. **Update ROADMAP.md and ARCHITECTURE.md** — Currently describe v4/v5, need v10.

### Key Files
```
NBA_Shot_Selection/
├── app.py                    # FastAPI viz backend
├── templates/index.html      # Canvas frontend
├── environment.py            # Gymnasium env, 78D state, PBRS rewards
├── q_network.py              # Per-entity QNetwork
├── dueling_q_network.py      # Per-entity DuelingQNetwork + type-aware normalization
├── dqn_agent.py              # DQN agent wrapper
├── dueling_dqn_agent.py      # Dueling DQN agent wrapper
├── bcq_agent.py              # BCQ (failed experiment)
├── training_script.py        # Training loop
├── evaluate_and_compare.py   # Eval + comparison plots (needs update for v10)
├── 00_pull_player_stats.py   # FG% with volume adjustment
├── 02_segment_possessions.py # Pipeline with pass lane features
├── config.yaml               # All hyperparameters
├── processed_possessions.pkl # Training data (780MB)
├── player_zone_fg.pkl        # Volume-adjusted FG%
├── pid_map.json              # Player ID mapping
├── pbp_2015_16.csv           # Play-by-play for score/direction
├── results_v9/               # All experiment results
│   ├── RESULTS_SUMMARY.md
│   ├── pbrs_lr1e4/           # Best Dueling model
│   ├── pbrs_dqn_nodist/      # Best DQN model
│   └── ... (20+ experiment dirs)
├── config_v9_*.yaml          # Per-experiment configs
├── visualize_old.py          # Original matplotlib viz (backup)
├── ROADMAP.md                # Outdated (v4/v5)
├── ARCHITECTURE.md           # Outdated (v4/v5)
└── HANDOFF.md                # This file
```

### How to Run
```bash
cd "RL Project/NBA_Shot_Selection"
source venv/bin/activate

# Start viz
uvicorn app:app --host 0.0.0.0 --port 8000 --reload

# Train a model
python training_script.py --agent dueling --config config.yaml

# Evaluate
python evaluate_and_compare.py  # needs update for v10
```

### Things That Went Wrong (Read lessons.md)
- Fixed baselines create bistable shoot/pass behavior → PBRS solved it
- CQL crushes terminal action Q-values → set α=0.0
- Mean-pooling destroys per-teammate identity → per-entity Q-values
- EPV potential including ball handler makes shoot always ≤ 0 → exclude BH
- Pass penalty on top of PBRS makes agent shoot immediately → remove it
- Bayesian FG% shrinkage wrongly shrunk Curry → simple threshold instead
- SportVU direction: team clustered on side = DEFENDING (counterintuitive)

### Memory Files
All progress is saved in:
- `~/.claude/projects/-Users-issaahmed-Documents-School-AI4030/memory/project_nba_rl.md`
- `~/.claude/projects/-Users-issaahmed-Documents-School-AI4030/memory/lessons.md`
- `~/.claude/projects/-Users-issaahmed-Documents-School-AI4030/memory/user_issa.md`

### What the User Wants
Issa is an undergrad who wants to deeply understand the project before presenting. He cares about:
- Agent recommendations making basketball sense (not just high EPSA)
- The viz looking impressive for the live demo
- Being able to explain every design decision in Q&A
- Running more experiments when possible ("the more the better")
He does NOT want to just write the report — he wants to keep improving the agent. But the deadline is tomorrow and the report is 25% of the grade.
