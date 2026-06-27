# NEXT SESSION HANDOFF — NBA Shot Selection

**Written 2026-06-24. This is the authoritative entry point for the next session. Read this first.**

It supersedes the "tune the RL model" framing of `MODEL_HANDOFF.md`. Every number below was produced
**firsthand** this session (reading the code, loading `processed_possessions.pkl`, scoring the trained
checkpoint, and parsing the raw play-by-play), then independently corroborated by a 12-agent
diverge→define→converge→critique workflow and an adversarial pass. Reproduction scripts live in
`verdict_scripts/` and each ran successfully.

> **You are starting with bypass permissions (autonomous).** This document is written so you can execute
> top-down without checking in. Each work step has exact commands, a decision rule, a success criterion, and
> a parity tag. Do the parity-safe steps (A, B, C) first; the parity-costly rebuild (D) is last and triggers
> a coordinated web-demo re-export (§8).

---

## 0. Document read-order map

| Doc | Status | Use |
|---|---|---|
| **`NEXT_SESSION_HANDOFF.md`** (this) | **CURRENT — start here** | Verdict, evidence, work plan, parity, gotchas |
| `MODEL_VERDICT.md` | CURRENT (short verdict) | One-page summary of the same conclusion |
| `export_demo/EXPORT_README.md` | CURRENT | Authoritative 78-D feature + network spec (parity) |
| `MODEL_HANDOFF.md` | SUPERSEDED framing, still useful diagnostics | Its R1–R18 are inputs, **not** a menu; its "improve the RL" premise is wrong (see §2) |
| `README.md`, `HANDOFF.md`, `ARCHITECTURE.md` (results section) | **STALE — claims need retraction** (§9, Step C) | Do not cite their numbers |
| `ROADMAP.md`, `results_v9/RESULTS_SUMMARY.md`, `step_0X_recap.md` | HISTORICAL | Context only |

---

## 1. TL;DR

**The data pipeline, not the model, is the ceiling.** On this dataset the features carry essentially **no
shot-outcome signal**, and the evaluation (“EPSA”) is **circular** — it never looks at a real outcome. No
reward / architecture / algorithm change can credibly beat `results_v9/pbrs_lr1e4`, because there is nothing
to learn from these features and no honest metric to win on. The public-facing “EPSA +0.239 / +0.273 /
~6× better than NBA players / 55.4% agreement / 811 bad shots” are **circular-proxy artifacts**, not outcome
results.

The signal **exists in reality** (raw play-by-play: shot-distance→make AUC **0.588**, clean FG% curve). The
segmentation pipeline destroyed it. The creditable path is: **(A)** re-ground evaluation in real outcomes,
**(B)** add honest supervised baselines, **(C)** retract the stale claims, **(D)** rebuild the segmentation.
Reframe the artifact from a 5-action RL recommender to a **calibrated binary shoot-quality detector**.

---

## 2. The two goals, and why "improve the RL" was the wrong frame

`MODEL_HANDOFF.md` split the work into Goal A (interpretable value / "fix the negative Q") and Goal B
(genuinely better decisions). Both are now resolved:

- **Goal A is a non-issue.** The all-negative Q is *by design*: PBRS sets Φ(s) = max-teammate-EPV, so
  Q ≈ shot-EV − best-teammate-EV (an EPV-Added advantage). Shaping is argmax-invariant (Ng & Harada), so
  "fixing negativity" is pure relabel/display work. (Finding **F7**.)
- **Goal B cannot be won on this data.** The features don't predict outcomes (§3). More sweeping, new RL
  classes, or architecture changes cannot manufacture signal that isn't there. The diagnosed ceiling is the
  data, not the algorithm family.

---

## 3. The evidence (all firsthand; honest game-level split; graded on real `shot_made`)

The split: `environment.load_and_preprocess_dataset` sorts the 631 game_ids and takes the last 20% as test
→ **504 train / 127 test games, 80,355 train shots / 19,944 test shots**, realized FG% **44.7%**.
**Use this exact split** for any head-to-head (it is NOT the same as `test_game_ids.json` — see §10).

| # | Measurement | Result | Repro |
|---|---|---|---|
| 1 | Reward proxy `zone_fg×contest` vs real makes | **AUC 0.508**; log-loss/Brier *worse* than base-rate | `ceiling.py` |
| 2 | **Trained `pbrs_lr1e4` `Q[shoot]`** vs real makes | **AUC 0.498**; logloss **0.6876** vs base-rate **0.6875** (worse than a constant); margin AUC 0.503; corr(Q, proxy)=0.45 | `rl_probe.py` |
| 3 | Best supervised model on 9 hand features | **AUC 0.57** (clean NBA shot models reach 0.65–0.70) | `ceiling.py` |
| 4 | Each spatial feature alone (distance, defender-dist, is_three, zone_fg) | **≈ 0.50**, even in the clean <15 ft subset (distance AUC 0.497) | `ceiling.py`, `ceiling2.py` |
| 5 | Only feature nominally above chance: `shot_clock` | AUC 0.54, but a **statistical tie** (bootstrap CI touches 0) and **likely artifact** (inverted FG% curve; 23.4% pinned at exactly 24.0) | `shotclock.py` |
| 6 | Processed data: shots placed > 30 ft | **43.8%** (bimodal spike at 38–50 ft; max shot dist 48.7 ft) | `verify_data.py` |
| 7 | is_three_point_zone | **54.7%** of shots / **67.7%** of all decision points (real NBA ≈ 30–40%) | `verify_data.py` |
| 8 | **REAL play-by-play** distance vs makes (186,401 shots) | **AUC 0.588**; clean curve 58%@rim → 35%@24-30 → 14%@30ft+; only **0.5%** of shots > 30 ft | `pbp_signal.py` |
| 9 | Pass **receiver** recoverable from sequence | **99.94%** of 556,828 passes (next BH ∈ current 4 teammates); slot dist 36.4/28.2/21.0/14.4% | `receiver.py` |

**The chain:** the reward proxy is uncorrelated with makes (1) → the model faithfully regressed that proxy
(corr 0.45) → so the model is uncorrelated with makes (2) → the supervised ceiling is near-useless (3,4) →
because the geometry is corrupted (6,7) → which the raw PBP proves is a pipeline defect, not basketball (8).
And the circular eval (§4) never detected any of it.

---

## 4. Why the current evaluation ("EPSA") is invalid

`evaluate_and_compare.py:103-116` defines "EPSA" as the **cumulative PBRS-shaped reward** of a rollout,
built from the same `_compute_epv` (Φ) and `_compute_raw_shoot_reward` formulas the agent trains on
(`environment.py:340-384`). Four compounding errors:

1. **Circular:** the metric *is* the training objective replayed — the agent is graded on its own loss.
2. **Never touches reality:** `shot_made` does not enter the metric at all.
3. **Fake baseline:** the "Behavior" baseline (`evaluate_and_compare.py:83-100`) is logged-action replay
   through the identical proxy, collapsed to shoot/pass — not a learned policy.
4. **In-sample, reported to 3 decimals:** the whole v9 sweep (+0.232…+0.239) is one
   statistically-indistinguishable number presented as a ranking.

---

## 5. Verified findings (with exact references)

All TRUSTED = verified firsthand this session unless tagged RE-CHECK.

- **F1 — Dead shot model. (TRUSTED)** `environment.py:368-384` (`_compute_raw_shoot_reward`) is the
  deterministic `zone_fg_pct × point_value × contest_factor`. The loaded GBM (`shot_probability_model.pkl`)
  is stored at `__init__` (`environment.py:65`) but `predict_proba` is **never called**. The `step`
  docstring claiming "stochastic" outcomes (`environment.py:192`) is false.
- **F2 — Circular EPSA. (TRUSTED)** See §4. `evaluate_and_compare.py:103-116`, `:83-100`.
- **F3 — Two-layer data corruption. (TRUSTED — sharper than `MODEL_HANDOFF.md` R10.)**
  - *Layer 1 — reflection:* `determine_offensive_direction` (`02_segment_possessions.py:247-286`, esp.
    `:283`) sets a whole (team, quarter)'s attacking direction from **one** made-shot `ball_x`; when wrong,
    `normalize_to_half_court` (`:358`, `:387`) mirrors all positions to the far half → the 38–50 ft spike.
    Per-game ≈42% of shots are reflected (`verify_data.py`).
  - *Layer 2 — shot-moment/shooter attribution:* the terminal shot's `distance_to_basket` is the
    ball-handler's position at a 2 Hz-sampled ball-handler-change moment (`02_segment_possessions.py:402`),
    not the actual shot release. **Even non-reflected near-basket shots show flat FG% vs distance**
    (`ceiling2.py`: distance-AUC 0.497 at ≤15 ft). **⇒ The `MODEL_HANDOFF.md` R10 one-line direction fix is
    NOT sufficient by itself.** Step D must fix attribution too.
- **F4 — Distance decorrelated from outcome. (TRUSTED)** Flat realized FG% across all distance buckets
  (`verify_data.py`, `ceiling.py`). This is what caps every model.
- **F5 — Action-independent transitions. (TRUSTED)** A pass (action 1-4) does `current_step += 1` to the
  logged next point (`environment.py:218-249`); the successor state is identical regardless of teammate.
- **F6 — The 4-way pass choice is ungrounded for RL, but the receiver is recoverable for supervision.
  (TRUSTED)**
  - In `config_v9_pbrs_lr1e4.yaml`, `pass_distance_penalty: 0.0` and `pass: 0.0`, so all four pass actions
    get **identical reward** (`environment.py:229`) and identical successor → zero RL signal distinguishing
    teammates. `_compute_pass_reward` (`environment.py:390-429`, which *would* differentiate by teammate
    quality) is **dead code**, never called by `step`.
  - The logged `action` field is **binary** (0=shoot 100,299, 1=pass 573,457). There is no teammate-target
    *action label*.
  - **BUT** a *descriptive* receiver label is recoverable: the next decision point's `ball_handler_player_id`
    equals one of the current 4 sorted `teammate_player_ids` in **99.94%** of passes (`receiver.py`). So a
    supervised "who did they pass to" model is possible (majority-class baseline 36.4%) — descriptive, not
    "who *should* they pass to."
- **F7 — PBRS policy-invariance. (TRUSTED)** Negative Q is by design; argmax is unchanged by shaping. §2.

---

## 5b. Visual / common-sense verification (watch it, don't trust the aggregates)

Rendered concrete possessions and the model's decisions on real states (`verdict_scripts/visual_*.py`,
figures in `verdict_scripts/figures/`). What you SEE confirms the verdict and adds one finding:

**Broken (as expected):**
- **Shots are literally from half court.** 40% of shots pile into the single far column (the half-court
  line); the half-court cell alone holds **19,020** of 100,299 shots. Rendered reflected possessions show
  **all 10 players collapsed onto the half-court line** — the `normalize_to_half_court` clip (`:123`)
  crushing a wrongly-flipped possession. Near-basket possessions look spatially normal. (`v1_shot_density`,
  `v2_possessions`.)
- **The model recommends shooting from >30 ft on 18% of its shoot calls** — nonsensical, though less often
  than the 44% base rate (it leans slightly toward closer shots).
- **The model's pass target is meaningless:** it picks the most-open of 4 teammates only **24.6%** (chance
  is 25%). Confirms F6 — the pass head learned nothing about *who*.

**NEW finding — relative geometry (openness) is ALSO corrupted, not just absolute position:**
- **Actual logged players pass to the most-open teammate only 21.9% of the time — *below* chance (25%).**
  In real basketball this would be well above chance. The `teammate_openness` feature does not track real
  passing, because reflected possessions collapse everyone onto x≈47 (the clip), destroying relative spacing
  too. So even openness/contest *relative* features are degraded, not only absolute distance. (`receiver.py`,
  `visual_model_behavior.py`.)

**The trap — one behavior LOOKS sensible but is not outcome-valid:**
- The model **avoids fully-contested shots** (5.5% of model-shoots have a defender <2 ft vs 30.8% of all
  shots) and shoots when more open (mean defender 7.5 ft for shoot vs 3.0 ft for pass). This *looks* like
  good shot selection — **but it is tautological**: the reward hard-codes `contest_factor = min(def/6, 1)`
  (`environment.py:383`), so the model merely regurgitates "open = better." And defender-distance has
  **AUC 0.504 vs real makes** (F4) — open shots in this data do *not* go in more. So the one sensible-looking
  behavior is a reward artifact, not learning grounded in reality. **This is exactly the "looks fine if you
  just watch it" trap** — verify against outcomes, not against the reward.

## 6. The honest objective (settle this before any modeling)

**Objective:** calibrated **P(make | pre-shot state)** graded against real `shot_made` on the 100,299
terminal shots. Expected-points = P(make) × point_value is the derived business quantity, but **grade on
make-probability** so the is_three/point-value corruption (F3) can't launder into the score.

**Metrics (game-level split, game-level bootstrap CIs):** **log-loss + Brier + ECE/reliability** are
co-primary (calibration matters because discrimination is near-chance per F4). AUC/PR-AUC secondary, always
vs the 0.4446 base-rate and a logistic-on-distance reference.

**What is NOT identifiable on this data (do not claim it):** the value of the *continue/pass* branch (we
only ever observe the trajectory the player actually took; F5 makes the successor identical regardless of
teammate); win-probability / score-margin (no score/clock-context fields in the decision dicts);
full-policy OPE (no behavior-policy propensities, action-independent transitions). **Any "beats NBA players"
claim is forbidden** — it requires the unobserved counterfactual.

**The bar to beat `pbrs_lr1e4`:** strictly lower held-out **log-loss AND Brier** than its implied
make-probability, with the 95% game-level bootstrap CI of the paired difference **excluding 0**, and ECE no
worse. A method that only improves AUC does not clear the bar. (Established result: `pbrs_lr1e4` ties — in
fact slightly loses to — the base-rate, so re-scoring it this way is itself the first honest test.)

---

## 7. Options considered (the full divergent space)

The workflow fanned out 7 lanes; the strongest ideas, so you have the menu — not just the recommendation.
Tags: `[RL-stance | effort | parity]`.

**Recommended (rank 1):** Calibrated shot-quality detector on `shot_made`, graded by log-loss/Brier/ECE.
`[scraps-RL | S | safe]`. **Critique caveat (important):** on the *current corrupted* data the only signal
is `shot_clock`, the lift is a **statistical tie** with base-rate, and `shot_clock` is itself suspect. So on
current data this is essentially a **null result** — ship it *with* the audit, not as a "detector" headline.
The detector only becomes worthwhile **after Step D** (data repair).

Other strong framings:
- **Geometry-repair as the centerpiece.** `[neutral | M/L | costly]` — the bug fix *is* the contribution;
  this is Step D. Highest latent value.
- **Data-forensics / ML-audit case study.** `[scraps-RL | M | safe]` — the F1–F7 teardown + the honest
  re-scoring is a differentiated, defensible portfolio artifact ("a polished RL pipeline claiming
  6×-better-than-players was scored on a circular proxy over 40%-reflected geometry; here's the proof").
- **Binary shoot-vs-continue behavior cloning.** `[scraps-RL | S | safe]` — the only real action label;
  report PR-AUC on the minority shoot class (NOT accuracy; all-continue scores ~85%). Descriptive.
- **Receiver-prediction model.** `[scraps-RL | M | safe]` — now that F6 shows 99.94% recoverability; a novel
  *descriptive* artifact (who DID receive), majority baseline 36.4%. Still not "who should."
- **One-step IQL / Expected-SARSA bandit** (the RL steelman). `[hybrid | M/L | safe]` — kills the
  phantom-action max (respects F5/F6); but it is mathematically a contextual bandit, so its expected **tie**
  with a supervised regressor is itself the proof that sequential RL buys nothing here. Run only if a course
  rubric demands an RL artifact.
- **Learn from raw 25 Hz frames / generative-simulator / game-theoretic.** `[XL | costly]` — intellectually
  rich but unvalidatable as a *policy* on this data (F5/F6); deprioritize.

**Explicitly do NOT do:** more CQL/BCQ (mechanically doomed — both crush the rare terminal shoot action PBRS
already centers negative), more LR/gamma/episode/net sweeps (the v9 cluster is one number; the net-size axis
was likely a no-op because `hidden_layers`/`dropout_rate` are accepted-but-unwired in `q_network.py`),
Decision Transformer.

---

## 8. RECOMMENDED WORK PLAN (execute top-down)

Parity-safe steps A–C first; parity-costly D last. Run everything with `venv/bin/python` from the repo root.

### Step A — Outcome-grounded evaluation module `[parity-safe]`
**Goal:** a reusable `evaluate_outcomes.py` that replaces EPSA. For any predictor of P(make|state), on the
sorted-tail 127-game test split, report **log-loss, Brier, ECE + 10-bin reliability diagram, AUC**, with
**game-level bootstrap 95% CIs** (resample whole test games, 2000×). Include the **base-rate (0.4446)** and
**logistic-on-distance** references, and **re-score `pbrs_lr1e4`** (`Q[shoot]`, Platt-scaled on train) as a
first-class entry.
**Reuse:** `verdict_scripts/rl_probe.py` (loads the checkpoint, builds states via `env._build_state`,
extracts `Q[shoot]`) and `verdict_scripts/ceiling.py` (split + metrics) as the basis.
**Command pattern:** `venv/bin/python evaluate_outcomes.py` (new file).
**Decision rule / expected:** `pbrs_lr1e4` ties or slightly loses to the base-rate (logloss ≈0.6876 vs
0.6875). That is the headline non-circular result. **Success:** the module emits a table + reliability PNG
and the paired-bootstrap CI for every method vs base-rate and vs `pbrs_lr1e4`.

### Step B — Honest supervised baselines `[parity-safe]`
**Goal:** train and score, on the Step-A metric: (i) calibrated shot-quality model (try the 9-feature set
and a **reflection-invariant** subset — but note the ablation result: `shot_clock` carries all of it, so
**report a `shot_clock`-ablation row**); (ii) binary shoot-vs-continue BC (PR-AUC on the shoot class);
optionally (iii) the receiver-prediction model from F6 (top-1 accuracy vs the 36.4% majority baseline).
**Reuse:** `verdict_scripts/ceiling.py`, `ceiling2.py`, `shotclock.py`, `receiver.py`.
**Decision rule:** a model "beats" `pbrs_lr1e4` only if logloss AND Brier improve with the paired bootstrap
CI excluding 0 (§6). **Expected on current data:** everything ties the base-rate ⇒ the honest finding is
"corruption is the ceiling." **Do not over-claim the `shot_clock` lift** (tie + likely artifact, §5/§9).

### Step C — Retract / recast stale claims `[parity-safe]`
Replace circular-proxy numbers with honest framing. Files and the exact strings to fix:
- **`README.md`** (repo): "Best model … EPSA +0.246 / +0.239", "55.4% agreement with NBA players",
  "811 bad shots", "4,476 missed opportunities". Recast: "EPSA is a circular proxy (never graded on real
  outcomes); when the model is scored on realized `shot_made` it does not beat a constant predictor
  (AUC 0.498)."
- **`~/Documents/nba-rl-sim/README.md`** (web demo, **portfolio-facing**): "Dueling DQN EPSA **+0.273 vs
  +0.044** for NBA players", "127,353 decision points". Same recast; retire the implied "better than players."
- **`HANDOFF.md`**: the "Best models" / agreement / bad-shot section.
- **`ARCHITECTURE.md`**: the Results section (lines ~270-290, "55.4% agreement", EPSA). Keep the architecture
  description (it is accurate); caveat the results.
Keep the genuinely-true claims: per-entity Deep-Sets architecture and PBRS are novel; the TS↔Python parity
(≤1e-4) is real.
**Success:** no document asserts an outcome-grounded quality claim that the §3 evidence contradicts.

### Step D — Data rebuild (the real lever) `[parity-COSTLY]`
**Goal:** recover real shot signal. Two fixes, both required (F3):
1. **Robust offensive direction:** replace the single-made-shot anchor in `determine_offensive_direction`
   (`02_segment_possessions.py:247-286`) with a **majority vote over many made-shot shooter positions** (or
   per-possession mean offensive x).
2. **Correct shot-event attribution:** anchor each terminal shot to the **play-by-play** (`pbp_2015_16.csv`
   carries true shot distance + made/miss via `EVENTMSGTYPE` 1/2 and the description text; see
   `verdict_scripts/pbp_signal.py` for the parser) instead of the 2 Hz ball-handler-change position.
3. **Validation gate:** assert **< 5% of shots fall beyond 30 ft** before saving the pkl (real data: 0.5%).
**Falsifiable success test:** post-fix shot-distance histogram becomes **unimodal**, and **distance-alone
AUC climbs from ≈0.49 to ≈0.59** on the Step-A metric (matching raw PBP). If signal does NOT recover, the
corruption is deeper than direction+attribution — itself a strong finding; document and stop.
**Then:** re-fit the shot-quality model + re-run Step A. **Parity:** this changes feature *values* → triggers
the full coordinated web-demo re-export (§9). Do D only after A–C are banked.

---

## 9. Parity contract with the web demo (`~/Documents/nba-rl-sim`, branch `rebuild/game-viewer`)

The browser demo reproduces the Python model to tight tolerances; changes propagate as follows.

**Parity-safe (Steps A–C + any reward/training/eval change):** retrain if needed, re-export weights, re-run
tests. Workflow: `venv/bin/python scripts/export_demo_data.py` → copy `model_weights.dueling.json` into
`~/Documents/nba-rl-sim/public/data/` → `cd ~/Documents/nba-rl-sim && npm test`. ~10 min, low risk.

**Parity-costly (Step D — feature *values* shift; or any feature-layout/architecture change):** must
re-derive the TS engine and regenerate all fixtures. Touch: `src/engine/features.ts` (78-D build + LOW/HIGH
norm), `src/engine/network.ts` (forward pass), `src/engine/live.ts` (possession detection / velocity buffer
/ court normalization). Then regenerate golden vectors (`scripts/export_demo_data.py` →
`export_demo/golden_vectors.json` → copy to `src/test/fixtures/`) and games
(`scripts/export_full_games.py` → `public/data/games/`), and re-run `npm test`.

**The two parity gates (run via `npm test`, vitest):**
- `src/test/parity.test.ts` — 250 golden vectors; feature delta ≤ **1e-6**, Q delta ≤ **1e-4**.
- `src/test/live-parity.test.ts` — 6 full games; Q delta ≤ **2e-3**, plus **exact** ball-handler and argmax
  match. If RED, do not commit/deploy — a regression is present.

**Load-bearing parity gotchas:** velocity features are intentionally **not clipped** to [0,1] (clipping
breaks Q); `phi_*` layers end on trailing ReLU, value/advantage/head layers end on bare Linear; pass
advantages are mean-centered **within the 4-pass group only**; PyTorch weights are `W[out,in]`, `y=W@x+b`.
Full spec: `export_demo/EXPORT_README.md`.

---

## 10. Open questions to verify firsthand (do not assume)

1. **Does `shot_clock` survive a clean re-derivation?** Its weak signal (AUC 0.54) is non-monotone
   (early-clock 18–24 s is *worst* at 40.5%, opposite of real transition shots) and 23.4% of shots are
   pinned at exactly 24.0 (missing conflated with fresh, `02_segment_possessions.py:335-336`). Re-derive
   from raw frames and re-check monotonicity. If it inverts to the expected pattern, it was a segmentation
   artifact ⇒ the "no pre-shot feature beats chance" conclusion strengthens. (`verdict_scripts/shotclock.py`
   has the current numbers.)
2. **Does re-segmentation actually recover signal (Step D success test)?** Treat distance-AUC → ~0.59 as the
   falsifiable gate. If it doesn't recover, corruption is deeper than direction+attribution.
3. **Receiver model usefulness (F6).** 99.94% recoverable is verified; but it models who DID receive
   (imitation), and teammate sorting depends on geometry F3 touches — confirm the sort is stable post-repair
   before shipping a receiver model.

---

## 11. Environment & gotchas

- **Repo:** `~/Documents/School/AI4030/RL Project/NBA_Shot_Selection`. **venv:** `./venv` (use
  `venv/bin/python`). **Best model:** `results_v9/pbrs_lr1e4/dueling_dqn_weights.pth`, config
  `config_v9_pbrs_lr1e4.yaml`.
- **Train:** `venv/bin/python training_script.py --config config.yaml --mode train --agent dueling`
  (`--agent dqn|dueling|bcq`). **Eval (legacy/circular):** `venv/bin/python evaluate_and_compare.py`.
  **Q-value demo:** `venv/bin/python demo.py`. **Live game viewer:** `app.py` (runs on :8001).
- **Data:** `processed_possessions.pkl` = 864 MB, 116,928 possessions / 673,756 decision points;
  loads in ~1 min and needs several GB RAM. Decision-point keys include `action` (0/1), `shot_made`,
  `distance_to_basket`, `is_three_point_zone`, `closest_defender_dist`, `shot_clock`, `game_id`,
  `ball_handler_player_id`, `teammate_player_ids`, `teammate_*`, `defender_*`. Raw SportVU (pre-segmentation,
  636 games) at `~/Downloads/NBA-Player-Movements/data/...`. Real PBP: `pbp_2015_16.csv` (94 MB).
- **Split gotcha:** `load_and_preprocess_dataset` does a **sorted-game_id last-20% split** (504/127). This is
  what `pbrs_lr1e4` was evaluated on and is **NOT** equal to `test_game_ids.json` — use the env split for any
  fair head-to-head.
- **macOS:** there is **no `timeout` binary**; do not wrap commands in `timeout`. Use `venv/bin/python`
  directly.
- **Loading the checkpoint:** the working pattern (see `verdict_scripts/rl_probe.py`) is
  `agent = DuelingDQNAgent(config, device); agent.load(path)`, then `agent.online_net(state_tensor)`.

---

## 12. Reproduction appendix — `verdict_scripts/`

Run each with `cd "<repo>" && venv/bin/python verdict_scripts/<name>`:

| Script | Proves |
|---|---|
| `verify_data.py` | Dataset distributions: 43.8% shots >30 ft, bimodal 38–50 ft spike, is_three 54.7%/67.7%, flat FG% by distance |
| `ceiling.py` | Game-level supervised ceiling: GBM AUC 0.561, single-feature AUCs ≈0.50, reward-proxy AUC 0.508 |
| `ceiling2.py` | Near-basket subset still has no signal (distance-AUC 0.497 at ≤15 ft) ⇒ R10 alone insufficient |
| `rl_probe.py` | The trained `pbrs_lr1e4` `Q[shoot]` is AUC 0.498 vs real makes; corr(Q, proxy)=0.45 |
| `pbp_signal.py` | Real play-by-play: distance→make AUC 0.588, clean FG% curve, only 0.5% of shots >30 ft |
| `shotclock.py` | `shot_clock` is the lone (suspect) signal; strip it and the model drops below base-rate |
| `receiver.py` | Pass receiver is 99.94% recoverable from the next decision point (F6 refinement) |
| `visual_inspect.py` | Renders possessions + the §5b numbers (shot locations, contest, pass-to-open) |
| `visual_shot_density.py` | `figures/v1_shot_density.png` — shot-count heatmap + processed-vs-real distance |
| `visual_model_behavior.py` | `figures/v3_model_behavior.png` — model contest avoidance (tautological) + pass-to-open at chance |

Figures in `verdict_scripts/figures/`: `v1_shot_density.png` (where shots are taken), `v2_possessions.png`
(reflected vs sane possessions — the half-court collapse), `v3_model_behavior.png` (model behavior).

**Memory:** the cross-session memory file `nba-data-is-the-ceiling.md` records this verdict so it is not
re-litigated. `MODEL_VERDICT.md` is the one-page summary.
