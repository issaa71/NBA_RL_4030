# NBA Shot Selection — MODEL IMPROVEMENT HANDOFF

Written 2026-06-23 from a deep multi-agent pass (5 code deep-reads + 4 technique-research agents +
synthesis). **Next session is SOLELY about the model.** The ranked plan is in §1 below; this header is the
practical front-matter the plan assumes.

## Access & run (all confirmed reachable + runnable from the agent environment)
- Repo: `~/Documents/School/AI4030/RL Project/NBA_Shot_Selection` · venv: `venv/`
- **Train:** `venv/bin/python training_script.py --config config.yaml --mode train --agent dueling`
  (`--agent dqn|dueling|bcq`)
- **Eval:** `venv/bin/python evaluate_and_compare.py` · `demo.py` prints Q-values
- **Data:** `processed_possessions.pkl` (logged possessions) · raw 636 games at
  `~/Downloads/NBA-Player-Movements/data/2016.NBA.Raw.SportVU.Game.Logs`
- **Best model:** `results_v9/pbrs_lr1e4` · full experiment history: `results_v9/RESULTS_SUMMARY.md`
- **Key files:** `environment.py` (reward/PBRS/EPV) · `q_network.py` + `dueling_q_network.py` (per-entity
  Deep Sets arch) · `dqn_agent.py` / `dueling_dqn_agent.py` / `bcq_agent.py` + `replay_buffer.py` (algo) ·
  `02_segment_possessions.py` + `03_build_shot_model.py` (data pipeline) · `evaluate_and_compare.py` (eval)

## ⚠️ Parity contract with the deployed web demo (`~/Documents/nba-rl-sim`, branch `rebuild/game-viewer`)
The browser demo reproduces THIS model to ≤2e-3 (`src/test/live-parity.test.ts` + golden `parity.test.ts`).
- **Reward-only / training-loop / eval changes → parity-SAFE:** just retrain, re-export
  `model_weights.dueling.json` into `nba-rl-sim/public/data/`, re-run the 2 parity tests.
- **Feature-layout (the 78-D vector / OBS norm / sort order) or network-architecture changes →
  parity-COSTLY:** must re-derive the web engine (`features.ts`/`live.ts`/`network.ts`), regenerate golden
  vectors, re-export the games (`scripts/export_full_games.py`), and re-run `live-parity`. Coordinated change.
Each item in §1 is tagged **[parity-safe]** or **[parity-costly]** accordingly.

> Numbers/line-refs below are from the investigation pass — spot-check against the actual files before
> acting. The big-ticket findings (dead shot model, circular EPSA, ~40% reflected data, action-independent
> transitions) are worth re-confirming firsthand first, since they reframe the whole effort.

---

# NBA Shot Selection — Model Improvement Plan (Handoff)

## 0. Framing: two goals, and an evaluation that can't yet referee either

This session is dedicated to improving `results_v9/pbrs_lr1e4` (Dueling DQN, PBRS reward). Two distinct goals are tangled together in the prompt, and conflating them is the main way this session goes wrong:

**Goal A — interpretable value ("Q is all negative").** This is *not* a bug. PBRS uses Φ(s) = max-teammate-EPV (`environment.py:340-366`), so the learned Q ≈ ball-handler shot-EV − best-teammate-EV — a pass-vs-shoot **advantage**, negative whenever any teammate has a better look. By Ng & Harada policy-invariance, **shaping does not change the argmax decisions**, so everything done to "fix the negativity" is interpretability/display work that leaves the policy untouched. The field already has a name for this exact quantity — Cervone's **EPV-Added (EPVA)** — and publishes it centered at 0. The fix is mostly to *relabel and re-render*, not to retrain.

**Goal B — genuinely better decisions.** Distinct from A. The v9/v10 sweep (LR, gamma, net size, CQL, BCQ) is exhausted because it swept the *wrong family*: the code is an **online Double-DQN loop running on action-independent data** (a pass advances to the *logged* next decision point regardless of which teammate was chosen — `environment.py:218-244`), i.e. effectively a short-horizon offline/bandit problem. Real gains come from switching method class (one-step/IQL/AWR), grounding the reward in real outcomes, and fixing data corruption — not more sweeping.

**The validity caveat that referees both goals (read this twice).** The eval metric (EPSA) is **optimistic and largely circular**, per the eval analyst:
- The loaded stochastic shot model (`shot_probability_model.pkl`) is **dead code** — `self.shot_model.predict_proba` is never called; the shoot reward is the deterministic closed form `zone_fg% × pts × contest` (`environment.py:368-384`). The "stochastic outcomes" label is false.
- EPSA grades the agent with the **same EPV formula** that defines Φ(s), so it largely measures "did the net regress the EPV formula," not "do the recommended shots go in."
- Greedy rollout on logged possessions is **not OPE-sound**: counterfactual passes are scored on behavior-policy successor states, with no importance-sampling/DR/FQE correction → optimistic.
- Reported deltas are **within single-seed Monte-Carlo noise** (Dueling +0.177 vs DQN +0.123 on 500 eps; v9 cluster +0.232–+0.239 is statistically indistinguishable).

**Consequence:** until evaluation is fixed, no model change can be *credibly* declared an improvement. **The first real work of this session is evaluation, not modeling.** Every item below is measured against `results_v9/pbrs_lr1e4` on the *same* test possessions; "success" means a win on the *upgraded* eval (calibration + OPE + BC baseline), not on legacy EPSA.

A second structural caveat (data): ~40% of the dataset is **geometrically reflected garbage** from a broken offensive-direction inference (`02_segment_possessions.py:247-286`); 40.7% of shots are recorded at >38 ft and the dataset reads 67.7% three-point zone vs. real ~30%. This poisons distance, is_three, grid_zone, `zone_fg_pct`, Φ(s), the raw shoot reward, AND the GBM shot model simultaneously. It is the single largest source of signal corruption and is upstream of everything else.

---

## 1. Ranked improvements

Ranking blends expected impact, effort, parity cost, and *prerequisite* status (some items unlock honest measurement of all others). Each item is tagged **[parity-safe]** (reward/eval/training-loop only — no 78-D layout or exported-tensor change) or **[parity-costly]** (feature layout or exported head shape changes → re-derive `network.ts`, regen goldens, re-run `live-parity`).

### TIER 0 — Prerequisites (do before claiming any modeling win)

**R1. Add a real Behavior-Cloning baseline + a supervised EPV/shot-quality regressor.** *(eval/baseline)* **[parity-safe]**
- *What:* A trained classifier π_β(shoot/pass | state) and a VAEP/DeepHoops-style supervised "expected points" model (gradient-boosted trees or small MLP predicting P(terminal action) × point value). The current "Behavior" baseline (`evaluate_and_compare.py:83-100`) just *replays* logged actions through the proxy reward — it is **not** a learned policy.
- *Rationale:* The algorithm analyst notes the DQN is effectively regressing EV already; the eval analyst confirms no trained BC/EV baseline exists. Without these you cannot claim RL beats "imitate the players" or "predict shot value." This is the field-standard lower bound (VAEP, DeepHoops, ghosting).
- *Impact:* **High** (defines the bar every other item is judged against). *Effort:* **S/M**.
- *Experiment:* Train BC + EV regressor on train possessions; score all three (BC, EV-greedy, DQN) on test. Success = DQN beats both on the upgraded eval (R2/R3). **Likely-real risk:** the EV-greedy baseline may *match* the DQN — that is itself a publishable, honest finding.

**R2. Fix the evaluation: wire calibration + honest OPE (FQE), report seeds/CIs.** *(evaluation)* **[parity-safe]**
- *What:* (a) Add a **calibration curve** (predicted value vs realized points, binned) to `evaluate_and_compare.py`. (b) Add **Fitted-Q Evaluation** (most reliable policy-ranking OPE) plus weighted-IS/doubly-robust as a cross-check. (c) Run ≥5 seeds, report CIs.
- *Rationale:* Eval analyst: EPSA is circular and not OPE-sound; reported deltas are within noise. FQE is the field standard for offline policy ranking.
- *Impact:* **High** (turns "Q went up" into a defensible claim). *Effort:* **M**.
- *Experiment:* Compute FQE value + calibration for `pbrs_lr1e4` and every baseline/variant. Success criterion for *all* later items becomes "higher FQE value and/or better calibration with non-overlapping CIs vs `pbrs_lr1e4`."

**R3. Wire the loaded shot model into the shoot reward.** *(reward/value reframing)* **[parity-safe — reward-only, but mildly parity-sensitive: demo must mirror the same model call]**
- *What:* In `_compute_raw_shoot_reward` (`environment.py:379-384`), replace `zone_fg_pct` with `self.shot_model.predict_proba(features)` when the model is present.
- *Rationale:* The model is plumbed in (`__init__`) but never called; reward is a deterministic proxy. This makes both training reward and EPSA reflect calibrated make-probability instead of a circular zone-FG heuristic — directly attacks the eval-circularity in §0.
- *Impact:* **High** (de-circularizes the metric). *Effort:* **S**.
- *Caveat:* the GBM has leakage (R12) and is trained on corrupted geometry (R10) — fix those or it launders bad data into the reward. Sequence R10 → R12 → R3 if doing all three; R3 alone still beats the pure heuristic.
- *Experiment:* Retrain `pbrs_lr1e4` with model-based reward; compare on R2 eval. Success = better calibration vs the zone-FG version.

### TIER 1 — High-signal, parity-safe, cheap

**R4. Demo-side EPV reframe: render absolute points, recast Q as "edge vs best alternative."** *(reward/value reframing)* **[parity-safe — no retrain]**
- *What:* The agent already computes `raw_shoot_reward` (absolute shot points, ~0.8–1.3) and Φ(s) (best-teammate EPV). Show these per option in the demo; present advantage-Q as recommendation *strength* ("+0.07 pts vs best alternative"). Relabel as **EPV-Added**, centered at 0 (Cervone EPVA idiom).
- *Rationale:* The "all-negative" complaint is two-thirds a display problem (distributional/sports-value research). Argmax is untouched by PBRS, so this is pure interpretability.
- *Impact:* **High for the stated complaint**, zero modeling risk. *Effort:* **XS**.
- *Experiment:* No retrain; visual/qualitative check that values read as points. This is the single best move for Goal A.

**R5. Switch to one-step RL / expected-SARSA critic (drop the OOD bootstrap).** *(algorithm/model-class)* **[parity-safe — training-loop only]**
- *What:* Change the critic target from `max_a' Q(s',a')` (`dqn_agent.py:171-176`) to `Q(s', a'_logged)` (expected-SARSA backup over the *logged* next action), then extract the policy with one advantage-weighted step. No iterated Bellman backup.
- *Rationale:* Algorithm analyst + offline-RL research: this is an online DQN loop on action-independent, short-horizon (~5.7-step) data with a near-expert behavior policy. Trajectory "stitching" (the only thing iterating buys you) is worthless here; iterating only compounds bootstrap error ("iterative error exploitation," Brandfonbrener 2021). Q is already a PBRS advantage, so one improvement step is the natural fit.
- *Impact:* **High** (directly targets the diagnosed ceiling; orthogonal to the exhausted sweep). *Effort:* **S/M** (~1–2 days). Same net, same reward.
- *Experiment:* Train one-step variant; compare FQE + calibration vs `pbrs_lr1e4`. Success = ≥ DQN FQE value at lower variance / better stability.

**R6. AWR/AWAC policy head on top of R5.** *(algorithm/model-class)* **[parity-safe — training-loop only]**
- *What:* Replace hard argmax extraction with advantage-weighted cross-entropy: weight each logged (s,a) by `exp((Q−V)/λ)`. Outputs a *probabilistic* shoot/pass policy.
- *Rationale:* Natural policy-extraction layer for one-step/IQL; weights come from the advantage already computed. Probabilistic output is also better for the demo (show action probabilities) and pairs with the EPVA reframe.
- *Impact:* **Med/High** (better-calibrated decisions; demo-friendly). *Effort:* **S**. Composes with R5.
- *Experiment:* Tune λ; compare FQE/calibration vs R5 and `pbrs_lr1e4`.

**R7. Include the ball-handler in Φ to kill the systematic anti-shoot bias.** *(reward/value reframing)* **[parity-safe — reward-only, PBRS-invariant]**
- *What:* In `_compute_epv` (`environment.py:356-366`), compute `bh_epv` via `_compute_raw_shoot_reward` and return `max(bh_epv, max(teammate_epvs))`.
- *Rationale:* Reward analyst weakness #2: Φ currently excludes the ball-handler, so SHOOT advantage = bh − best_teammate while PASS uses the same Φ — an asymmetry that systematically penalizes shooting and produces the pervasive negative Q. Including the BH makes shoot-advantage ≤ 0 only when a teammate is *strictly* better.
- *Impact:* **Med** (improves interpretability *and* removes a real policy bias; PBRS-invariance means optimal policy is theoretically unchanged, but the value surface and learning dynamics improve). *Effort:* **S**.
- *Experiment:* Retrain; check shoot-rate and FQE/calibration vs `pbrs_lr1e4`.

**R8. Feed teammate summary into V(s) (dueling expressiveness bug).** *(architecture)* **[parity-safe — internal, output shape unchanged]**
- *What:* In `dueling_q_network.py`, pool the four `tm_phi` (mean+max) and concat into the `value_stream` input (currently `V(s)` sees only `[ctx, def_pooled]`, line 130).
- *Rationale:* Architecture analyst weakness #2/#3: V(s) is **blind to teammates**, yet PBRS Φ(s)=max-teammate-EPV is *exactly* about teammate quality. With pass advantages mean-centered, "all teammates great" vs "all bad" must live in V(s) — which currently cannot see it. This is a genuine expressiveness bug, not a guess.
- *Impact:* **Med** (real bug, directly aligned with the reward). *Effort:* **S**. Internal-only.
- *Experiment:* Retrain dueling variant; compare FQE/calibration. Reasonably likely-real (mechanistically grounded), though magnitude uncertain.

**R9. Add defender max-pool branch + wire up the ignored capacity/regularization knobs.** *(architecture)* **[R9a max-pool: mildly parity-costly (head input widths change); R9b knobs/LayerNorm: parity-safe]**
- *What:* (a) Concat mean+max over `phi_defender` outputs (`q_network.py:139`) to capture "the single closest defender" for shot contest. (b) Actually consume the **ignored** `hidden_layers`/`dropout_rate` config args (accepted but never wired — `q_network.py:50-51, 87-100`), and add LayerNorm after each phi.
- *Rationale:* Architecture analyst weakness #1/#4 + a critical finding: the "net size" sweep **almost certainly did nothing** because width is hard-coded and the config knobs are dead — which *re-opens* the supposedly-exhausted size axis. Max-pool gives the contest-relevant nearest-defender signal mean-pool destroys.
- *Impact:* **Med** (max-pool: targeted; knobs: may unlock a falsely-"exhausted" axis + offline-RL regularization). *Effort:* **S**.
- *Experiment:* Confirm with the user whether the v9 size sweep edited the file or only the config (if only config, the sweep was a no-op). Re-run a small width/dropout sweep *with knobs actually wired*; compare on R2 eval.

### TIER 2 — Higher-effort modeling bets (parity-costly or research-grade)

**R10. Fix the offensive-direction data bug + re-segment.** *(features/data)* **[parity-costly — changes feature *values* (not layout); requires re-segment + full retrain + demo re-export of normalization]**
- *What:* Replace the single-moment heuristic in `determine_offensive_direction` (`02_segment_possessions.py:247-286`, esp. 279-284) with a **majority vote over many made-shot shooter positions** (or per-possession mean offensive x). Add a hard validation gate: assert <5% of shots fall beyond 30 ft before saving the pkl.
- *Rationale:* Data analyst's headline finding — ~40% of the dataset is mirror-reflected garbage; 40.7% of shots >38 ft; 67.7% three-zone vs real ~30%. Poisons distance/is_three/grid_zone/`zone_fg_pct` → Φ(s), shoot reward, AND the GBM. The largest single source of signal corruption.
- *Impact:* **Potentially highest of all** (cleans ~40% of training signal), but **uncertain** because the model may have partially adapted to the corrupted distribution and the metric is currently too weak to detect the gain (do R2 first). *Effort:* **L** (re-segment whole pipeline + retrain everything).
- *Experiment:* Re-segment with the fix + validation gate; retrain `pbrs_lr1e4`; compare on R2 eval. Success = better calibration against realized FG% and higher FQE. **Note:** breaks parity (feature values shift), so coordinate a full re-export. Highest *latent* value but highest cost and must be measured carefully.

**R11. Distributional value head (QR-DQN).** *(architecture / model-class)* **[parity-costly — exported head shape 5 → 5×N_quantiles; demo can still serve the mean]**
- *What:* Replace each head's `Linear(...→1)` (`dueling_q_network.py:73-90`) with `Linear(...→N_quantiles)`; train with quantile-Huber; select actions on the mean. QR-DQN (not C51 — no fixed support needed for a shifting PBRS-advantage range).
- *Rationale:* Distributional/calibration research: shot outcomes are high-variance Bernoulli; a scalar can't represent risk. QR-DQN is an axis *orthogonal* to the exhausted LR/gamma/net/CQL/BCQ sweep, gives free aleatoric uncertainty bands for the demo, and the distributional target often improves the mean estimate. Architecture analyst flags the scalar head (weakness #6) independently.
- *Impact:* **Med** (modest accuracy bump + genuine uncertainty bands; strong demo story). *Effort:* **M**. Parity-costly but inference stays cheap.
- *Experiment:* Train QR-DQN variant; compare FQE/calibration + show reliability of quantile bands vs realized outcomes.

**R12. Fix the GBM shot-model leakage.** *(features/data)* **[parity-safe — code-only, no re-segment]**
- *What:* In `03_build_shot_model.py:63-65`, replace the random `train_test_split` with the same **game-level** split used for RL (`environment.py:542-571`).
- *Rationale:* Data analyst leakage finding: the reward oracle currently trains on test-game shots, so any reward using it (esp. R3) is contaminated and its AUC is optimistic.
- *Impact:* **Med** (prerequisite for trusting R3; low standalone). *Effort:* **S**.
- *Experiment:* Retrain GBM on game-level split; verify AUC drop (honesty), then use in R3.

**R13. Set-Transformer / cross-attention pool over players + warm-started player embeddings.** *(architecture / representation)* **[parity-costly — encoder forward changes; 78-D input preserved, but demo must re-implement attention]**
- *What:* (a) Replace defender mean-pool with a PMA/attention block and add one round of teammate↔defender cross-attention before the pass head (`dueling_q_network.py:123, 136-146`). (b) Warm-start the 8-D player embedding table (`q_network.py:65`) from NBA2Vec-style pretraining instead of learning from scratch through the Q-loss.
- *Rationale:* Representation research: the single biggest representational ceiling is **no inter-entity interaction** (mean-pool can't express "this teammate's defender is the one helping"). baller2vec shows transformer-over-entities beats a comparable GNN on this exact SportVU data class. Warm-started embeddings fix the rare-player cold-start. Both preserve the 78-D input.
- *Impact:* **Med/High upside** but **speculative** — highest representational ceiling, but easiest to overfit on a finite logged set (offline-RL overfitting caveat), and the metric must be fixed first to detect a real gain. *Effort:* **M/L**. Parity-costly (demo re-implements attention).
- *Experiment:* Train attention encoder (+/− warm embeddings as an ablation); compare FQE/calibration; watch for overfitting (train vs test gap). Prefer Set-Transformer over GNN per baller2vec.

### TIER 3 — Smaller fixes / hygiene (do opportunistically)

**R14. [parity-safe]** Calibrate/unify the EPV proxy: unify 3-pt logic (teammates use `>=22.0` hard cut, shooter uses `is_three_point_zone` — `environment.py:362` vs `380`); unify the contest curve (shooter `closest_def/6` vs teammate `openness/6`); fix the **0.0-openness fallback** that silently zeros a teammate's EPV (`environment.py:357,363`); clip `fg_pct`→[0,1] and EV→[0,3]; add reward clipping. *Reward analyst items C/D. Effort S.* Mostly subsumed by R3 if the shot model replaces the proxy.

**R15. [parity-safe]** Make turnover action-aware: the −1−Φ(s) turnover charge fires *before the action* (`environment.py:206-209`) regardless of shoot/pass, injecting action-independent noise the agent can't avoid. Gate it to the pass branch (or model as stochastic outcome). *Reward analyst weakness #4. Effort S.* Validate it doesn't destabilize training.

**R16. [parity-safe]** Symmetric head depth: `pass_head` is 3 layers, `shoot_advantage` is 2 (`dueling_q_network.py:75-78` vs `82-86`) — arbitrary capacity asymmetry on the exact shoot/pass tradeoff the project hinges on. Equalize. *Architecture weakness #7. Effort XS.*

**R17. [parity-safe]** Distinguish missing shot-clock from 24.0 (`02_segment_possessions.py:335-336`; 16.4% of points are exactly 24.0, conflating "fresh" with "missing"); add a nonlinear "≤4s heave" term. *Data analyst §6. Effort S (re-segment for the flag).*

**R18. [parity-costly]** v11 appended feature block (indices 78+): score differential, time remaining, quarter — append at the tail so existing indices stay byte-compatible and the demo can ignore them. *Data analyst §7.3. Effort M.* Only if Tier 0–1 plateau.

**Explicitly rejected (do not spend the session here):** Decision Transformer (no trajectory structure at ~5.7 steps + heavy parity cost); **more CQL>0 / BCQ** (mechanistically doomed — both penalize the rare *terminal* shoot action that PBRS already centers negative: CQL crushes terminal shoot-Q, BCQ's BC mask is blind to player-IDs and excludes the rare shoot); **another LR/gamma/episode sweep** (300K eps gave no gain over 100K; gamma 0.90–0.99 indistinguishable; the size axis is the only one worth re-touching and only because R9 shows it was never actually swept).

---

## 2. Grouping by category

- **Reward / value reframing:** R3 (wire shot model), R4 (EPV display reframe), R7 (BH in Φ), R14 (calibrate proxy), R15 (turnover).
- **Algorithm / model-class:** R5 (one-step/SARSA critic), R6 (AWR/AWAC head). [Distributional R11 straddles algorithm+architecture.]
- **Architecture:** R8 (teammate→V), R9 (max-pool + wire knobs), R11 (QR-DQN head), R13 (attention + embeddings), R16 (head symmetry).
- **Features / data:** R10 (direction bug), R12 (GBM split), R17 (shot-clock missing flag), R18 (appended context features).
- **Evaluation:** R1 (BC + EV baselines), R2 (calibration + FQE + seeds).

---

## 3. Recommended sequence

The governing principle: **cheap, high-signal, parity-safe wins first; fix the referee before trusting any score; defer parity-costly and speculative bets until the eval can detect their effect.**

1. **R2 then R1 (evaluation + baselines) — FIRST, non-negotiable.** Build calibration + FQE + seeds/CIs, then the trained BC and EV-regressor baselines. Until this exists, *no* modeling change can be honestly called an improvement, and the EV-greedy baseline may reveal the RL machinery adds little. (Must-add per the brief.)
2. **R4 (EPV display reframe).** Solves Goal A immediately, zero retrain, zero risk. Ship it.
3. **R7 + R14 (Φ/proxy reward hygiene), then R12 → R3 (de-circularize the metric).** All parity-safe reward work; R12 before R3 so the shot model isn't leaky. Now EPSA stops grading the agent against its own formula.
4. **R5 → R6 (one-step / AWR).** The primary *genuine-improvement* bet, now measurable on the fixed eval. Parity-safe, targets the diagnosed ceiling, orthogonal to the dead sweep.
5. **R8, R9, R16 (cheap architecture fixes).** Real bugs (V-blindness, dead knobs, asymmetric heads), internal/near-parity-safe. R9 also tells you whether the "exhausted" size sweep ever ran.
6. **R10 (data direction fix).** Highest latent value but expensive and parity-costly; do it once the eval (step 1) can actually detect the gain and after the cheap wins are banked. Pair with R17.
7. **R11 (QR-DQN) and/or R13 (attention + embeddings).** The two "new model class / new representation" bets, both parity-costly and somewhat speculative — attempt only after the above, judged strictly on FQE/calibration with overfitting watch.
8. **R18** only if Tier 0–1 plateau and you need new signal.

**Must-add, called out explicitly:** the **behavior-cloning baseline (R1)** and **honest off-policy evaluation (R2, FQE + calibration + CIs)** are prerequisites, not options. They are the difference between "the number went up" and "the policy is better."

---

## 4. Risks / things not to break

- **Parity contract.** The web demo reproduces this exact model. Reward-only / training-loop / eval changes are cheap (R3–R8, R12, R14–R17). Anything changing the 78-D feature *layout* or the exported tensor *shape* (R10 feature values, R11 head shape, R13 encoder, R18 appended features) requires a coordinated re-export: re-derive `network.ts`, regenerate goldens, re-run `live-parity`. Never ship these silently.
- **PBRS policy-invariance is a feature — don't "fix" it into a different policy by accident.** R4/R7 must preserve shaping invariance (R7 changes Φ, which *is* allowed, but verify shoot-rate/argmax shifts are intended, not a scale artifact). Report Q under the unshaped reward; don't alter the learning signal while claiming a display change.
- **Don't let corrupted data launder into the reward.** R3 (model-based reward) on top of unfixed R10/R12 just makes the circularity prettier. Sequence R12 → R3, and ideally R10 → R3, or clearly caveat.
- **Don't trust legacy EPSA for any decision after R2 exists.** Single-seed EPSA deltas are within noise; the v9 cluster (+0.232–0.239) is statistically one number. Re-evaluate `pbrs_lr1e4` itself under the new eval to set the true baseline before comparing variants.
- **Offline-RL overfitting.** Capacity increases (R11, R13) overfit a finite logged set fast — watch the train/test calibration gap, keep the existing implicit regularization (small batches, tight target sync), and treat a widening gap as failure even if EPSA rises.
- **Confirm the "net size sweep" actually ran (R9).** If the v9 size sweep edited only the config (where `hidden_layers`/`dropout_rate` are dead), it was a no-op and "size is exhausted" is false — verify with the user before concluding the architecture axis is closed.
- **CQL/BCQ are mechanistically doomed here — resist re-running them.** Both penalize the rare terminal shoot action PBRS already centers negative; "try harder tuning" will not save them.
- **Turnover gating (R15) and BH-in-Φ (R7) change reward dynamics** — re-check training stability (the pre-PBRS reward family was *bistable*, collapsing to all-shoot/all-pass); regressions there are the canonical failure mode.
---

## 5. Question everything — assumptions on the table (don't get boxed in)

The ranked plan above is evidence-driven, but it largely improves *within the current paradigm*. Treat
none of the following as fixed. Next session should OPEN with a wide, divergent brainstorm (favor breadth
and unconventional ideas — fan out many independent angles, even "weird" ones), use the §1 findings as
inputs, and only THEN converge. Layered from most fundamental to narrowest:

**Problem framing (most fundamental — challenge first):**
- Is **RL the right tool at all?** The transitions are action-independent (a pass advances to the *logged*
  next decision regardless of choice), so this may not be a sequential-decision problem. Alternatives:
  supervised expected-value regression, imitation/behavior cloning, a **contextual bandit**, game-theoretic
  / optimization framing, generative trajectory models, or a hybrid. RL might be the wrong frame entirely.
- Is the **question** right? "Shoot or pass to 1 of 4 teammates" is one framing. Others: continuous action
  (where/when to shoot, pass target as a point), include drive/dribble/off-ball movement, model the whole
  possession, or pick a different decision unit than "ball-handler decision points."
- Is the **objective** right? Expected points / EPV is assumed. Could be win-probability, points-above-
  expectation, risk-adjusted value, *agreement-with-or-improvement-over actual players*, or multi-objective.
- Is the **artifact** a policy at all? The most valuable output might be an interpretable shot-quality /
  decision-value model (a "good-shot detector"), not a recommender that tells players what to do.

**Data:**
- 2015-16 SportVU + this segmentation + the 78 hand-built features are assumptions. Consider raw tracking,
  learned representations, more seasons/teams, or replacing the corrupted segmentation pipeline outright.
- The training targets are assumed (the dead shot model, the proxy reward, what counts as a "good" outcome).

**Method / representation:**
- The PBRS/EPV reward, the Deep Sets architecture, offline-only learning (vs a learned simulator / self-play),
  the discrete 5-action head — all swappable.

**Evaluation (define this FIRST — it determines what "better" means):**
- What is the ground-truth objective and how is it measured? Until that's pinned down (real shot outcomes?
  expert agreement? win contribution?), no approach — current or radical — can be judged. This is the one
  thing to settle before committing to any direction.

**Mandate:** no sacred cows. It is a legitimate outcome of next session to conclude the current RL/PBRS
approach should be replaced, reframed, or scrapped — if a simpler or different approach measures better (or
is more honestly evaluable). Brainstorm broadly before ranking.
