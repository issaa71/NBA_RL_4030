# NBA Shot Selection — from a broken RL agent to a verified result

**One-paragraph version.** This started as a reinforcement-learning project: train an agent to
choose *shoot vs. pass* on real NBA tracking data to maximize expected points. The agent looked
great — "EPSA +0.246." Then a forensic audit found two things wrong: the success metric was
**circular** (the agent was graded on the very reward it was trained to maximize), and the
underlying possession data was **corrupted**. Scored honestly on real shot outcomes, the celebrated
agents *anti-selected* — they endorsed worse shots than they passed up. The project then did the
hard part: **repaired the data substrate, replaced the circular reward with one grounded in real
outcomes, and retrained.** The result is honest and real: the regrounded agents now **out-select NBA
shot decisions by +0.19 to +0.32 points-per-shot** on held-out games (a clean flip from the prior
anti-selection), with a **modest but statistically significant learned edge** over a strong trivial
heuristic in the best variants. Along the way it also produced a standalone, verified **supervised
shot-quality model (AUC 0.672 tracking-only / 0.733 with play-by-play)**. The headline is not "RL
crushes the NBA" — it's *"a flawed result, audited, repaired, and turned into a verified one."*

---

## 1. Origin — the RL shot-selection agent

The environment models each possession as a sequence of decision points; at each, the agent picks
SHOOT or PASS-to-a-teammate to maximize expected points, over an 78-D state (player positions,
velocities, defender geometry, shot clock, pass lanes, player-identity embeddings). Agents
(DQN / Dueling-DQN / BCQ, with PBRS reward shaping) were trained and reported strong "EPSA"
(Expected Points per Shot Attempt) scores — the flagship Dueling agent at **+0.246**.

## 2. The audit (Beat 1) — the result didn't survive scrutiny

Two independent flaws:

- **The metric was circular.** "EPSA" was the cumulative PBRS-shaped *reward* of a rollout, built
  from the same `zone_fg × points × contest` formula the agent trains on. It never touched a real
  outcome — it graded the agent on its own loss. Replaced with an **outcome-grounded** evaluation
  (log-loss / Brier / ECE / AUC on real `shot_made`, with game-level bootstrap CIs).
- **The agents anti-selected on real outcomes.** Re-scoring all **37** trained configs under a
  proper *policy* metric (realized points-per-shot on the shots each agent would TAKE vs. the NBA
  behavior baseline): the EPSA "winners" (the `pbrs_*` family) endorsed shots realizing **−0.06 to
  −0.10 PPP below** average — they systematically shot the *worse* looks and passed up the better
  ones. The few configs that appeared to out-select were just exploiting the **3-point value
  multiplier** on a corrupted `is_three` flag, beaten by a one-line "shoot the best threes" rule.
- **The substrate was corrupt.** Even trivial geometric selectors were anti-informative, "3-point
  attempts" were logged at 40 ft and made at 44%, and the 3PA share was an impossible 56% — the
  possession features (distance, zone, is-three) were broken.

**Verdict:** no genuine shot-selection skill existed in the original sweep, and no RL result on that
data could be trusted. Full record: `BEAT1_FINDINGS.md`.

## 3. The repair + honest retrain (Beat 2)

- **Data (2A/2B).** Root cause: distance was measured to the wrong basket (offensive direction
  mis-inferred), and the "shot" was sampled at the wrong frame. The fix (`02_segment_locate.py`,
  chosen over two alternatives in a 3-way bake-off as the only **leak-free** option) re-derives the
  true **release frame** and measures distance to the nearer basket — direction-free. Regenerating
  all 636 games passes a **basketball-sanity gate** (`validate_resegment.py`): shots beyond 30 ft
  4.5%, 3PA share 30%, FG% monotone with distance (rim 0.57 → arc 0.38), and 100% agreement with
  play-by-play on makes. The features now *look like real basketball* on a court plot.
- **Reward (2C).** Replaced the circular EPV proxy with **real points** at the logged shot
  (`shot_made × (3 if three else 2)`) minus a constant selectivity bar; passing is bootstrap-only
  (no teammate-EPV proxy → no circularity). Retrained 6 configs on the clean data.
- **Result (2D/2E).** On held-out games (19,944 shots, NBA PPP 1.0226):

  | config | shoot% | gap vs NBA (holdout) | skill vs "shoot best 3s" |
  |---|---|---|---|
  | `dueling_sb110` | 13% | **+0.324** | **+0.094** [.027,.160] ✓ |
  | `dqn_outcome` | 22% | **+0.251** | **+0.061** [.017,.104] ✓ |
  | `dueling_outcome` | 26% | **+0.247** | **+0.060** [.020,.099] ✓ |
  | `dueling_model` | 39% | **+0.206** | **+0.028** [.007,.048] ✓ |
  | `dueling_sb090` | 37% | **+0.188** | +0.004 (~tie) |
  | `bcq_outcome` | 100% | +0.000 | collapsed (always-shoot) |

  **All five non-degenerate configs out-select NBA behavior** (a clean flip from −0.09). Most of the
  gain is the 3-point-value effect a trivial rule also captures; but a **genuine learned edge beyond
  that heuristic is statistically significant in 4 of 5** (+0.03–0.09 PPP; only `sb090` ties). The two
  plain outcome agents earned their significant edge once trained to the full 100K — a non-converged
  checkpoint had understated it. Full record: `BEAT2_FINDINGS.md`, figure `beat2_verdict.png`.

## 4. The other deliverable — a verified supervised shot-quality model

Independently of the RL, the repaired tracking data supports a calibrated per-shot make-probability
model: **AUC 0.672 tracking-only (no play-by-play text, deployable) / 0.733 with PBP distance &
shot-type**, log-loss 0.63/0.59, ECE < 0.013. Leakage-controlled (shuffled-label → ~0.50), split-
robust, and at the top of the realistic NBA shot-quality band (literature ~0.65–0.75). Card:
`MODEL_CARD.md`.

## 5. Honest scope (what this is *not*)

- The policy result is **one-sided**: offline data has no counterfactual for the pass the agent
  would have thrown, so it verifies shot **selection**, not pass value or which teammate.
- The logged behavior policy is **near-degenerate** (every non-terminal action is pass-to-teammate-1),
  which caps what offline RL can learn and explains the BCQ collapse.
- The learned edge over a simple "shoot the best threes" heuristic is **modest** and config-dependent.
- Not pushed, not deployed; results on the 2015-16 season. The skill edge is now **5-fold
  cross-validated** (boundary-robust: out-selects NBA in 25/25 config-folds, beats the trivial
  heuristic in 20/25 and is never worse), and the Track-3 decision-layer leak is fixed — see
  `HARDENING_FINDINGS.md`.

## 6. Reproduce

```
# audit
venv/bin/python beat1_rescore.py
# repair + gate
venv/bin/python 02_segment_locate.py --out processed_possessions_v2.pkl   # (sharded for speed)
venv/bin/python validate_resegment.py --pkl processed_possessions_v2.pkl --label full
# retrain + eval
venv/bin/python run_beat2c.py
venv/bin/python beat2d_rescore.py
venv/bin/python beat2d_skill_ci.py results_beat2c/<cfg>/<weights>.pth ...
venv/bin/python beat2_figure.py
```

Commit trail on `outcome-grounded-eval`: Beat 1 `f7f7799` → 2A/B `a76e801` → 2C `bc157ee` →
2D `d995dbd` → 2E `789d641`.
