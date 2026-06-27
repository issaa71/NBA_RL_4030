# Track-3 Decision-Layer — Adversarial Verification & Honest Verdict

Scope: `decision_layer.py` (policy/eval) + `decision_ope.py` (OPE), results in
`results_beat2c/decision_layer_results.json` and `results_beat2c/decision_ope_results.json`.
All headline numbers below were re-derived from the data/model in-session and match the JSONs.

---

## 1. Circularity / leakage audit — VERDICT: CLEAN (with one documented minor leakage caveat)

**The v1 failure (scoring a policy with its own reward/value head) is avoided.**
- The OPE outcome model is `shot_probability_model_v2.pkl` = a `GradientBoostingClassifier`
  (`subsample=0.8, random_state=42`) trained ONLY on real `shot_made` outcomes over the 4
  features (`build_shot_model_v2.py` lines 47-75). It carries no policy and no RL value head.
- Both decision scripts only `pickle.load` the model (read-only) — never `fit`/`dump` it. Frozen confirmed.
- **The load-bearing claim (#2, shoot-branch) uses REAL realized outcomes** (`made * point_value`),
  not model predictions. The model supplies only the *selection mask* (which taken shots to count),
  so the *value* is model-independent. This is point-identified and honest.
- DM/FQE is correctly acknowledged as self-consistent (the EV-greedy target is *defined* by the
  same model) and demoted to a calibration cross-check (calib gap -0.018). WIS 1.235 / DR 1.218
  agree with the realized 1.208 — consistent, reported only as cross-checks. Honest.

**Minor leakage caveat — NOW RESOLVED 2026-06-26** (model refit on the sorted-tail game split; see
`HARDENING_FINDINGS.md` §B2 — every headline survives, make-model AUC 0.580→0.570, endorsed PPP
1.208→1.197, skill +0.061→+0.054 [.035,.074] still REAL). Original caveat kept for the record: the make-prob model was trained on a
*random* 80/20 split of ALL possessions (`build_shot_model_v2.py` line 63), whereas the decision
layer uses a *sorted-tail game* split. The model therefore saw ~80% of the decision-layer TEST
shots during its own training. This contaminates the *selection mask*, not the value. Severity is
low because (a) the value is real outcomes; (b) a GBC on 4 coarse features over ~100k shots cannot
memorize individual shot outcomes, only a smooth P(make) surface; (c) the rate-matched skill-vs-
trivial CI shares the same shots and partially controls for it. Net effect: endorsed-PPP
discrimination is *mildly in-sample-optimistic* vs a game-held-out shot model. Not circular.

## 2. Basketball sanity — PASSES STRONGLY

At the headline bar (47.5% shoot-rate), the endorsed set is the textbook analytics shot diet:
- **63.2% threes** (realized 41.6% 3P — elite, vs ~36% league) + **rim looks** (endorsed 2-pointers
  average **2.5 ft** from the rim, 57% FG).
- **Mid-range is killed**: only **10** endorsed 2-pointers beyond 15 ft.
- **Declined** shots are mid-range 2s (2.2% threes, mean 12.5 ft, realized PPP 0.854).

The realized-PPP gap is honest: skill is measured **rate-matched** vs the trivial "shoot the best
threes" rule (`is3>proxy`, top-|E| shots), giving **+0.0605, 95% CI [+0.042, +0.080]** (excludes 0).

## 3. Overclaim flags

- **OK:** every "beats NBA" number carries a game-bootstrap CI; the pass branch is Manski-bounded
  [0.573, 2.149], never a point estimate; the *total* policy value is explicitly NOT claimed to beat
  NBA (interval straddles the anchor). These are handled correctly.
- **FLAG (mild overclaim):** the "EV-greedy ... slightly edges the RL agents" / "the RL agents did
  not learn anything a transparent EV rule doesn't already capture" claim rests on EV-minus-RL point
  gaps of **+0.036 to +0.063 with NO paired-difference CI**. Each side has its own CI, but the
  head-to-head *difference* is not bootstrapped, and the edges are within the magnitude of the
  individual CIs — plausibly within noise. The defensible statement is "**comparable**"; "edges
  them" needs a paired CI. (Also note the EV side benefits from the mildly leaky shot model, so it
  is not a perfectly fair fight.)
- **FLAG (context):** the headline endorsed PPP (1.208) is actually *below* the unmatched
  "shoot-every-3" floor (1.235). EV-greedy only adds value at *matched* volume; the headline number
  alone vs the trivial floor looks unimpressive. The rate-matched skill (+0.06) is the load-bearing
  comparison and is positive — but the floor should be shown alongside the headline.

## 4. Honest verdict — what this actually establishes

The EV-greedy decision layer's verifiable result is **real and correctly bounded**: among shots that
were actually taken, the ones it endorses (good 3s + rim) realized **1.208 PPP vs NBA 1.023, gap
+0.185, game-bootstrap 95% CI [+0.166, +0.205]**, holdout-confirmed (+0.197 [+0.170, +0.225]), and it
beats a rate-matched trivial "best threes" rule by **+0.061 [+0.042, +0.080]**. It is basketball-sane
and is comparable to (marginally above, but without a paired CI) the retrained RL agents at matched
shoot-rates. **But this is a SHOOT-SELECTION claim only.** It substantially **repackages the verified
v2 shot-quality model** into a policy framing — selecting taken shots the model rates highly and
finding they scored more is, by construction, a restatement of the model's discrimination (AUC > 0.5).
The genuine *net-new* contributions over the Track-2 shot-quality result are narrow but real:
(a) the rate-matched skill over a trivial rule, (b) parity with the RL agents, and (c) the explicit
honesty boundary. The full pass-vs-shoot policy value is only **partially identified** (Manski
[0.573, 2.149], straddling the NBA anchor), so **no "the policy beats NBA" claim is supported** — and
the build correctly refrains from making one.
