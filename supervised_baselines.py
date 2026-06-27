"""
supervised_baselines.py  —  STEP B: honest supervised baselines

Grades supervised models on the SAME outcome-grounded metric as Step A (held-out 127-game
split, real shot_made, game-level bootstrap CIs). Three parts:

  (i)  Calibrated shot-quality model: P(make | pre-shot state).
       - 9-feature GBM/logistic, a reflection-invariant subset, AND the load-bearing
         shot_clock-ablation row (drop shot_clock -> does anything survive?).
       - Compared head-to-head vs base_rate and vs pbrs_lr1e4. Decision rule (handoff §6):
         a model "beats" pbrs_lr1e4 only if logloss AND Brier improve with the paired
         game-level bootstrap CI excluding 0.
  (ii) Binary shoot-vs-continue behavior cloning (the only real action label). Reported as
       PR-AUC on the MINORITY shoot class (not accuracy; all-continue scores ~85%). Descriptive.
  (iii) Receiver-prediction model (F6, 99.94% recoverable): top-1 accuracy vs 36.4% majority.
        Descriptive ("who DID receive"), not "who should."

Part (i) reuses eval_cache/shot_table.npz (written by evaluate_outcomes.py) so it does NOT
reload the 864 MB pickle. Parts (ii)/(iii) need every decision point, so they load the pickle.

Run:  venv/bin/python supervised_baselines.py     (run evaluate_outcomes.py first)
"""
import os, sys, json
import numpy as np

REPO = "/Users/issaahmed/Documents/School/AI4030/RL Project/NBA_Shot_Selection"
os.chdir(REPO); sys.path.insert(0, REPO)

from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import average_precision_score, roc_auc_score, accuracy_score

import evaluate_outcomes as E
from evaluate_outcomes import FEATS, EPS, FIG_DIR, evaluate_predictors


# --------------------------------------------------------------- (i) shot-quality model
def part_i_shot_quality():
    print("\n" + "#" * 92)
    print("# STEP B (i) — Calibrated shot-quality model: P(make | pre-shot state)")
    print("#" * 92)
    cache = E.load_cache()
    tr, te = cache["train"], cache["test"]
    feats = cache["feats"]
    Xtr, ytr = tr["X"], tr["y"]
    Xte, yte = te["X"], te["y"]
    gidte = te["gid"]

    sc = feats.index("shot_clock")
    # reflection-invariant subset (defender/teammate-relative, no absolute position/distance,
    # no shot_clock) — matches verdict_scripts/shotclock.py INV
    inv_names = ['closest_defender_dist', 'num_defenders_within_6ft', 'help_defender_dist',
                 'best_teammate_openness', 'ball_handler_zone_fg_pct']
    inv = [feats.index(n) for n in inv_names]
    no_sc = [i for i in range(len(feats)) if i != sc]  # 9 feats minus shot_clock

    base = float(ytr.mean())
    entries = {"base_rate": np.full(len(yte), base, dtype=float)}

    # pbrs_lr1e4 (Platt-scaled Q[shoot]) — same construction as Step A, the model to beat
    platt = LogisticRegression(max_iter=1000).fit(tr["qshoot"].reshape(-1, 1), ytr)
    entries["pbrs_lr1e4"] = platt.predict_proba(te["qshoot"].reshape(-1, 1))[:, 1]

    # logistic-on-distance reference
    di = feats.index("distance_to_basket")
    lrd = LogisticRegression(max_iter=1000).fit(Xtr[:, [di]], ytr)
    entries["logistic_distance"] = lrd.predict_proba(Xte[:, [di]])[:, 1]

    def calibrated_gbm(cols, name):
        clf = GradientBoostingClassifier(n_estimators=100, max_depth=3, learning_rate=0.1,
                                         random_state=42, subsample=0.8)
        cal = CalibratedClassifierCV(estimator=clf, method="sigmoid", cv=3)
        cal.fit(Xtr[:, cols], ytr)
        entries[name] = cal.predict_proba(Xte[:, cols])[:, 1]

    def logistic(cols, name):
        lr = LogisticRegression(max_iter=2000).fit(Xtr[:, cols], ytr)
        entries[name] = lr.predict_proba(Xte[:, cols])[:, 1]

    calibrated_gbm(list(range(len(feats))), "GBM_9feat_calib")
    logistic(list(range(len(feats))), "logistic_9feat")
    calibrated_gbm(no_sc, "GBM_9feat_NO_shotclock")      # the ablation row
    logistic([sc], "logistic_shotclock_only")
    logistic(inv, "logistic_invariant_noSC")

    out_png = os.path.join(FIG_DIR, "stepB_shotquality_reliability.png")
    results = evaluate_predictors(entries, yte, gidte, out_png,
                                  "STEP B (i) — Supervised shot-quality vs pbrs_lr1e4 & base-rate",
                                  ref_keys=("base_rate", "pbrs_lr1e4"))

    # explicit decision-rule readout: does ANY model beat pbrs on BOTH logloss AND brier (CI excl 0)?
    print("\n--- DECISION RULE (beats pbrs_lr1e4 iff logloss AND brier improve, paired CI excludes 0) ---")
    pj = results["paired"].get("pbrs_lr1e4", {})
    for nm, mk in pj.items():
        ll, br = mk["logloss"], mk["brier"]
        beats = (ll["verdict"] == "BETTER") and (br["verdict"] == "BETTER")
        print(f"  {nm:<26s} logloss {ll['verdict']:>6s} | brier {br['verdict']:>6s}  ->  "
              f"{'BEATS pbrs' if beats else 'does NOT beat pbrs'}")
    with open(os.path.join(REPO, "eval_cache", "stepB_shotquality_results.json"), "w") as f:
        json.dump(results, f, indent=2)
    return results


# --------------------------------------------------------------- pickle-backed parts
def _load_pickle_decision_points():
    import pickle
    from collections import defaultdict
    print("\nloading processed_possessions.pkl for parts (ii)/(iii) ...", flush=True)
    with open(os.path.join(REPO, "processed_possessions.pkl"), "rb") as f:
        poss = pickle.load(f)
    games = defaultdict(list)
    for p in poss:
        games[p[0].get("game_id", "unknown")].append(p)
    gids = sorted(games.keys())
    split = int(len(gids) * 0.8)
    train_g = set(gids[:split])
    print(f"  possessions={len(poss)}  games={len(gids)}  train_games={len(train_g)}", flush=True)
    return poss, games, gids, train_g


def part_ii_shoot_vs_continue(games, gids, train_g):
    print("\n" + "#" * 92)
    print("# STEP B (ii) — Binary shoot-vs-continue behavior cloning (PR-AUC on minority shoot class)")
    print("#" * 92)

    def collect(gset):
        X, y = [], []
        for gid in gset:
            for p in games[gid]:
                for dp in p:
                    a = dp.get("action")
                    if a not in (0, 1):
                        continue
                    X.append([float(dp.get(f, 0.0) or 0.0) for f in FEATS])
                    y.append(1 if a == 0 else 0)   # positive class = SHOOT (minority)
        return np.array(X, dtype=np.float32), np.array(y, dtype=np.int32)

    Xtr, ytr = collect(train_g)
    Xte, yte = collect([g for g in gids if g not in train_g])
    shoot_rate = float(yte.mean())
    print(f"  train dp={len(ytr)}  test dp={len(yte)}  test shoot-rate(base PR)={shoot_rate*100:.1f}%  "
          f"all-continue accuracy={(1-shoot_rate)*100:.1f}%")

    gbm = GradientBoostingClassifier(n_estimators=120, max_depth=3, learning_rate=0.1,
                                     random_state=42, subsample=0.8).fit(Xtr, ytr)
    p_shoot = gbm.predict_proba(Xte)[:, 1]
    lr = LogisticRegression(max_iter=2000).fit(Xtr, ytr)
    p_shoot_lr = lr.predict_proba(Xte)[:, 1]

    for name, p in [("GBM", p_shoot), ("logistic", p_shoot_lr)]:
        ap = average_precision_score(yte, p)
        auc = roc_auc_score(yte, p)
        lift = ap / shoot_rate
        print(f"  {name:<10s} PR-AUC(shoot)={ap:.4f}  (baseline {shoot_rate:.4f}, lift {lift:.2f}x)  "
              f"ROC-AUC={auc:.4f}")
    # feature importances (which states the player shoots from — descriptive)
    print("  GBM top features (predicting SHOOT):")
    for f, imp in sorted(zip(FEATS, gbm.feature_importances_), key=lambda x: -x[1])[:5]:
        print(f"    {f:<26s} {imp:.4f}")
    return {"test_shoot_rate": shoot_rate, "n_train_dp": int(len(ytr)), "n_test_dp": int(len(yte)),
            "GBM_prauc": float(average_precision_score(yte, p_shoot)),
            "GBM_rocauc": float(roc_auc_score(yte, p_shoot)),
            "logistic_prauc": float(average_precision_score(yte, p_shoot_lr)),
            "logistic_rocauc": float(roc_auc_score(yte, p_shoot_lr))}


def part_iii_receiver(games, gids, train_g):
    print("\n" + "#" * 92)
    print("# STEP B (iii) — Receiver-prediction model (descriptive; top-1 vs 36.4% majority)")
    print("#" * 92)
    TM_OPEN = "teammate_openness"; TM_FG = "teammate_zone_fg"; TM_DIST = "teammate_dist_to_basket"

    def collect(gset):
        X, y = [], []
        for gid in gset:
            for p in games[gid]:
                for i in range(len(p) - 1):
                    dp = p[i]
                    if dp.get("action") != 1:
                        continue
                    tm = list(dp.get("teammate_player_ids", []))
                    recv = p[i + 1].get("ball_handler_player_id")
                    if recv not in tm:
                        continue
                    slot = tm.index(recv)
                    if slot > 3:
                        continue
                    op = (dp.get(TM_OPEN) or [0.0] * 4)[:4]
                    fg = (dp.get(TM_FG) or [0.40] * 4)[:4]
                    ds = (dp.get(TM_DIST) or [25.0] * 4)[:4]
                    op = (list(op) + [0.0] * 4)[:4]
                    fg = (list(fg) + [0.40] * 4)[:4]
                    ds = (list(ds) + [25.0] * 4)[:4]
                    X.append([float(v) for v in (*op, *fg, *ds)])
                    y.append(slot)
        return np.array(X, dtype=np.float32), np.array(y, dtype=np.int32)

    Xtr, ytr = collect(train_g)
    Xte, yte = collect([g for g in gids if g not in train_g])
    if len(yte) == 0:
        print("  no recoverable receiver examples; skipping")
        return {}
    from collections import Counter
    maj_slot = Counter(ytr.tolist()).most_common(1)[0][0]
    maj_acc = float(np.mean(yte == maj_slot))
    gbm = GradientBoostingClassifier(n_estimators=120, max_depth=3, learning_rate=0.1,
                                     random_state=42, subsample=0.8).fit(Xtr, ytr)
    acc = accuracy_score(yte, gbm.predict(Xte))
    print(f"  train pass-steps={len(ytr)}  test pass-steps={len(yte)}")
    print(f"  majority-slot baseline (slot {maj_slot}) acc = {maj_acc*100:.1f}%")
    print(f"  GBM top-1 accuracy                        = {acc*100:.1f}%  (lift {acc-maj_acc:+.3f})")
    return {"majority_acc": maj_acc, "gbm_acc": float(acc),
            "n_train_passsteps": int(len(ytr)), "n_test_passsteps": int(len(yte))}


def main():
    res_i = part_i_shot_quality()
    poss, games, gids, train_g = _load_pickle_decision_points()
    res_ii = part_ii_shoot_vs_continue(games, gids, train_g)
    res_iii = part_iii_receiver(games, gids, train_g)
    with open(os.path.join(REPO, "eval_cache", "stepB_results.json"), "w") as f:
        json.dump({"shoot_vs_continue": res_ii, "receiver": res_iii}, f, indent=2)
    print("\nDONE")


if __name__ == "__main__":
    main()
