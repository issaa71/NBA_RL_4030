"""
robustness_check.py — is the shot-quality AUC stable across game splits, or a fluke of the tail split?

The canonical head-to-head vs the RL model MUST stay on the env's sorted-tail split (that's the split
the RL model was scored on). This is a SUPPLEMENTARY robustness analysis: K random game-level 80/20
splits + the tail split, report AUC mean±std for TRACK-ONLY and BEST. AUC is invariant to monotonic
calibration, so we fit the raw HistGBM (fast) — calibration would not change AUC.

Run (after resegment_v2.py run): venv/bin/python robustness_check.py
"""
import os, sys, pickle, json
import numpy as np

REPO = "/Users/issaahmed/Documents/School/AI4030/RL Project/NBA_Shot_Selection"
os.chdir(REPO); sys.path.insert(0, REPO)
from sklearn.ensemble import HistGradientBoostingClassifier
import shot_quality as SQ
import evaluate_outcomes as E

RESEG = SQ.RESEG  # reseg_shots_v3.pkl (v2 features + v3 additions)


def fit_auc(tr_rows, te_rows, feats):
    Xtr = SQ.matrix(tr_rows, feats); ytr = np.array([r["made"] for r in tr_rows], int)
    Xte = SQ.matrix(te_rows, feats); yte = np.array([r["made"] for r in te_rows], int)
    cat = SQ.cat_idx_for(feats)
    m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=31,
        min_samples_leaf=80, l2_regularization=1.0, early_stopping=True, validation_fraction=0.12,
        n_iter_no_change=25, random_state=0, **({"categorical_features": cat} if cat else {}))
    m.fit(Xtr, ytr)
    p = m.predict_proba(Xte)[:, 1]
    return E.m_auc(yte, p), E.m_logloss(yte, p)


def main():
    rows = pickle.load(open(RESEG, "rb"))
    games = sorted(set(int(r["game"]) for r in rows))
    by_game = {g: [r for r in rows if int(r["game"]) == g] for g in games}
    print(f"{len(rows)} shots / {len(games)} games\n")

    track = SQ.TRACK_FEATURES
    best = SQ.TRACK_FEATURES + SQ.PBP_FEATURES

    # canonical tail split for reference
    tr, te = SQ.load_split()
    ta_t = fit_auc(tr, te, track); ta_b = fit_auc(tr, te, best)
    print(f"tail split (canonical, RL head-to-head): TRACK AUC {ta_t[0]:.3f}  BEST AUC {ta_b[0]:.3f}\n")

    # K random game-level 80/20 splits
    K = 6
    res = {"track": [], "best": []}
    for s in range(K):
        rng = np.random.default_rng(2000 + s)
        gperm = list(games); rng.shuffle(gperm)
        ncut = int(0.8 * len(gperm))
        trg, teg = set(gperm[:ncut]), set(gperm[ncut:])
        tr_r = [r for g in trg for r in by_game[g]]
        te_r = [r for g in teg for r in by_game[g]]
        at, lt = fit_auc(tr_r, te_r, track)
        ab, lb = fit_auc(tr_r, te_r, best)
        res["track"].append(at); res["best"].append(ab)
        print(f"  split {s}: TRACK AUC {at:.3f} (ll {lt:.4f}) | BEST AUC {ab:.3f} (ll {lb:.4f}) "
              f"[{len(te_r)} test shots]")

    for k in ("track", "best"):
        a = np.array(res[k])
        print(f"\n{k.upper():6s} AUC over {K} random splits: mean {a.mean():.3f} ± {a.std():.3f} "
              f"range [{a.min():.3f}, {a.max():.3f}]")
    out = {"tail": {"track": ta_t[0], "best": ta_b[0]},
           "random_splits": {k: [float(x) for x in res[k]] for k in res},
           "summary": {k: {"mean": float(np.mean(res[k])), "std": float(np.std(res[k]))} for k in res}}
    json.dump(out, open(os.path.join(REPO, "eval_cache", "robustness_results.json"), "w"), indent=2)
    print("\nwrote eval_cache/robustness_results.json\nDONE")


if __name__ == "__main__":
    main()
