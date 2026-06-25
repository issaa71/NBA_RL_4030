"""
spacing_ab.py — does adding team-spacing/teamwork features help? (A/B vs the shipped model)

Joins spacing.pkl (offensive convex hull, defender hull, shooter nearest-teammate dist, paint congestion,
def/off spread ratio) onto the v3 shots and tests whether they add value to TRACK and BEST, with a paired
game-level bootstrap. Sliz (2017) found teamwork features rank above matchups in a RF — we test it honestly.

Run: venv/bin/python spacing_ab.py
"""
import os, sys, pickle, json
import numpy as np

REPO = "/Users/issaahmed/Documents/School/AI4030/RL Project/NBA_Shot_Selection"
os.chdir(REPO); sys.path.insert(0, REPO)
from sklearn.ensemble import HistGradientBoostingClassifier
import improve as I
import shot_quality as SQ
import evaluate_outcomes as E

SPACE = ["off_hull", "def_hull", "nn_teammate", "mean_spacing", "n_def_paint", "n_off_paint", "def_to_off_ratio"]
TRACK = SQ.TRACK_FEATURES
BEST = SQ.TRACK_FEATURES + ["pd", "is3", "shot_type"]


def fit(tr, te, names, skill, sp_tr, sp_te, add_space):
    Xtr = I.matrix(tr, names, skill); Xte = I.matrix(te, names, skill)
    cat = [i for i, n in enumerate(names) if n == "shot_type"]
    if add_space:
        Xtr = np.column_stack([Xtr, sp_tr]); Xte = np.column_stack([Xte, sp_te])
    ytr = np.array([r["made"] for r in tr], int)
    m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=31,
        min_samples_leaf=80, l2_regularization=1.0, early_stopping=True, validation_fraction=0.12,
        n_iter_no_change=25, random_state=0, categorical_features=cat or None)
    m.fit(Xtr, ytr)
    return m.predict_proba(Xte)[:, 1]


def main():
    tr, te = I.load_v3_split()
    skill = I.make_skill(tr)
    yte = np.array([r["made"] for r in te], int); gte = np.array([str(r["game"]) for r in te])
    sp = {(int(r["game"]), r["eventnum"]): r for r in pickle.load(open(os.path.join(REPO, "eval_cache", "spacing.pkl"), "rb"))}
    def spmat(rows):
        M = []
        for r in rows:
            s = sp.get((int(r["game"]), r["eventnum"]))
            M.append([np.clip(s[k], -50, 2000) if s and s.get(k) is not None and not (isinstance(s.get(k), float) and np.isnan(s[k])) else np.nan for k in SPACE] if s else [np.nan] * len(SPACE))
        return np.array(M, float)
    sp_tr, sp_te = spmat(tr), spmat(te)
    cov = np.mean([1 for r in te if (int(r["game"]), r["eventnum"]) in sp]) if te else 0
    print(f"spacing join coverage (test): {np.mean([(int(r['game']),r['eventnum']) in sp for r in te])*100:.0f}%\n")

    print(f"{'experiment':<26s} {'AUC':>7s} {'logloss':>8s}  ΔAUC vs base [95% CI]")
    print("-" * 70)
    for setname, names in [("TRACK", TRACK), ("BEST", BEST)]:
        base = fit(tr, te, names, skill, sp_tr, sp_te, False)
        plus = fit(tr, te, names, skill, sp_tr, sp_te, True)
        d, lo, hi = I.paired(base, plus, yte, gte, n=2000)
        print(f"{setname+' baseline':<26s} {E.m_auc(yte,base):>7.4f} {E.m_logloss(yte,base):>8.4f}")
        print(f"{setname+' + spacing':<26s} {E.m_auc(yte,plus):>7.4f} {E.m_logloss(yte,plus):>8.4f}  "
              f"{d:+.4f} [{lo:+.4f},{hi:+.4f}] {'SIG+' if lo>0 else ('SIG-' if hi<0 else 'ns')}")
    print("\n(if ns/SIG-, spacing does not help our GBDT beyond existing contest features -> document, don't ship)")


if __name__ == "__main__":
    main()
