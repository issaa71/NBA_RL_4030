"""
stepD_model_full.py — does the re-segmented TRACKING add value over the PBP location model?

Joins the tracking features re-derived in stepD_resegment.py (defender contest at release, defenders
within 4 ft, shot clock) onto the PBP-anchored shots, on the SAME 127 test games as the RL model, and
asks: does a tracking-aware shot-quality model beat the location-only (PBP distance + is_3) model on
real shot_made? Each addition is verified with a paired game-level bootstrap CI (no manufactured win).

Run (after stepD_resegment.py run):  venv/bin/python stepD_model_full.py
"""
import os, sys, json, pickle
import numpy as np
from collections import defaultdict

REPO = "/Users/issaahmed/Documents/School/AI4030/RL Project/NBA_Shot_Selection"
os.chdir(REPO); sys.path.insert(0, REPO)

from sklearn.ensemble import GradientBoostingClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
import evaluate_outcomes as E
from evaluate_outcomes import evaluate_predictors, FIG_DIR

BINS = [0, 3, 6, 10, 14, 18, 22, 24, 27, 100]


def dbin(d):
    for i in range(len(BINS) - 1):
        if BINS[i] <= d < BINS[i + 1]:
            return i
    return len(BINS) - 2


def main():
    with open(os.path.join(REPO, "eval_cache", "reseg_shots.pkl"), "rb") as f:
        rows = pickle.load(f)
    cache = np.load(os.path.join(REPO, "eval_cache", "shot_table.npz"), allow_pickle=True)
    train_games = {int(g) for g in cache["gidtr"]}
    test_games = {int(g) for g in cache["gidte"]}
    keep = train_games | test_games

    # keep shots in the eval split with a usable PBP distance + a tracking match
    rows = [r for r in rows if int(r["game"]) in keep and not np.isnan(r["pbp_dist"])]
    print(f"re-segmented shots in eval split: {len(rows)}")

    # leak-free shooter skill (train only), add-k shrink to bin base-rate
    K = 20.0
    tr = [r for r in rows if int(r["game"]) in train_games]
    binr = defaultdict(lambda: [0.0, 0.0]); sbr = defaultdict(lambda: [0.0, 0.0])
    for r in tr:
        b = dbin(r["pbp_dist"])
        binr[b][0] += r["made"]; binr[b][1] += 1
        sbr[(r["shooter"], b)][0] += r["made"]; sbr[(r["shooter"], b)][1] += 1
    binrate = {b: (v[0]/v[1] if v[1] else 0.45) for b, v in binr.items()}
    grate = float(np.mean([r["made"] for r in tr]))

    def skill(sh, d):
        b = dbin(d); br = binrate.get(b, grate)
        mk, n = sbr.get((sh, b), [0.0, 0.0])
        return (mk + K*br)/(n + K)

    def imp(x, fill):  # impute NaN
        return fill if (x is None or (isinstance(x, float) and np.isnan(x))) else x

    def build(rs):
        d = np.array([r["pbp_dist"] for r in rs], float)
        is3 = np.array([r["is3"] for r in rs], float)
        contest = np.array([imp(r["contest"], 5.0) for r in rs], float)
        ndef = np.array([r["ndef_within4"] for r in rs], float)
        sc = np.array([imp(r["shot_clock"], 12.0) for r in rs], float)
        sk = np.array([skill(r["shooter"], r["pbp_dist"]) for r in rs], float)
        y = np.array([r["made"] for r in rs], int)
        g = np.array([str(r["game"]) for r in rs])
        return dict(d=d, is3=is3, contest=contest, ndef=ndef, sc=sc, sk=sk, y=y, g=g)

    TR = build(tr); TE = build([r for r in rows if int(r["game"]) in test_games])
    print(f"train {len(TR['y'])} (FG% {TR['y'].mean()*100:.1f}) / test {len(TE['y'])} (FG% {TE['y'].mean()*100:.1f})")
    print(f"contest vs made (test) AUC test-only: see table; shot_clock 24.0-pin = "
          f"{np.mean(TE['sc']>=23.9)*100:.1f}%")

    def cols(F, names):
        return np.column_stack([F[n] for n in names])

    def gbm(train_names):
        m = CalibratedClassifierCV(GradientBoostingClassifier(n_estimators=200, max_depth=3,
            learning_rate=0.05, subsample=0.8, random_state=42), method="sigmoid", cv=3)
        m.fit(cols(TR, train_names), TR["y"])
        return m.predict_proba(cols(TE, train_names))[:, 1]

    # tracking-derived distance (no PBP text) — does the re-segmented TRACKING alone recover signal?
    TR["td"] = np.array([r["track_dist"] for r in tr], float)
    TE["td"] = np.array([r["track_dist"] for r in [x for x in rows if int(x["game"]) in test_games]], float)

    base = float(TR["y"].mean())
    entries = {
        "base_rate": np.full(len(TE["y"]), base),
        "GBM_track(td+is3)": gbm(["td", "is3"]),          # tracking only, no PBP text
        "GBM_loc(dist+is3)": gbm(["d", "is3"]),           # PBP-anchored location
        "GBM_loc+contest": gbm(["d", "is3", "contest", "ndef"]),
        "GBM_loc+contest+clock": gbm(["d", "is3", "contest", "ndef", "sc"]),
        "GBM_all+skill": gbm(["d", "is3", "contest", "ndef", "sc", "sk"]),
    }
    out_png = os.path.join(FIG_DIR, "stepD_full_model_reliability.png")
    res = evaluate_predictors(entries, TE["y"], TE["g"], out_png,
                              "STEP D — tracking-aware shot-quality (does contest/clock add value?)",
                              ref_keys=("base_rate", "GBM_loc(dist+is3)"))

    print("\n--- Does TRACKING add value over location-only? (paired vs GBM_loc, CI excl 0) ---")
    pj = res["paired"].get("GBM_loc(dist+is3)", {})
    for nm, mk in pj.items():
        better = (mk["logloss"]["verdict"] == "BETTER") and (mk["brier"]["verdict"] == "BETTER")
        print(f"  {nm:<26s} logloss {mk['logloss']['verdict']:>6s} | brier {mk['brier']['verdict']:>6s} | "
              f"AUC {res['point'][nm]['auc']:.3f}  -> {'ADDS VALUE' if better else 'no significant gain'}")
    with open(os.path.join(REPO, "eval_cache", "stepD_full_model_results.json"), "w") as f:
        json.dump(res, f, indent=2)
    print("DONE")


if __name__ == "__main__":
    main()
