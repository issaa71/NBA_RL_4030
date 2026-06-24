"""
stepD_model.py — REPAIRED shot-quality model (the real Step-D deliverable) + verification.

Implements the handoff's prescribed fix #2 (anchor each shot to the play-by-play, which carries the
TRUE shot distance + made/miss), joined by EVENTNUM — the clean key the processed pickle threw away.
Builds a calibrated P(make | shot) model on repaired features and VERIFIES it on real shot_made over
the SAME sorted-tail test games the broken RL model (pbrs_lr1e4) was scored on, so the comparison is
apples-to-apples.

Features (all leak-free):
  - true distance (PBP text, e.g. "26'"; layups/dunks -> 1 ft)
  - is_3 (PBP "3PT")
  - shooter skill: per-(shooter, distance-bin) make-rate computed on TRAIN games only, add-k smoothed
    toward the train bin base-rate (a legitimate skill prior; no test outcome used)

Verified with evaluate_outcomes.py: log-loss / Brier / ECE + reliability + AUC, game-level bootstrap
95% CIs, paired-diff CIs vs the base-rate. Decision rule (handoff §6): a real model must beat the
base-rate on log-loss AND Brier with the paired CI excluding 0.

Run: venv/bin/python stepD_model.py
"""
import os, sys, re, csv, json, pickle
import numpy as np
from collections import defaultdict

REPO = "/Users/issaahmed/Documents/School/AI4030/RL Project/NBA_Shot_Selection"
os.chdir(REPO); sys.path.insert(0, REPO)
csv.field_size_limit(10**7)

from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.calibration import CalibratedClassifierCV
import evaluate_outcomes as E
from evaluate_outcomes import evaluate_predictors, FIG_DIR

PBP = os.path.join(REPO, "pbp_2015_16.csv")
DIST_RE = re.compile(r"(\d+)'")
BINS = [0, 3, 6, 10, 14, 18, 22, 24, 27, 100]  # distance bins for the skill prior


def parse_pbp_shots(keep_games):
    """Per-shot rows for games in keep_games (set of int game ids). Returns list of dicts."""
    rows = []
    with open(PBP, newline="") as f:
        r = csv.DictReader(f)
        for row in r:
            et = row.get("EVENTMSGTYPE")
            if et not in ("1", "2"):
                continue
            try:
                g = int(row.get("GAME_ID"))
            except Exception:
                continue
            if g not in keep_games:
                continue
            desc = (row.get("HOMEDESCRIPTION") or "") + " " + (row.get("VISITORDESCRIPTION") or "")
            m = DIST_RE.search(desc)
            if m:
                d = float(m.group(1))
            elif re.search(r"layup|dunk", desc, re.I):
                d = 1.0
            else:
                continue  # no usable distance
            try:
                shooter = int(float(row.get("PLAYER1_ID") or 0))
            except Exception:
                shooter = 0
            rows.append(dict(game=g, shooter=shooter, made=1 if et == "1" else 0,
                             dist=d, is3=1 if "3PT" in desc else 0))
    return rows


def dbin(d):
    for i in range(len(BINS) - 1):
        if BINS[i] <= d < BINS[i + 1]:
            return i
    return len(BINS) - 2


def main():
    # use the EXACT same split as Step A (load the cached processed-game ids)
    cache = np.load(os.path.join(REPO, "eval_cache", "shot_table.npz"), allow_pickle=True)
    train_games = {int(g) for g in cache["gidtr"]}
    test_games = {int(g) for g in cache["gidte"]}
    keep = train_games | test_games
    print(f"split: {len(train_games)} train / {len(test_games)} test games (same as Step A)", flush=True)

    print("parsing PBP shots...", flush=True)
    rows = parse_pbp_shots(keep)
    print(f"  {len(rows)} shots with a usable distance", flush=True)

    # ---- leak-free shooter-skill prior: per-(shooter,bin) make-rate on TRAIN, add-k smoothed ----
    K = 20.0
    tr = [r for r in rows if r["game"] in train_games]
    te = [r for r in rows if r["game"] in test_games]
    bin_made = defaultdict(lambda: [0.0, 0.0])     # bin -> [makes, n]
    sb_made = defaultdict(lambda: [0.0, 0.0])      # (shooter,bin) -> [makes, n]
    for r in tr:
        b = dbin(r["dist"])
        bin_made[b][0] += r["made"]; bin_made[b][1] += 1
        sb_made[(r["shooter"], b)][0] += r["made"]; sb_made[(r["shooter"], b)][1] += 1
    bin_rate = {b: (v[0] / v[1] if v[1] else 0.45) for b, v in bin_made.items()}
    global_rate = np.mean([r["made"] for r in tr])

    def skill(shooter, d):
        b = dbin(d)
        br = bin_rate.get(b, global_rate)
        mk, n = sb_made.get((shooter, b), [0.0, 0.0])
        return (mk + K * br) / (n + K)   # shrink toward the bin base-rate

    def feats(rs):
        X = np.array([[r["dist"], r["is3"], skill(r["shooter"], r["dist"])] for r in rs], dtype=float)
        y = np.array([r["made"] for r in rs], dtype=int)
        g = np.array([str(r["game"]) for r in rs])
        return X, y, g

    Xtr, ytr, _ = feats(tr)
    Xte, yte, gte = feats(te)
    print(f"  train shots {len(ytr)} (FG% {ytr.mean()*100:.1f}) / test shots {len(yte)} "
          f"(FG% {yte.mean()*100:.1f})", flush=True)

    base = float(ytr.mean())
    entries = {"base_rate": np.full(len(yte), base)}
    # logistic on distance (reference)
    lrd = LogisticRegression(max_iter=1000).fit(Xtr[:, [0]], ytr)
    entries["logistic_distance(PBP)"] = lrd.predict_proba(Xte[:, [0]])[:, 1]
    # calibrated GBM on distance + is3 (geometry only)
    g1 = CalibratedClassifierCV(GradientBoostingClassifier(n_estimators=200, max_depth=3,
         learning_rate=0.05, subsample=0.8, random_state=42), method="sigmoid", cv=3)
    g1.fit(Xtr[:, [0, 1]], ytr)
    entries["GBM_dist+is3"] = g1.predict_proba(Xte[:, [0, 1]])[:, 1]
    # calibrated GBM on distance + is3 + shooter skill (the repaired shot-quality model)
    g2 = CalibratedClassifierCV(GradientBoostingClassifier(n_estimators=200, max_depth=3,
         learning_rate=0.05, subsample=0.8, random_state=42), method="sigmoid", cv=3)
    g2.fit(Xtr, ytr)
    entries["GBM_dist+is3+skill"] = g2.predict_proba(Xte)[:, 1]

    out_png = os.path.join(FIG_DIR, "stepD_repaired_model_reliability.png")
    res = evaluate_predictors(entries, yte, gte, out_png,
                              "STEP D — REPAIRED shot-quality model (PBP-anchored, real shot_made, same test games)",
                              ref_keys=("base_rate",))

    print("\n--- DECISION RULE: a real model beats the base-rate on logloss AND brier (paired CI excl 0) ---")
    pj = res["paired"]["base_rate"]
    for nm, mk in pj.items():
        beats = (mk["logloss"]["verdict"] == "BETTER") and (mk["brier"]["verdict"] == "BETTER")
        print(f"  {nm:<26s} logloss {mk['logloss']['verdict']:>6s} | brier {mk['brier']['verdict']:>6s} | "
              f"AUC {res['point'][nm]['auc']:.3f}  -> {'REAL SIGNAL' if beats else 'no'}")
    print(f"\n  Contrast: the trained RL model (pbrs_lr1e4) on the same metric was a TIE "
          f"(logloss 0.6876 vs base 0.6875, AUC 0.502).")
    with open(os.path.join(REPO, "eval_cache", "stepD_model_results.json"), "w") as f:
        json.dump(res, f, indent=2)
    print("wrote eval_cache/stepD_model_results.json")
    print("DONE")


if __name__ == "__main__":
    main()
