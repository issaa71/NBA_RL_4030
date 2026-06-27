"""
finalize_v3.py — fit + verify the improved (v3) shot-quality models from the A/B winners.

Winners from improve.py (paired-bootstrap significant, calibration-preserving):
  - TRACK_V3  = v2 track features + touch_time/n_dribbles/catch_shoot + max_speed_pre + contest_med/
    contest_min_pre/help_def   (tracking-only; NO skill — skill wrecks ECE).
  - BEST_V3   = TRACK_V3 + pd + is3 + shot_type   (shot_type = PBP EVENTMSGACTIONTYPE bucket, the big lever).
Skill and monotonic constraints were tested and dropped (skill hurts AUC+ECE; mono cost AUC, no ECE gain).

Fits calibrated HistGBM (CV-selected sigmoid/isotonic; shot_type as a native categorical), grades on the
SAME held-out games, and VERIFIES: paired bootstrap vs v2, a shuffled-train-label LEAKAGE control (must
collapse to ~0.5 — critical given the +0.05 AUC jump), per-zone calibration incl. the floater zone, and
ECE. Saves eval_cache/shot_quality_model_v3.pkl.

Run: venv/bin/python finalize_v3.py
"""
import os, sys, json, pickle
import numpy as np

REPO = "/Users/issaahmed/Documents/School/AI4030/RL Project/NBA_Shot_Selection"
os.chdir(REPO); sys.path.insert(0, REPO)
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import cross_val_score
import shot_quality as SQ
import evaluate_outcomes as E
import improve as I

TRACK_NEW = ["touch_time", "n_dribbles", "catch_shoot", "max_speed_pre", "contest_med", "contest_min_pre", "help_def"]
TRACK_V3 = SQ.TRACK_FEATURES + TRACK_NEW
BEST_V3 = TRACK_V3 + ["pd", "is3", "shot_type"]
ARTIFACT = os.path.join(REPO, "eval_cache", "shot_quality_model_v3.pkl")


def mk(seed=42, cat_idx=None, mono=None):
    kw = {}
    if cat_idx:
        kw["categorical_features"] = cat_idx
    if mono:
        kw["monotonic_cst"] = mono
    return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=31,
        min_samples_leaf=80, l2_regularization=1.0, early_stopping=True, validation_fraction=0.12,
        n_iter_no_change=25, random_state=seed, **kw)


def calibrated(Xtr, ytr, cat_idx=None):
    best_m = None; best_ll = np.inf
    for method in ("sigmoid", "isotonic"):
        clf = CalibratedClassifierCV(mk(cat_idx=cat_idx), method=method, cv=3)
        ll = -cross_val_score(clf, Xtr, ytr, cv=3, scoring="neg_log_loss", n_jobs=3).mean()
        if ll < best_ll:
            best_ll = ll; best_m = method
    final = CalibratedClassifierCV(mk(cat_idx=cat_idx), method=best_m, cv=5)
    final.fit(Xtr, ytr)
    return final, best_m


def main():
    tr, te = I.load_v3_split()
    skill = I.make_skill(tr)  # only used by featurize; we don't include "skill" in feature lists
    ytr = np.array([r["made"] for r in tr], int); yte = np.array([r["made"] for r in te], int)
    gte = np.array([str(r["game"]) for r in te])
    d = np.array([r["pbp_dist"] if not np.isnan(r["pbp_dist"]) else r["track_dist"] for r in te], float)
    print(f"v3 split: train {len(tr)} / test {len(te)}, test FG% {yte.mean()*100:.1f}\n")

    def fit_eval(names, label, cat=None):
        Xtr = I.matrix(tr, names, skill); Xte = I.matrix(te, names, skill)
        cat_idx = [i for i, n in enumerate(names) if n == "shot_type"] if cat else None
        model, method = calibrated(Xtr, ytr, cat_idx=cat_idx)
        p = model.predict_proba(Xte)[:, 1]
        m = dict(auc=E.m_auc(yte, p), logloss=E.m_logloss(yte, p), brier=E.m_brier(yte, p), ece=E.m_ece(yte, p))
        print(f"  {label:<22s} AUC {m['auc']:.4f}  logloss {m['logloss']:.4f}  Brier {m['brier']:.4f}  ECE {m['ece']:.4f}  (calib {method})")
        return p, model, names, m

    print("=== fit calibrated v3 models (held-out test) ===")
    pt, mt, nt, met = fit_eval(TRACK_V3, "TRACK_V3")
    pb, mb, nb, meb = fit_eval(BEST_V3, "BEST_V3", cat=True)

    # paired bootstrap vs the v2 shipped model (load its predictions on the SAME test shots)
    import predict_shot_quality as P
    pv2t = P.score_rows(te, "track"); pv2b = P.score_rows(te, "best")
    print("\n=== paired game bootstrap: v3 - v2 (AUC) ===")
    for nm, pa, pbv in [("TRACK", pv2t, pt), ("BEST", pv2b, pb)]:
        dd, lo, hi = I.paired(pa, pbv, yte, gte, n=2000)
        print(f"  {nm}: v2 {E.m_auc(yte,pa):.4f} -> v3 {E.m_auc(yte,pbv):.4f}  Δ{dd:+.4f} [{lo:+.4f},{hi:+.4f}] "
              f"{'SIG+' if lo>0 else 'ns'}")

    # LEAKAGE control (critical given the jump): shuffle TRAIN labels, refit raw, AUC must ~0.5
    print("\n=== leakage control: shuffled-train-label (must be ~0.5) ===")
    for names, label, cat in [(TRACK_V3, "TRACK_V3", False), (BEST_V3, "BEST_V3", True)]:
        Xtr = I.matrix(tr, names, skill); Xte = I.matrix(te, names, skill)
        cat_idx = [i for i, n in enumerate(names) if n == "shot_type"] if cat else None
        aucs = []
        for s in range(5):
            rng = np.random.default_rng(200 + s); yp = ytr.copy(); rng.shuffle(yp)
            m = mk(seed=s, cat_idx=cat_idx); m.fit(Xtr, yp)
            aucs.append(E.m_auc(yte, m.predict_proba(Xte)[:, 1]))
        real = met["auc"] if label == "TRACK_V3" else meb["auc"]
        print(f"  {label}: shuffled AUC {np.mean(aucs):.3f} [{min(aucs):.3f},{max(aucs):.3f}] vs real {real:.3f} "
              f"-> gap {real-np.mean(aucs):+.3f} ({'GENUINE' if real-np.mean(aucs)>0.05 else 'SUSPECT'})")

    # per-zone calibration (does shot_type/new features fix the floater over-prediction?)
    print("\n=== per-zone predicted vs actual (track / best) ===")
    td = np.array([r["track_dist"] for r in te], float); is3 = np.array([r["is3"] for r in te], int)
    zones = [("restricted <4", td < 4), ("paint 4-8", (d >= 4) & (d < 8)), ("mid 8-16", (d >= 8) & (d < 16)),
             ("long-2 16-22", (d >= 16) & (d < 22) & (is3 == 0)), ("threes", is3 == 1)]
    for nm, msk in zones:
        if msk.sum() < 50:
            continue
        print(f"  {nm:<14s} n={int(msk.sum()):>5d} actual {yte[msk].mean()*100:5.1f}%  "
              f"track {pt[msk].mean()*100:5.1f}%  best {pb[msk].mean()*100:5.1f}%")

    art = {"track_model": mt, "track_features": nt, "best_model": mb, "best_features": nb,
           "test_metrics_track": met, "test_metrics_best": meb,
           "feature_source": "reseg_shots_v3.pkl + improve.featurize (shot_type from PBP EVENTMSGACTIONTYPE)"}
    pickle.dump(art, open(ARTIFACT, "wb"))
    print(f"\nsaved -> {ARTIFACT}")
    json.dump({"track": met, "best": meb}, open(os.path.join(REPO, "eval_cache", "finalize_v3_results.json"), "w"), indent=2)
    print("DONE")


if __name__ == "__main__":
    main()
