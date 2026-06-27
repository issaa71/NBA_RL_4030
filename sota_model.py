"""
sota_model.py — proper model selection + hyperparameter optimization for the shot-quality model.

Compares gradient-boosting libraries (sklearn HistGradientBoosting, CatBoost, and XGBoost/LightGBM if
their OpenMP runtime is available) with Optuna Bayesian hyperparameter optimization (CV log-loss), plus a
calibrated stacking ensemble, on the v3 feature set — A/B'd against the shipped model (TRACK 0.665 /
BEST 0.729) on the SAME held-out games with paired game-level bootstrap. CatBoost gets native categorical
handling for `shot_type`.

Run: venv/bin/python sota_model.py [n_trials]   (default 40)
"""
import os, sys, json, pickle, time, warnings
import numpy as np

REPO = "/Users/issaahmed/Documents/School/AI4030/RL Project/NBA_Shot_Selection"
os.chdir(REPO); sys.path.insert(0, REPO)
warnings.filterwarnings("ignore")
os.environ.setdefault("PYTHONWARNINGS", "ignore")

import optuna
optuna.logging.set_verbosity(optuna.logging.WARNING)
from sklearn.model_selection import StratifiedKFold
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
import improve as I
import shot_quality as SQ
import evaluate_outcomes as E
import predict_shot_quality as P

TRACK = SQ.TRACK_FEATURES
BEST = SQ.TRACK_FEATURES + ["pd", "is3", "shot_type"]

LIBS = {"histgbm": True, "catboost": False, "xgboost": False, "lightgbm": False}
try:
    import catboost; LIBS["catboost"] = True
except Exception: pass
try:
    import xgboost; LIBS["xgboost"] = True
except Exception: pass
try:
    import lightgbm; LIBS["lightgbm"] = True
except Exception: pass


def _cat_df(X, cat_idx):
    """CatBoost rejects a float column flagged categorical — cast cat columns to int via a DataFrame."""
    import pandas as pd
    df = pd.DataFrame(X)
    for i in (cat_idx or []):
        df[i] = np.nan_to_num(df[i], nan=-1).round().astype(int)
    return df


def cv_logloss(make_model, X, y, cat_idx, folds=3):
    skf = StratifiedKFold(folds, shuffle=True, random_state=0)
    lls = []
    for tri, vai in skf.split(X, y):
        m = make_model()
        _fit(m, X[tri], y[tri], cat_idx)
        p = _predict(m, X[vai], cat_idx)
        lls.append(E.m_logloss(y[vai], p))
    return float(np.mean(lls))


def _is_cat(m):
    try:
        import catboost
        return isinstance(m, catboost.CatBoostClassifier)
    except Exception:
        return False


def _fit(m, X, y, cat_idx):
    if _is_cat(m) and cat_idx:
        m.fit(_cat_df(X, cat_idx), y, cat_features=list(cat_idx), verbose=False)
    elif _is_cat(m):
        m.fit(X, y, verbose=False)
    else:
        m.fit(X, y)
    return m


def _predict(m, X, cat_idx=None):
    if _is_cat(m) and cat_idx:
        return m.predict_proba(_cat_df(X, cat_idx))[:, 1]
    return m.predict_proba(X)[:, 1]


def objective(trial, lib, X, y, cat_idx):
    if lib == "histgbm":
        mk = lambda: HistGradientBoostingClassifier(
            learning_rate=trial.suggest_float("lr", 0.01, 0.2, log=True),
            max_iter=trial.suggest_int("max_iter", 150, 600),
            max_leaf_nodes=trial.suggest_int("leaves", 15, 63),
            min_samples_leaf=trial.suggest_int("min_leaf", 30, 200),
            l2_regularization=trial.suggest_float("l2", 0.0, 5.0),
            max_bins=255, early_stopping=True, validation_fraction=0.12, n_iter_no_change=20,
            random_state=0, categorical_features=cat_idx or None)
    elif lib == "catboost":
        import catboost
        mk = lambda: catboost.CatBoostClassifier(
            iterations=trial.suggest_int("iters", 200, 900),
            learning_rate=trial.suggest_float("lr", 0.01, 0.2, log=True),
            depth=trial.suggest_int("depth", 4, 8),
            l2_leaf_reg=trial.suggest_float("l2", 1.0, 10.0),
            random_strength=trial.suggest_float("rs", 0.0, 3.0),
            border_count=254, loss_function="Logloss", random_seed=0, allow_writing_files=False, verbose=False)
    elif lib == "xgboost":
        import xgboost
        mk = lambda: xgboost.XGBClassifier(
            n_estimators=trial.suggest_int("n", 200, 900),
            learning_rate=trial.suggest_float("lr", 0.01, 0.2, log=True),
            max_depth=trial.suggest_int("depth", 3, 8),
            min_child_weight=trial.suggest_int("mcw", 1, 20),
            subsample=trial.suggest_float("sub", 0.6, 1.0),
            colsample_bytree=trial.suggest_float("col", 0.6, 1.0),
            reg_lambda=trial.suggest_float("l2", 0.0, 5.0), eval_metric="logloss",
            tree_method="hist", random_state=0, n_jobs=2)
    elif lib == "lightgbm":
        import lightgbm
        mk = lambda: lightgbm.LGBMClassifier(
            n_estimators=trial.suggest_int("n", 200, 900),
            learning_rate=trial.suggest_float("lr", 0.01, 0.2, log=True),
            num_leaves=trial.suggest_int("leaves", 15, 80),
            min_child_samples=trial.suggest_int("mcs", 20, 200),
            subsample=trial.suggest_float("sub", 0.6, 1.0),
            reg_lambda=trial.suggest_float("l2", 0.0, 5.0), verbose=-1, random_state=0, n_jobs=2)
    return cv_logloss(mk, X, y, cat_idx if lib in ("histgbm", "catboost") else None)


def tune_and_fit(lib, Xtr, ytr, Xte, cat_idx, n_trials, timeout):
    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=0))
    study.optimize(lambda t: objective(t, lib, Xtr, ytr, cat_idx), n_trials=n_trials, timeout=timeout,
                   show_progress_bar=False)
    bp = study.best_params
    # refit best with the right constructor, then Platt/isotonic calibrate via CV
    def mk_final():
        if lib == "histgbm":
            return HistGradientBoostingClassifier(learning_rate=bp["lr"], max_iter=bp["max_iter"],
                max_leaf_nodes=bp["leaves"], min_samples_leaf=bp["min_leaf"], l2_regularization=bp["l2"],
                early_stopping=True, validation_fraction=0.12, n_iter_no_change=20, random_state=0,
                categorical_features=cat_idx or None)
        if lib == "catboost":
            import catboost
            return catboost.CatBoostClassifier(iterations=bp["iters"], learning_rate=bp["lr"], depth=bp["depth"],
                l2_leaf_reg=bp["l2"], random_strength=bp["rs"], loss_function="Logloss", random_seed=0,
                allow_writing_files=False, verbose=False)
        if lib == "xgboost":
            import xgboost
            return xgboost.XGBClassifier(n_estimators=bp["n"], learning_rate=bp["lr"], max_depth=bp["depth"],
                min_child_weight=bp["mcw"], subsample=bp["sub"], colsample_bytree=bp["col"], reg_lambda=bp["l2"],
                eval_metric="logloss", tree_method="hist", random_state=0, n_jobs=2)
        if lib == "lightgbm":
            import lightgbm
            return lightgbm.LGBMClassifier(n_estimators=bp["n"], learning_rate=bp["lr"], num_leaves=bp["leaves"],
                min_child_samples=bp["mcs"], subsample=bp["sub"], reg_lambda=bp["l2"], verbose=-1, random_state=0, n_jobs=2)
    # calibrate: OOF (5-fold) raw probs -> pick sigmoid/isotonic by OOF log-loss, then map full-train-fit test probs
    from sklearn.model_selection import StratifiedKFold
    from sklearn.isotonic import IsotonicRegression
    oof = np.zeros(len(ytr)); skf = StratifiedKFold(5, shuffle=True, random_state=1)
    for tri, vai in skf.split(Xtr, ytr):
        m = _fit(mk_final(), Xtr[tri], ytr[tri], cat_idx)
        oof[vai] = _predict(m, Xtr[vai], cat_idx)
    base = _fit(mk_final(), Xtr, ytr, cat_idx); raw_te = _predict(base, Xte, cat_idx)
    sig = LogisticRegression(max_iter=1000).fit(oof.reshape(-1, 1), ytr)
    iso = IsotonicRegression(out_of_bounds="clip").fit(oof, ytr)
    ll_sig = E.m_logloss(ytr, sig.predict_proba(oof.reshape(-1, 1))[:, 1])
    ll_iso = E.m_logloss(ytr, iso.predict(oof))
    if ll_sig <= ll_iso:
        te_p, method = sig.predict_proba(raw_te.reshape(-1, 1))[:, 1], "sigmoid"
    else:
        te_p, method = iso.predict(raw_te), "isotonic"
    return te_p, bp, method, study.best_value


def main(n_trials=40):
    tr, te = I.load_v3_split()
    skill = I.make_skill(tr)
    ytr = np.array([r["made"] for r in tr], int); yte = np.array([r["made"] for r in te], int)
    gte = np.array([str(r["game"]) for r in te])
    print(f"libs available: {[k for k,v in LIBS.items() if v]}  | n_trials={n_trials}")
    print(f"split: train {len(tr)} / test {len(te)} ({len(set(gte))} games)\n")

    base_track = P.score_rows(te, "track"); base_best = P.score_rows(te, "best")
    print(f"shipped baseline: TRACK {E.m_auc(yte,base_track):.4f} / BEST {E.m_auc(yte,base_best):.4f}\n")

    results = {}
    for setname, feats in [("TRACK", TRACK), ("BEST", BEST)]:
        Xtr = I.matrix(tr, feats, skill); Xte = I.matrix(te, feats, skill)
        cat_idx = [i for i, n in enumerate(feats) if n == "shot_type"]
        print(f"==== feature set {setname} ({len(feats)} feats, cat={cat_idx}) ====")
        preds = {}
        for lib in [k for k, v in LIBS.items() if v]:
            t0 = time.time()
            try:
                p, bp, method, cvll = tune_and_fit(lib, Xtr, ytr, Xte, cat_idx, n_trials, timeout=200)
                preds[lib] = p
                print(f"  {lib:9s} AUC {E.m_auc(yte,p):.4f}  ll {E.m_logloss(yte,p):.4f}  ECE {E.m_ece(yte,p):.4f}  "
                      f"calib={method}  cvll={cvll:.4f}  ({time.time()-t0:.0f}s)")
            except Exception as ex:
                print(f"  {lib:9s} FAILED: {str(ex)[:90]}")
        # ensemble: simple average of available calibrated probs
        if len(preds) >= 2:
            ens = np.mean(np.column_stack(list(preds.values())), axis=1)
            preds["ensemble"] = ens
            print(f"  {'ensemble':9s} AUC {E.m_auc(yte,ens):.4f}  ll {E.m_logloss(yte,ens):.4f}  ECE {E.m_ece(yte,ens):.4f}")
        # paired bootstrap vs shipped baseline
        baseP = base_track if setname == "TRACK" else base_best
        print(f"  --- ΔAUC vs shipped {setname} (paired bootstrap) ---")
        for nm, p in preds.items():
            d, lo, hi = I.paired(baseP, p, yte, gte, n=1500)
            print(f"    {nm:9s} Δ{d:+.4f} [{lo:+.4f},{hi:+.4f}] {'SIG+' if lo>0 else ('SIG-' if hi<0 else 'ns')}")
        results[setname] = {nm: {"auc": float(E.m_auc(yte, p)), "logloss": float(E.m_logloss(yte, p)),
                                 "ece": float(E.m_ece(yte, p))} for nm, p in preds.items()}
    json.dump(results, open(os.path.join(REPO, "eval_cache", "sota_results.json"), "w"), indent=2)
    print("\nwrote eval_cache/sota_results.json")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 40)
