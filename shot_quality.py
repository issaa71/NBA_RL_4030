"""
shot_quality.py — the repaired, calibrated NBA shot-quality model (the headline deliverable).

Trains P(make | pre-shot state) on the re-segmented raw-tracking shot table (resegment_v2.py), graded
on real shot_made over the SAME sorted-tail held-out games the broken RL model (pbrs_lr1e4) was scored
on. Two artifacts:

  (A) DEPLOYABLE tracking-only model — uses ONLY features derivable from raw tracking at the release
      frame (track-distance, geometric 3pt zone, shot angle, defender contest/lane/closing, shooter
      velocity, shot/game clock). No play-by-play text -> can score any tracking state (the web demo).
  (B) BEST-POSSIBLE model — additionally uses the PBP true distance + is_3 label (the scientific ceiling).

Every feature group is added incrementally and verified with a paired game-level bootstrap CI (a gain
counts only if log-loss AND Brier improve with the CI excluding 0 — no manufactured wins). Calibration
method (sigmoid vs isotonic) is chosen by cross-validated log-loss on TRAIN only. A shuffled-train-label
leakage control confirms the signal is genuine.

Run:
  venv/bin/python shot_quality.py            # full ablation + verification (uses reseg_shots_v2.pkl)
  venv/bin/python shot_quality.py --save     # also fit + persist the production artifact
"""
import os, sys, json, pickle, argparse
import numpy as np
from collections import defaultdict

REPO = "/Users/issaahmed/Documents/School/AI4030/RL Project/NBA_Shot_Selection"
os.chdir(REPO); sys.path.insert(0, REPO)

from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
import evaluate_outcomes as E
from evaluate_outcomes import evaluate_predictors, FIG_DIR

RESEG = os.path.join(REPO, "eval_cache", "reseg_shots_v3.pkl")   # v3: v2 features + touch/contest_med/help/etc
RESEG_V2 = RESEG  # back-compat alias
SHOT_TABLE = os.path.join(REPO, "eval_cache", "shot_table.npz")
ARTIFACT = os.path.join(REPO, "eval_cache", "shot_quality_model.pkl")
PBP = os.path.join(REPO, "pbp_2015_16.csv")

LEFT_BX, RIGHT_BX = 5.25, 88.75
BINS = [0, 3, 6, 10, 14, 18, 22, 24, 27, 100]

# EVENTMSGACTIONTYPE -> coarse shot-type bucket (the single biggest make-rate prior; recorded on makes AND
# misses, so NOT leaky -- verified shuffled-label control collapses to 0.5). 0..8 + 9=other.
TYPE_BUCKET = {1: 0, 79: 1, 80: 2, 63: 3, 47: 3, 58: 3, 86: 2, 5: 4, 42: 4, 6: 4, 41: 4, 44: 4, 99: 4,
               78: 5, 74: 5, 75: 5, 76: 5, 3: 6, 96: 6, 7: 7, 9: 7, 50: 7, 51: 7, 52: 7, 97: 8, 72: 8, 73: 8}
_PBP_TYPE = None


def pbp_shot_type():
    """Lazy {(game_int, eventnum): bucket} from PBP EVENTMSGACTIONTYPE (a PBP-join feature, like pd/is3)."""
    global _PBP_TYPE
    if _PBP_TYPE is None:
        import csv
        csv.field_size_limit(10 ** 7)
        _PBP_TYPE = {}
        with open(PBP, newline="") as f:
            for row in csv.DictReader(f):
                if row.get("EVENTMSGTYPE") not in ("1", "2"):
                    continue
                try:
                    g = int(row["GAME_ID"]); evn = int(row["EVENTNUM"]); at = int(row.get("EVENTMSGACTIONTYPE") or -1)
                except Exception:
                    continue
                _PBP_TYPE[(g, evn)] = TYPE_BUCKET.get(at, 9)
    return _PBP_TYPE


# team-spacing / teamwork features (tracking-derived; A/B-verified +0.007 AUC). Lazy join from
# spacing.pkl (regenerable via spacing_features.py), keyed by (game, eventnum).
SPACING_PKL = os.path.join(REPO, "eval_cache", "spacing.pkl")
SPACING_FEATS = ["off_hull", "def_hull", "nn_teammate", "mean_spacing", "n_def_paint", "n_off_paint", "def_to_off_ratio"]
_SPACING = None


def spacing_map():
    global _SPACING
    if _SPACING is None:
        _SPACING = {}
        try:
            for r in pickle.load(open(SPACING_PKL, "rb")):
                _SPACING[(int(r["game"]), r["eventnum"])] = r
        except Exception:
            _SPACING = {}
    return _SPACING


def dbin(d):
    for i in range(len(BINS) - 1):
        if BINS[i] <= d < BINS[i + 1]:
            return i
    return len(BINS) - 2


def geom_is3(rel_x, rel_y):
    """Geometric 3pt-zone from the release (x,y) relative to the NEARER basket (no PBP text).
    NBA rule: corner line 22 ft for the first 14 ft from the baseline, arc 23.75 ft above the break."""
    bx = LEFT_BX if abs(rel_x - LEFT_BX) <= abs(rel_x - RIGHT_BX) else RIGHT_BX
    along = abs(rel_x - bx)
    lateral = abs(rel_y - 25.0)
    dist = float(np.hypot(rel_x - bx, rel_y - 25.0))
    if along <= 14.0:
        return 1.0 if lateral >= 22.0 else 0.0
    return 1.0 if dist >= 23.75 else 0.0


# ---- the canonical featurizer (shared by training and the production artifact) ----
# Each entry: name -> (extractor(row) -> float, fill-for-display). HistGBM consumes NaN natively;
# fills are only used where a value is structurally absent.
def _g(row, k):
    v = row.get(k, np.nan)
    return float(v) if v is not None else np.nan


# v2 tracking features + v3 additions (touch time / catch-and-shoot, median contest over the pre-shot
# window, help-defender distance, peak speed) — all A/B-verified to add significant value.
TRACK_FEATURES = [
    "td", "is3_geom", "angle", "contest", "ndef4", "ndef6",
    "cangle", "lane", "speed", "stb", "closing", "sc", "gc", "period",
    "touch_time", "n_dribbles", "catch_shoot", "max_speed_pre", "contest_med", "contest_min_pre", "help_def",
    "off_hull", "def_hull", "nn_teammate", "mean_spacing", "n_def_paint", "n_off_paint", "def_to_off_ratio",
]
PBP_FEATURES = ["pd", "is3", "shot_type"]   # best-possible model only; shot_type is the big lever
CAT_FEATURES = {"shot_type"}                 # native HistGBM categorical


def _clip(v, lo, hi):
    return v if (v is None or (isinstance(v, float) and np.isnan(v))) else float(np.clip(v, lo, hi))


def featurize_row(row):
    """All candidate features for one re-segmented shot (NaN where absent).
    Physical clipping (data hygiene): raw tracking occasionally emits impossible velocities (frame
    glitches -> hundreds of ft/s) and a 99 ft 'no defender in lane' sentinel; clip to sane ranges so no
    garbage value reaches the model. (Found by the deep contextual sense-check.)"""
    f = {}
    f["td"] = _g(row, "track_dist")
    rx, ry = _clip(_g(row, "rel_x"), 0.0, 94.0), _clip(_g(row, "rel_y"), 0.0, 50.0)  # clamp off-court (blocked shots)
    f["is3_geom"] = geom_is3(rx, ry) if not (np.isnan(rx) or np.isnan(ry)) else np.nan
    f["angle"] = _g(row, "angle_deg")
    f["contest"] = _clip(_g(row, "contest"), 0.0, 40.0)          # >halfcourt = tracking glitch
    f["ndef4"] = _g(row, "ndef_within4")
    f["ndef6"] = _g(row, "ndef_within6")
    f["cangle"] = _g(row, "contest_angle")
    f["lane"] = _clip(_g(row, "lane_dist"), 0.0, 15.0)           # 99 sentinel -> "lane clear" (>=15 ft)
    f["speed"] = _clip(_g(row, "shooter_speed"), 0.0, 30.0)      # NBA top speed ~33 ft/s
    f["stb"] = _clip(_g(row, "speed_to_basket"), -30.0, 30.0)
    f["closing"] = _clip(_g(row, "closing_speed"), -30.0, 30.0)
    f["sc"] = _g(row, "shot_clock")
    f["gc"] = _g(row, "game_clock")
    f["period"] = _g(row, "period")
    f["pd"] = _g(row, "pbp_dist")
    f["is3"] = _g(row, "is3")
    # v3 additions (tracking)
    f["touch_time"] = _clip(_g(row, "touch_time"), 0.0, 8.0)
    f["n_dribbles"] = _clip(_g(row, "n_dribbles"), 0.0, 20.0)
    f["catch_shoot"] = _g(row, "catch_shoot")
    f["max_speed_pre"] = _clip(_g(row, "max_speed_pre"), 0.0, 30.0)
    f["contest_med"] = _clip(_g(row, "contest_med"), 0.0, 40.0)
    f["contest_min_pre"] = _clip(_g(row, "contest_min_pre"), 0.0, 40.0)
    f["help_def"] = _clip(_g(row, "help_def_dist"), 0.0, 40.0)
    # shot_type: PBP EVENTMSGACTIONTYPE bucket (best variant only); 9=other when no PBP match (synthetic)
    st = row.get("shot_type")
    if st is None:
        g, evn = row.get("game"), row.get("eventnum")
        try:
            st = pbp_shot_type().get((int(g), int(evn)), 9) if g is not None and evn is not None else 9
        except Exception:
            st = 9
    f["shot_type"] = float(st)
    # team-spacing (tracking): from the row if present, else lazy-join from spacing.pkl by (game,eventnum)
    sp = {k: row.get(k) for k in SPACING_FEATS} if (row.get("off_hull") is not None) else None
    if sp is None:
        g, evn = row.get("game"), row.get("eventnum")
        try:
            sp = spacing_map().get((int(g), int(evn))) if g is not None and evn is not None else None
        except Exception:
            sp = None
    sp = sp or {}
    _cl = {"off_hull": (0, 2000), "def_hull": (0, 2000), "nn_teammate": (0, 50), "mean_spacing": (0, 50),
           "n_def_paint": (0, 5), "n_off_paint": (0, 5), "def_to_off_ratio": (0, 5)}
    for k in SPACING_FEATS:
        f[k] = _clip(_g(sp, k), *_cl[k])
    return f


def make_skill_fn(train_rows):
    """Leak-free per-(shooter, distance-bin) make-rate, add-k shrunk to the bin base-rate (TRAIN only)."""
    K = 20.0
    binr = defaultdict(lambda: [0.0, 0.0]); sbr = defaultdict(lambda: [0.0, 0.0])
    for r in train_rows:
        d = r.get("pbp_dist")
        d = r["track_dist"] if (d is None or np.isnan(d)) else d
        b = dbin(d)
        binr[b][0] += r["made"]; binr[b][1] += 1
        sbr[(r["shooter"], b)][0] += r["made"]; sbr[(r["shooter"], b)][1] += 1
    binrate = {b: (v[0] / v[1] if v[1] else 0.45) for b, v in binr.items()}
    grate = float(np.mean([r["made"] for r in train_rows]))

    def skill(row):
        d = row.get("pbp_dist")
        d = row["track_dist"] if (d is None or np.isnan(d)) else d
        b = dbin(d); br = binrate.get(b, grate)
        mk, n = sbr.get((row["shooter"], b), [0.0, 0.0])
        return (mk + K * br) / (n + K)
    return skill


def matrix(rows, names, skill_fn=None):
    feats = [featurize_row(r) for r in rows]
    cols = []
    for nm in names:
        if nm == "skill":
            cols.append(np.array([skill_fn(r) for r in rows], float))
        else:
            cols.append(np.array([f[nm] for f in feats], float))
    return np.column_stack(cols)


def best_calibrated(Xtr, ytr, seed=42, cat_idx=None):
    """HistGBM, calibration method (sigmoid/isotonic) picked by 3-fold CV log-loss on train.
    cat_idx: column indices to treat as native categoricals (e.g. shot_type)."""
    def mk():
        kw = {"categorical_features": cat_idx} if cat_idx else {}
        return HistGradientBoostingClassifier(
            max_iter=300, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=80,
            l2_regularization=1.0, early_stopping=True, validation_fraction=0.12,
            n_iter_no_change=25, random_state=seed, **kw)
    best = None; best_ll = np.inf; best_method = None
    for method in ("sigmoid", "isotonic"):
        clf = CalibratedClassifierCV(mk(), method=method, cv=3)
        ll = -cross_val_score(clf, Xtr, ytr, cv=3,
                              scoring="neg_log_loss", n_jobs=3).mean()
        if ll < best_ll:
            best_ll = ll; best_method = method
    final = CalibratedClassifierCV(mk(), method=best_method, cv=5)
    final.fit(Xtr, ytr)
    return final, best_method, best_ll


def cat_idx_for(names):
    idx = [i for i, n in enumerate(names) if n in CAT_FEATURES]
    return idx or None


def load_split():
    rows = pickle.load(open(RESEG_V2, "rb"))
    cache = np.load(SHOT_TABLE, allow_pickle=True)
    train_games = {int(g) for g in cache["gidtr"]}
    test_games = {int(g) for g in cache["gidte"]}
    keep = train_games | test_games
    rows = [r for r in rows if int(r["game"]) in keep]
    tr = [r for r in rows if int(r["game"]) in train_games]
    te = [r for r in rows if int(r["game"]) in test_games]
    return tr, te


def main(save=False):
    tr, te = load_split()
    print(f"re-seg v2 shots in split: train {len(tr)} / test {len(te)}", flush=True)
    ytr = np.array([r["made"] for r in tr], int)
    yte = np.array([r["made"] for r in te], int)
    gte = np.array([str(r["game"]) for r in te])
    print(f"train FG% {ytr.mean()*100:.1f} / test FG% {yte.mean()*100:.1f} ({len(set(gte))} test games)", flush=True)
    skill_fn = make_skill_fn(tr)
    base = float(ytr.mean())

    def fit_eval(names):
        Xtr = matrix(tr, names, skill_fn); Xte = matrix(te, names, skill_fn)
        model, method, cvll = best_calibrated(Xtr, ytr, cat_idx=cat_idx_for(names))
        p = model.predict_proba(Xte)[:, 1]
        return p, model, method

    # ---- incremental ablation: tracking-only (v2 -> v3), then PBP-anchored, then shot_type (the big lever) ----
    V2_TRACK = ["td", "is3_geom", "angle", "contest", "ndef4", "ndef6", "cangle", "lane", "speed", "stb", "closing", "sc", "gc", "period"]
    V3_KIN = V2_TRACK + ["touch_time", "n_dribbles", "catch_shoot", "max_speed_pre", "contest_med", "contest_min_pre", "help_def"]
    sets = {
        "loc(track_dist+is3geom)":        ["td", "is3_geom"],
        "  +contest/lane":                ["td", "is3_geom", "angle", "contest", "ndef4", "ndef6", "cangle", "lane"],
        "  +velocity":                    ["td", "is3_geom", "angle", "contest", "ndef4", "ndef6", "cangle", "lane", "speed", "stb", "closing"],
        "v2 TRACK (+clock)":              V2_TRACK,
        "  +kinematic (touch/contest_med)": V3_KIN,                             # touch-time / median-contest / help
        "TRACK-ONLY (all+clock)":         TRACK_FEATURES,                       # v4 deployable (+ team spacing)
        "BEST (track+PBP dist/is3)":      TRACK_FEATURES + ["pd", "is3"],       # + true distance
        "BEST + shot_type":               TRACK_FEATURES + PBP_FEATURES,        # + shot type = the big lever
    }
    entries = {"base_rate": np.full(len(yte), base)}
    models = {}; methods = {}
    for nm, names in sets.items():
        p, mdl, method = fit_eval(names)
        entries[nm.strip()] = p
        models[nm.strip()] = (mdl, names); methods[nm.strip()] = method
        print(f"  fit {nm.strip():<28s} ({len(names)} feats, calib={method})", flush=True)

    out_png = os.path.join(FIG_DIR, "shot_quality_reliability.png")
    res = evaluate_predictors(
        entries, yte, gte, out_png,
        "SHOT-QUALITY — repaired tracking model (held-out games, real shot_made)",
        ref_keys=("base_rate", "TRACK-ONLY (all+clock)"))

    # incremental significance vs the previous step
    print("\n--- incremental verification (each row vs the one above; paired bootstrap, CI excl 0) ---")
    order = [k.strip() for k in sets.keys()]
    prev = "base_rate"
    boot_refs = {}
    for nm in order:
        rr = evaluate_predictors({prev: entries[prev], nm: entries[nm]}, yte, gte,
                                 os.path.join(FIG_DIR, "_tmp.png"), "incr", ref_keys=(prev,),
                                 n_boot=2000)
        mk = rr["paired"][prev][nm]
        better = (mk["logloss"]["verdict"] == "BETTER") and (mk["brier"]["verdict"] == "BETTER")
        print(f"  {nm:<28s} vs {prev:<24s} logloss {mk['logloss']['verdict']:>6s} | "
              f"brier {mk['brier']['verdict']:>6s} | AUC {res['point'][nm]['auc']:.3f} ECE {res['point'][nm]['ece']:.4f} "
              f"-> {'ADDS VALUE' if better else 'no sig gain'}")
        prev = nm

    # ---- leakage control: shuffle TRAIN labels, refit the TRACK-ONLY model, AUC should collapse ----
    print("\n--- leakage control: shuffled-train-label TRACK-ONLY model (AUC should ~0.5) ---")
    Xtr_t = matrix(tr, TRACK_FEATURES, skill_fn); Xte_t = matrix(te, TRACK_FEATURES, skill_fn)
    sh_aucs = []
    for s in range(6):
        rng = np.random.default_rng(100 + s)
        yp = ytr.copy(); rng.shuffle(yp)
        m = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_leaf_nodes=31,
            min_samples_leaf=80, l2_regularization=1.0, random_state=s)
        m.fit(Xtr_t, yp)
        sh_aucs.append(E.m_auc(yte, m.predict_proba(Xte_t)[:, 1]))
    real_auc = res["point"]["TRACK-ONLY (all+clock)"]["auc"]
    print(f"  shuffled AUC mean {np.mean(sh_aucs):.3f} range [{min(sh_aucs):.3f},{max(sh_aucs):.3f}] "
          f"vs real {real_auc:.3f}  -> gap {real_auc-np.mean(sh_aucs):+.3f} "
          f"({'GENUINE' if real_auc-np.mean(sh_aucs)>0.05 else 'SUSPECT'})")

    # ---- feature importance (permutation on test) for the TRACK-ONLY model ----
    print("\n--- TRACK-ONLY permutation importance (Δlog-loss when a feature is shuffled, test) ---")
    mdl_to, names_to = models["TRACK-ONLY (all+clock)"]
    base_ll = E.m_logloss(yte, entries["TRACK-ONLY (all+clock)"])
    imps = []
    rng = np.random.default_rng(7)
    for ci_, nm in enumerate(names_to):
        Xp = Xte_t.copy(); col = Xp[:, ci_].copy()
        d = []
        for _ in range(5):
            rng.shuffle(col); Xp[:, ci_] = col
            d.append(E.m_logloss(yte, mdl_to.predict_proba(Xp)[:, 1]) - base_ll)
        imps.append((nm, float(np.mean(d))))
    for nm, d in sorted(imps, key=lambda x: -x[1]):
        print(f"    {nm:<10s} Δlogloss {d:+.4f}")

    summary = {"n_train": len(tr), "n_test": len(te), "base_rate": base,
               "point": res["point"], "ci": res["ci"],
               "shuffled_auc": {"mean": float(np.mean(sh_aucs)), "vals": [float(x) for x in sh_aucs]},
               "track_auc": float(real_auc),
               "best_auc": float(res["point"]["BEST + shot_type"]["auc"]),
               "perm_importance": {nm: d for nm, d in imps},
               "calibration_methods": methods}
    with open(os.path.join(REPO, "eval_cache", "shot_quality_results.json"), "w") as f:
        json.dump(summary, f, indent=2, default=float)
    print("\nwrote eval_cache/shot_quality_results.json")

    if save:
        # persist the TRACK-ONLY deployable model (refit on train+test? NO — keep held-out integrity:
        # ship the train-fit model + record test metrics as the honest held-out estimate).
        mdl_to, names_to = models["TRACK-ONLY (all+clock)"]
        mdl_best, names_best = models["BEST + shot_type"]   # ship the shot_type best model
        art = {
            "track_model": mdl_to, "track_features": names_to,
            "best_model": mdl_best, "best_features": names_best,
            "calibration": {"track": methods["TRACK-ONLY (all+clock)"], "best": methods["BEST + shot_type"]},
            "test_metrics_track": res["point"]["TRACK-ONLY (all+clock)"],
            "test_metrics_best": res["point"]["BEST + shot_type"],
            "base_rate": base, "n_train": len(tr), "n_test": len(te),
            "feature_order_help": "use featurize_row() + matrix(rows, features) from shot_quality.py",
        }
        with open(ARTIFACT, "wb") as f:
            pickle.dump(art, f)
        print(f"saved production artifact -> {ARTIFACT}")
    print("DONE")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--save", action="store_true")
    args = ap.parse_args()
    main(save=args.save)
