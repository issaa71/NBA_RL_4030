"""
improve.py — systematic A/B search for shot-quality improvements (literature-grounded).

Tests, against the current model (TRACK 0.647 / BEST 0.672), feature + method ideas from the NBA
shot-quality literature and the repo audit:
  - shot TYPE (PBP EVENTMSGACTIONTYPE; jumper/layup/driving/pullup/floater/hook/stepback/dunk/fadeaway/tip)
    -- recorded on makes AND misses, so NOT leaky -- the single biggest known make-rate prior.
  - touch time / catch-and-shoot / dribbles (v3 tracking; the label-safe "assisted" signal).
  - MEDIAN defender distance over the pre-shot window (contest_med) + help-defender distance.
  - train-only shooter skill prior (zone FG%, leak-free).
  - monotonic constraints (P decreasing in distance, increasing in defender distance) -- fixes floaters.

Everything is fit on the v3 re-seg (base features identical to v2) and graded on the SAME held-out games,
with paired game-level bootstrap vs the chosen baseline. AUC is calibration-invariant, so the search fits
raw HistGBM (fast); winners get the full calibrated treatment in shot_quality.py.

Run: venv/bin/python improve.py
"""
import os, sys, re, csv, json, pickle
import numpy as np
from collections import defaultdict

REPO = "/Users/issaahmed/Documents/School/AI4030/RL Project/NBA_Shot_Selection"
os.chdir(REPO); sys.path.insert(0, REPO)
csv.field_size_limit(10**7)
from sklearn.ensemble import HistGradientBoostingClassifier
import shot_quality as SQ
import evaluate_outcomes as E

RESEG_V3 = os.path.join(REPO, "eval_cache", "reseg_shots_v3.pkl")
PBP = os.path.join(REPO, "pbp_2015_16.csv")

# EVENTMSGACTIONTYPE -> coarse shot-type bucket (codes from the repo audit)
TYPE_BUCKET = {1: 0, 79: 1, 80: 2, 63: 3, 47: 3, 58: 3, 86: 2,        # jumper, pullup, stepback, fade/turn
               5: 4, 42: 4, 6: 4, 41: 4, 44: 4, 99: 4,                 # layup/driving
               78: 5, 74: 5, 75: 5, 76: 5,                             # floater
               3: 6, 96: 6,                                            # hook
               7: 7, 9: 7, 50: 7, 51: 7, 52: 7,                        # dunk
               97: 8, 72: 8, 73: 8}                                    # tip/putback
N_TYPE = 10  # 0-8 + 9=other


def parse_pbp_extra(keep):
    """{(game_int, eventnum): (shot_type_bucket, score_margin)} for shot events in keep games."""
    out = {}
    with open(PBP, newline="") as f:
        for row in csv.DictReader(f):
            if row.get("EVENTMSGTYPE") not in ("1", "2"):
                continue
            try:
                g = int(row["GAME_ID"]); evn = int(row["EVENTNUM"])
            except Exception:
                continue
            if g not in keep:
                continue
            try:
                at = int(row.get("EVENTMSGACTIONTYPE") or -1)
            except Exception:
                at = -1
            bucket = TYPE_BUCKET.get(at, 9)
            sm = row.get("SCOREMARGIN")
            try:
                sm = 0.0 if (sm in (None, "", "TIE")) else float(sm)
            except Exception:
                sm = 0.0
            out[(g, evn)] = (bucket, sm)
    return out


def load_v3_split():
    rows = pickle.load(open(RESEG_V3, "rb"))
    cache = np.load(os.path.join(REPO, "eval_cache", "shot_table.npz"), allow_pickle=True)
    train_games = {int(g) for g in cache["gidtr"]}; test_games = {int(g) for g in cache["gidte"]}
    keep = train_games | test_games
    rows = [r for r in rows if int(r["game"]) in keep]
    extra = parse_pbp_extra(keep)
    for r in rows:
        st, sm = extra.get((int(r["game"]), r["eventnum"]), (9, 0.0))
        r["shot_type"] = st; r["score_margin"] = sm
    tr = [r for r in rows if int(r["game"]) in train_games]
    te = [r for r in rows if int(r["game"]) in test_games]
    return tr, te


def make_skill(train_rows):
    """Train-only per-(shooter, dist-bin) make rate, add-k shrunk to bin base-rate. Leak-free."""
    K = 25.0
    BINS = [0, 3, 6, 10, 14, 18, 22, 24, 27, 100]
    def dbin(d):
        for i in range(len(BINS) - 1):
            if BINS[i] <= d < BINS[i + 1]:
                return i
        return len(BINS) - 2
    binr = defaultdict(lambda: [0.0, 0.0]); sbr = defaultdict(lambda: [0.0, 0.0])
    for r in train_rows:
        d = r["pbp_dist"] if not np.isnan(r["pbp_dist"]) else r["track_dist"]
        b = dbin(d); binr[b][0] += r["made"]; binr[b][1] += 1
        sbr[(r["shooter"], b)][0] += r["made"]; sbr[(r["shooter"], b)][1] += 1
    binrate = {b: (v[0] / v[1] if v[1] else 0.45) for b, v in binr.items()}
    grate = float(np.mean([r["made"] for r in train_rows]))
    def skill(r):
        d = r["pbp_dist"] if not np.isnan(r["pbp_dist"]) else r["track_dist"]
        b = dbin(d); br = binrate.get(b, grate)
        mk, n = sbr.get((r["shooter"], b), [0.0, 0.0])
        return (mk + K * br) / (n + K)
    return skill


def featurize(r, skill_fn):
    f = dict(SQ.featurize_row(r))  # base 14 + pd + is3 (clipped)
    f["touch_time"] = SQ._clip(_g(r, "touch_time"), 0, 8)
    f["n_dribbles"] = SQ._clip(_g(r, "n_dribbles"), 0, 20)
    f["catch_shoot"] = _g(r, "catch_shoot")
    f["contest_med"] = SQ._clip(_g(r, "contest_med"), 0, 40)
    f["contest_min_pre"] = SQ._clip(_g(r, "contest_min_pre"), 0, 40)
    f["max_speed_pre"] = SQ._clip(_g(r, "max_speed_pre"), 0, 30)
    f["help_def"] = SQ._clip(_g(r, "help_def_dist"), 0, 40)
    f["shot_type"] = float(r.get("shot_type", 9))
    f["margin"] = SQ._clip(_g(r, "score_margin"), -40, 40)
    f["skill"] = skill_fn(r)
    return f


def _g(r, k):
    v = r.get(k, np.nan)
    return float(v) if v is not None else np.nan


# monotone direction per feature (-1 P decreases as feature rises, +1 increases, 0 none)
MONO = {"td": -1, "pd": -1, "contest": +1, "contest_med": +1, "contest_min_pre": +1, "help_def": +1,
        "lane": +1, "ndef4": -1, "ndef6": -1, "skill": +1}


def matrix(rows, names, skill_fn):
    F = [featurize(r, skill_fn) for r in rows]
    return np.column_stack([np.array([f[n] for f in F], float) for n in names])


def fit_auc(tr, te, names, skill_fn, mono=False, cat=None):
    Xtr = matrix(tr, names, skill_fn); ytr = np.array([r["made"] for r in tr], int)
    Xte = matrix(te, names, skill_fn); yte = np.array([r["made"] for r in te], int)
    kw = {}
    if mono:
        kw["monotonic_cst"] = [MONO.get(n, 0) for n in names]
    if cat is not None:
        kw["categorical_features"] = [i for i, n in enumerate(names) if n in cat]
    m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=31,
        min_samples_leaf=80, l2_regularization=1.0, early_stopping=True, validation_fraction=0.12,
        n_iter_no_change=25, random_state=0, **kw)
    m.fit(Xtr, ytr)
    p = m.predict_proba(Xte)[:, 1]
    return p, E.m_auc(yte, p), E.m_logloss(yte, p), E.m_ece(yte, p)


def paired(pa, pb, yte, gte, n=1500):
    """bootstrap CI of AUC(pb) - AUC(pa); returns (diff, lo, hi)."""
    games = np.array(sorted(set(gte.tolist()))); idxg = {g: np.where(gte == g)[0] for g in games}
    rng = np.random.default_rng(1)
    d = []
    for _ in range(n):
        s = rng.choice(games, len(games), True); idx = np.concatenate([idxg[g] for g in s])
        d.append(E.m_auc(yte[idx], pb[idx]) - E.m_auc(yte[idx], pa[idx]))
    d = np.array(d)
    return float(E.m_auc(yte, pb) - E.m_auc(yte, pa)), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def main():
    tr, te = load_v3_split()
    yte = np.array([r["made"] for r in te], int); gte = np.array([str(r["game"]) for r in te])
    skill = make_skill(tr)
    print(f"v3 split: train {len(tr)} / test {len(te)} ({len(set(gte))} games), test FG% {yte.mean()*100:.1f}\n")

    TRACK = SQ.TRACK_FEATURES
    BEST = SQ.TRACK_FEATURES + ["pd", "is3"]

    experiments = [
        ("TRACK baseline (v2 feats)", TRACK, False, None),
        ("TRACK + contest_med/help", TRACK + ["contest_med", "contest_min_pre", "help_def"], False, None),
        ("TRACK + touch/dribble/c&s", TRACK + ["touch_time", "n_dribbles", "catch_shoot"], False, None),
        ("TRACK + max_speed_pre", TRACK + ["max_speed_pre"], False, None),
        ("TRACK + skill", TRACK + ["skill"], False, None),
        ("TRACK + ALL-new", TRACK + ["contest_med", "contest_min_pre", "help_def", "touch_time", "n_dribbles", "catch_shoot", "max_speed_pre", "skill"], False, None),
        ("TRACK + ALL-new + MONO", TRACK + ["contest_med", "contest_min_pre", "help_def", "touch_time", "n_dribbles", "catch_shoot", "max_speed_pre", "skill"], True, None),
        ("---", None, False, None),
        ("BEST baseline (v2 feats)", BEST, False, None),
        ("BEST + shot_type", BEST + ["shot_type"], False, ["shot_type"]),
        ("BEST + skill", BEST + ["skill"], False, None),
        ("BEST + contest_med/help", BEST + ["contest_med", "contest_min_pre", "help_def"], False, None),
        ("BEST + touch/c&s", BEST + ["touch_time", "n_dribbles", "catch_shoot"], False, None),
        ("BEST + shot_type + skill", BEST + ["shot_type", "skill"], False, ["shot_type"]),
        ("BEST + ALL-new", BEST + ["shot_type", "skill", "contest_med", "contest_min_pre", "help_def", "touch_time", "n_dribbles", "catch_shoot", "max_speed_pre"], False, ["shot_type"]),
        ("BEST + ALL-new + MONO", BEST + ["shot_type", "skill", "contest_med", "contest_min_pre", "help_def", "touch_time", "n_dribbles", "catch_shoot", "max_speed_pre"], True, ["shot_type"]),
    ]
    results = {}; base_track = base_best = None
    print(f"{'experiment':<32s} {'AUC':>7s} {'logloss':>8s} {'ECE':>7s}  vs-baseline ΔAUC [95% CI]")
    print("-" * 92)
    for name, names, mono, cat in experiments:
        if names is None:
            print("-" * 92); continue
        p, auc, ll, ece = fit_auc(tr, te, names, skill, mono=mono, cat=cat)
        results[name] = (p, auc, ll, ece)
        base = base_best if name.startswith("BEST") else base_track
        tag = ""
        if base is None:
            if name.startswith("TRACK"): base_track = p
            else: base_best = p
        else:
            d, lo, hi = paired(base, p, yte, gte)
            sig = "SIG+" if lo > 0 else ("SIG-" if hi < 0 else "ns")
            tag = f"  {d:+.4f} [{lo:+.4f},{hi:+.4f}] {sig}"
        print(f"{name:<32s} {auc:>7.4f} {ll:>8.4f} {ece:>7.4f}{tag}")
    json.dump({k: {"auc": v[1], "logloss": v[2], "ece": v[3]} for k, v in results.items()},
              open(os.path.join(REPO, "eval_cache", "improve_results.json"), "w"), indent=2)
    print("\nwrote eval_cache/improve_results.json")


if __name__ == "__main__":
    main()
