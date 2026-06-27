"""
evaluate_outcomes.py  —  OUTCOME-GROUNDED EVALUATION (replaces circular "EPSA")

WHY THIS EXISTS
---------------
The legacy metric in `evaluate_and_compare.py` ("EPSA") is the cumulative PBRS-shaped
*reward* of a rollout — built from the very `_compute_epv` / `_compute_raw_shoot_reward`
formulas the agent trains on. It never touches a real outcome, so it grades the agent on
its own loss (see NEXT_SESSION_HANDOFF.md §4). This module replaces it with an HONEST
evaluation: every predictor of P(make | pre-shot state) is graded against the real
`shot_made` label on the held-out test games, with game-level bootstrap CIs.

WHAT IT DOES (Step A of the work plan)
--------------------------------------
* Loads the canonical sorted-tail game split via `environment.load_and_preprocess_dataset`
  (NOT test_game_ids.json) — the exact split `pbrs_lr1e4` was evaluated on.
* For every terminal SHOT (action==0) builds a per-shot table: the 9 hand features,
  distance, the reward proxy, the game_id, the real shot_made label, AND the trained
  `pbrs_lr1e4` value head Q[shoot] / shoot-margin.
* Metrics: log-loss, Brier, ECE (10-bin) + reliability diagram, AUC.
* Game-level bootstrap 95% CIs (resample whole test games, 2000x) for each metric, and
  PAIRED bootstrap CIs of the difference vs the base-rate and vs pbrs_lr1e4 (CI excluding
  0 == significant).
* Reference predictors: base-rate constant (train make-rate) and logistic-on-distance.
* Re-scores pbrs_lr1e4 (Q[shoot], Platt-scaled on train) as a first-class entry.
* Caches the per-shot table to eval_cache/shot_table.npz so Step B never reloads the pickle.

REUSE
-----
Importable: `load_eval_data`, the metric fns, `bootstrap_all`, `evaluate_predictors`,
`reliability_diagram`, `FEATS`. Step B (supervised_baselines.py) imports these.

Run:  venv/bin/python evaluate_outcomes.py
"""
import os, sys, json
import numpy as np

REPO = "/Users/issaahmed/Documents/School/AI4030/RL Project/NBA_Shot_Selection"
os.chdir(REPO); sys.path.insert(0, REPO)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score, log_loss, brier_score_loss
from sklearn.linear_model import LogisticRegression

# 9 hand features used throughout (same set as verdict_scripts/ceiling.py)
FEATS = ['distance_to_basket', 'closest_defender_dist', 'is_three_point_zone',
         'ball_handler_zone_fg_pct', 'num_defenders_within_6ft', 'help_defender_dist',
         'best_teammate_openness', 'num_open_teammates', 'shot_clock']

CACHE_DIR = os.path.join(REPO, "eval_cache")
CACHE_PATH = os.path.join(CACHE_DIR, "shot_table.npz")
FIG_DIR = os.path.join(REPO, "verdict_scripts", "figures")
EPS = 1e-6


# ----------------------------------------------------------------------------- metrics
def _clip(p):
    return np.clip(np.asarray(p, dtype=float), EPS, 1 - EPS)


def m_logloss(y, p):
    return log_loss(y, _clip(p), labels=[0, 1])


def m_brier(y, p):
    return brier_score_loss(y, _clip(p))


def m_auc(y, p):
    # roc_auc is symmetric around 0.5; undefined if a resample is single-class
    try:
        return roc_auc_score(y, p)
    except Exception:
        return np.nan


def m_ece(y, p, n_bins=10):
    """Expected Calibration Error, equal-width 10 bins."""
    p = np.asarray(p, dtype=float); y = np.asarray(y, dtype=float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(p, bins) - 1, 0, n_bins - 1)
    N = len(y); ece = 0.0
    for b in range(n_bins):
        m = idx == b
        c = m.sum()
        if c == 0:
            continue
        ece += (c / N) * abs(y[m].mean() - p[m].mean())
    return ece


METRICS = {"logloss": m_logloss, "brier": m_brier, "ece": m_ece, "auc": m_auc}
# lower-is-better flag for "does method beat reference" interpretation
LOWER_BETTER = {"logloss": True, "brier": True, "ece": True, "auc": False}


# ----------------------------------------------------------------------------- data
def load_eval_data(config_name="config_v9_pbrs_lr1e4.yaml", build_rl=True, verbose=True):
    """Returns a dict with train/test per-shot arrays. If build_rl, also scores the
    trained pbrs_lr1e4 value head (Q[shoot], shoot-margin) for every shot."""
    from utils import load_config, get_device
    from environment import NBAShootOrPassEnv, load_and_preprocess_dataset

    config = load_config(config_name)
    if verbose:
        print("loading + splitting dataset (sorted-tail game split)...", flush=True)
    train_poss, test_poss = load_and_preprocess_dataset(config)

    device = get_device()
    env = NBAShootOrPassEnv(test_poss, config, shot_model=None)

    net = None
    if build_rl:
        import torch
        from dueling_dqn_agent import DuelingDQNAgent
        agent = DuelingDQNAgent(config, device)
        agent.load("results_v9/pbrs_lr1e4/dueling_dqn_weights.pth")
        net = agent.online_net
        net.eval()

    def collect(poss_list, tag):
        rows_X, y, gid, dist, proxy, qshoot, qmargin = [], [], [], [], [], [], []
        import torch
        for poss in poss_list:
            t = poss[-1]
            if t.get('action') != 0:
                continue
            rows_X.append([float(t.get(f, 0.0) or 0.0) for f in FEATS])
            y.append(1 if t.get('shot_made') else 0)
            gid.append(str(t.get('game_id', poss[0].get('game_id', 'unknown'))))
            dist.append(float(t.get('distance_to_basket', np.nan)))
            zfg = t.get('ball_handler_zone_fg_pct', 0.40) or 0.40
            cd = t.get('closest_defender_dist', 6.0) or 6.0
            proxy.append(float(zfg) * min(float(cd) / 6.0, 1.0))
            if build_rl:
                state = env._build_state(t)
                st = torch.tensor(state, dtype=torch.float32).unsqueeze(0).to(device)
                with torch.no_grad():
                    q = net(st).cpu().numpy().ravel()
                qshoot.append(float(q[0]))
                qmargin.append(float(q[0] - np.max(q[1:])))
        if verbose:
            print(f"  {tag}: {len(y)} shots, FG%={np.mean(y)*100:.2f}", flush=True)
        return dict(
            X=np.array(rows_X, dtype=np.float32),
            y=np.array(y, dtype=np.int32),
            gid=np.array(gid),
            dist=np.array(dist, dtype=np.float32),
            proxy=np.array(proxy, dtype=np.float32),
            qshoot=np.array(qshoot, dtype=np.float32) if build_rl else None,
            qmargin=np.array(qmargin, dtype=np.float32) if build_rl else None,
        )

    return {"config": config, "train": collect(train_poss, "train"),
            "test": collect(test_poss, "test"), "feats": FEATS}


def save_cache(data):
    os.makedirs(CACHE_DIR, exist_ok=True)
    tr, te = data["train"], data["test"]
    np.savez_compressed(
        CACHE_PATH,
        feats=np.array(FEATS),
        Xtr=tr["X"], ytr=tr["y"], gidtr=tr["gid"], disttr=tr["dist"],
        proxytr=tr["proxy"], qshoottr=tr["qshoot"], qmargintr=tr["qmargin"],
        Xte=te["X"], yte=te["y"], gidte=te["gid"], distte=te["dist"],
        proxyte=te["proxy"], qshootte=te["qshoot"], qmarginte=te["qmargin"],
    )
    print(f"cached per-shot table -> {CACHE_PATH}")


def load_cache():
    z = np.load(CACHE_PATH, allow_pickle=True)
    feats = list(z["feats"])
    train = dict(X=z["Xtr"], y=z["ytr"], gid=z["gidtr"], dist=z["disttr"],
                 proxy=z["proxytr"], qshoot=z["qshoottr"], qmargin=z["qmargintr"])
    test = dict(X=z["Xte"], y=z["yte"], gid=z["gidte"], dist=z["distte"],
                proxy=z["proxyte"], qshoot=z["qshootte"], qmargin=z["qmarginte"])
    return {"train": train, "test": test, "feats": feats}


# ----------------------------------------------------------------------------- bootstrap
def bootstrap_all(entries, y, gid, n=2000, seed=42):
    """Game-level bootstrap. `entries`: dict name->test_prob array (same length as y).
    Resample whole games with replacement n times. Returns per-metric arrays of shape
    (n, n_entries) so callers can derive single CIs (percentiles per column) and paired
    diff CIs (percentiles of column_A - column_B)."""
    y = np.asarray(y)
    games = np.array(sorted(set(gid.tolist())))
    idx_by_game = {g: np.where(gid == g)[0] for g in games}
    names = list(entries.keys())
    P = {nm: np.asarray(entries[nm], dtype=float) for nm in names}
    rng = np.random.default_rng(seed)
    out = {mk: np.empty((n, len(names)), dtype=float) for mk in METRICS}
    for b in range(n):
        sample = rng.choice(games, size=len(games), replace=True)
        idx = np.concatenate([idx_by_game[g] for g in sample])
        yb = y[idx]
        for j, nm in enumerate(names):
            pb = P[nm][idx]
            for mk, fn in METRICS.items():
                out[mk][b, j] = fn(yb, pb)
    return {"names": names, "dist": out, "n": n}


def ci(arr):
    a = arr[~np.isnan(arr)]
    return float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))


# ----------------------------------------------------------------------------- reporting
def reliability_diagram(entries, y, out_png, title, n_bins=10):
    y = np.asarray(y, dtype=float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    centers = (bins[:-1] + bins[1:]) / 2
    plt.figure(figsize=(7, 7))
    plt.plot([0, 1], [0, 1], "k--", lw=1, label="perfect calibration")
    for nm, p in entries.items():
        p = np.asarray(p, dtype=float)
        idx = np.clip(np.digitize(p, bins) - 1, 0, n_bins - 1)
        xs, ys = [], []
        for b in range(n_bins):
            m = idx == b
            if m.sum() < 30:
                continue
            xs.append(p[m].mean()); ys.append(y[m].mean())
        plt.plot(xs, ys, "o-", ms=4, lw=1.4, label=nm)
    plt.xlabel("mean predicted P(make)")
    plt.ylabel("observed make frequency")
    plt.title(title)
    plt.legend(fontsize=8, loc="upper left")
    plt.xlim(0, 1); plt.ylim(0, 1)
    plt.grid(alpha=0.3)
    os.makedirs(os.path.dirname(out_png), exist_ok=True)
    plt.savefig(out_png, dpi=130, bbox_inches="tight")
    plt.close()
    print(f"reliability diagram -> {out_png}")


def evaluate_predictors(entries, y, gid, out_png, title,
                        ref_keys=("base_rate", "pbrs_lr1e4"), n_boot=2000, seed=42):
    """Full report: point metrics + game-level CIs + paired diffs vs each ref_key.
    Returns a results dict (also suitable for JSON dump)."""
    y = np.asarray(y)
    names = list(entries.keys())
    base = float(y.mean())
    print(f"\n{'='*92}\n{title}\n{'='*92}")
    print(f"test shots={len(y)}  realized FG%={base*100:.2f}  (n_games={len(set(gid.tolist()))})\n")

    # point estimates
    point = {}
    for nm in names:
        p = entries[nm]
        point[nm] = {mk: float(fn(y, p)) for mk, fn in METRICS.items()}

    boot = bootstrap_all(entries, y, gid, n=n_boot, seed=seed)
    cis = {nm: {} for nm in names}
    for mk in METRICS:
        col = boot["dist"][mk]
        for j, nm in enumerate(names):
            cis[nm][mk] = ci(col[:, j])

    # table
    hdr = f"{'predictor':<26s} {'logloss':>20s} {'brier':>20s} {'ECE':>16s} {'AUC':>18s}"
    print(hdr); print("-" * len(hdr))
    for nm in names:
        row = f"{nm:<26s}"
        for mk in ("logloss", "brier", "ece", "auc"):
            lo, hi = cis[nm][mk]
            row += f"  {point[nm][mk]:.4f}[{lo:.4f},{hi:.4f}]".rjust(20 if mk in ('logloss','brier') else (16 if mk=='ece' else 18))
        print(row)

    # paired diffs vs each reference
    paired = {}
    for ref in ref_keys:
        if ref not in names:
            continue
        jref = names.index(ref)
        print(f"\n--- paired game-level bootstrap: (predictor − {ref}); CI excluding 0 == significant ---")
        paired[ref] = {}
        for nm in names:
            if nm == ref:
                continue
            j = names.index(nm)
            paired[ref][nm] = {}
            cells = []
            for mk in ("logloss", "brier", "ece", "auc"):
                d = boot["dist"][mk][:, j] - boot["dist"][mk][:, jref]
                dlo, dhi = ci(d)
                point_d = point[nm][mk] - point[ref][mk]
                excl0 = (dlo > 0) or (dhi < 0)
                better = (point_d < 0) if LOWER_BETTER[mk] else (point_d > 0)
                sig = "SIG" if excl0 else "tie"
                verdict = (("BETTER" if better else "WORSE") if excl0 else "~tie")
                paired[ref][nm][mk] = dict(diff=point_d, ci=[dlo, dhi], excludes_zero=excl0,
                                           verdict=verdict)
                cells.append(f"{mk}: {point_d:+.4f}[{dlo:+.4f},{dhi:+.4f}] {sig:>3s}/{verdict}")
            print(f"  {nm:<24s} " + " | ".join(cells))

    reliability_diagram(entries, y, out_png, title)
    return {"title": title, "n_shots": int(len(y)), "base_rate": base,
            "point": point, "ci": cis, "paired": paired, "n_boot": n_boot}


# ----------------------------------------------------------------------------- Step A driver
def main():
    data = load_eval_data(build_rl=True)
    save_cache(data)
    tr, te = data["train"], data["test"]

    # ---- build the Step-A entries (predictors of P(make|state)) ----
    base = float(tr["y"].mean())  # train make-rate; honest constant predictor
    entries = {}
    entries["base_rate"] = np.full(len(te["y"]), base, dtype=float)

    # logistic-on-distance reference
    lr_d = LogisticRegression(max_iter=1000).fit(tr["dist"].reshape(-1, 1), tr["y"])
    entries["logistic_distance"] = lr_d.predict_proba(te["dist"].reshape(-1, 1))[:, 1]

    # reward proxy implied make-prob (the quantity the RL system maximizes), informational
    # proxy is an EV (points), not a probability; scale to [0,1] only for a calibration view
    entries["reward_proxy_raw"] = np.clip(te["proxy"] / 3.0, EPS, 1 - EPS)

    # pbrs_lr1e4 Q[shoot], Platt-scaled on TRAIN -> P(make)  (first-class entry)
    platt = LogisticRegression(max_iter=1000).fit(tr["qshoot"].reshape(-1, 1), tr["y"])
    entries["pbrs_lr1e4"] = platt.predict_proba(te["qshoot"].reshape(-1, 1))[:, 1]

    out_png = os.path.join(FIG_DIR, "stepA_reliability.png")
    results = evaluate_predictors(entries, te["y"], te["gid"], out_png,
                                  "STEP A — Outcome-grounded evaluation (held-out 127 test games, real shot_made)")

    with open(os.path.join(REPO, "eval_cache", "stepA_results.json"), "w") as f:
        json.dump(results, f, indent=2)
    print("\nwrote eval_cache/stepA_results.json")
    print("DONE")


if __name__ == "__main__":
    main()
