"""
eval_cv.py — train/test-boundary robustness verdict for the skill edge.

Evaluates each K-fold CV agent (trained by run_cv.py) on ITS fold's held-out TEST
games: rate-matched skill vs the trivial "shoot the best 3s" rule, with a
game-level bootstrap 95% CI per fold (same metric as beat2d_skill_ci.py).
Aggregates to: for each config, in how many of K folds the edge is significant
(CI excludes 0), plus across-fold skill mean ± sd and the NBA gap.

Run after run_cv.py has produced converged weights under results_cv/{name}_f{k}/.
Usage: venv/bin/python eval_cv.py
"""
import os, sys, json
import numpy as np
REPO = "/Users/issaahmed/Documents/School/AI4030/RL Project/NBA_Shot_Selection"
os.chdir(REPO); sys.path.insert(0, REPO)
from beat2d_skill_ci import extract, boot_diff          # reuse the exact metric
from beat1_rescore import forward_policy
from utils import load_config, get_device
from environment import NBAShootOrPassEnv, load_and_preprocess_dataset
from dueling_dqn_agent import DuelingDQNAgent
from dqn_agent import DQNAgent

CV_K = 5
OUT = "results_cv"
CONFIGS = [
    ("dueling_sb110",   "dueling"),
    ("dqn_outcome",     "dqn"),
    ("dueling_outcome", "dueling"),
    ("dueling_model",   "dueling"),
    ("dueling_sb090",   "dueling"),
]


def weights_path(name, agent, k):
    rdir = f"{OUT}/{name}_f{k}"
    return f"{rdir}/{'dqn_weights.pth' if agent == 'dqn' else 'dueling_dqn_weights.pth'}"


def main():
    device = get_device()
    results = {}
    fold_cache = {}   # k -> dict(S,pts,gid,order,nba) ; same fold split across all configs
    print(f"{'config':17s} {'fold':>4s} {'shoot%':>6s} {'endPPP':>7s} {'skill':>8s} "
          f"{'95% CI':>20s} {'NBAgap':>8s} {'sig':>4s}")
    print("-" * 86)
    for name, agent in CONFIGS:
        per_fold = []
        for k in range(CV_K):
            wp = weights_path(name, agent, k)
            cpath = f"config_beat2c_cv_{name}_f{k}.yaml"
            if not (os.path.exists(wp) and os.path.exists(cpath)):
                per_fold.append(None)
                continue
            cfg = load_config(cpath)   # carries cv_fold=k -> the fold's held-out test
            if k not in fold_cache:
                _, test = load_and_preprocess_dataset(cfg)
                env = NBAShootOrPassEnv(test, cfg, shot_model=None)
                S, pts, gid, is3, dist, opn, zfg = extract(test, env)
                ptval = np.where(is3 == 1, 3.0, 2.0)
                is3proxy = is3.astype(float) * 1000 + zfg * ptval * np.minimum(opn / 6.0, 1.0)
                fold_cache[k] = dict(S=S, pts=pts, gid=gid,
                                     order=np.argsort(-is3proxy), nba=float(pts.mean()))
            fc = fold_cache[k]
            cls = DQNAgent if agent == "dqn" else DuelingDQNAgent
            ag = cls(cfg, device); ag.load(wp)
            _, act = forward_policy(ag, agent, fc["S"], cfg["network"], device)
            endmask = act == 0
            kk = int(endmask.sum())
            triv = np.zeros(len(fc["pts"]), bool); triv[fc["order"][:kk]] = True
            ePPP = float(fc["pts"][endmask].mean()); tPPP = float(fc["pts"][triv].mean())
            lo, hi, _ = boot_diff(fc["pts"], endmask, triv, fc["gid"])
            sig = lo > 0
            per_fold.append(dict(fold=k, shoot=float(endmask.mean()), endPPP=ePPP,
                                 skill=ePPP - tPPP, lo=lo, hi=hi, sig=bool(sig),
                                 nba_gap=ePPP - fc["nba"]))
            print(f"{name:17s} {k:>4d} {endmask.mean()*100:6.1f} {ePPP:7.3f} {ePPP-tPPP:+8.4f} "
                  f"[{lo:+.4f},{hi:+.4f}] {ePPP-fc['nba']:+8.4f} {'YES' if sig else 'no':>4s}")
        valid = [p for p in per_fold if p]
        sk = np.array([p["skill"] for p in valid]) if valid else np.array([])
        gap = np.array([p["nba_gap"] for p in valid]) if valid else np.array([])
        nsig = int(sum(p["sig"] for p in valid))
        results[name] = dict(
            folds=per_fold, n_folds=len(valid), n_sig=nsig,
            skill_mean=float(sk.mean()) if sk.size else None,
            skill_sd=float(sk.std()) if sk.size else None,
            nba_gap_mean=float(gap.mean()) if gap.size else None,
        )
        if valid:
            print(f"  >> {name}: significant in {nsig}/{len(valid)} folds | "
                  f"skill {sk.mean():+.4f}±{sk.std():.4f} | NBA gap {gap.mean():+.4f}\n")
    json.dump(results, open(f"{OUT}/eval_cv_results.json", "w"), indent=2)
    print("wrote results_cv/eval_cv_results.json")
    print("\nVerdict: for each config, 'significant in N/5 folds' is the boundary-robustness result.")


if __name__ == "__main__":
    main()
