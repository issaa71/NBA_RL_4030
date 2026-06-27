"""
beat2d_skill_folds.py — within-held-out-test robustness of the skill edge.

The agents in results_beat2c/ were trained on the sorted-tail TRAIN games; the
only games truly held out from them are the last-20% sorted TEST games. A valid
*boundary-varying* multi-split would require RETRAINING one agent per fold (the
training set changes), so a naive "eval on K random splits" is invalid — it would
score each agent partly on its own training games.

What this script DOES (cheap + valid): hold each trained agent FIXED and ask
whether its rate-matched skill edge over the trivial "shoot the best 3s" rule is
BROAD across disjoint subsets of the held-out test, or CONCENTRATED in a few
games. For each config and each of K disjoint held-out game folds (over several
fold-assignment seeds), recompute the rate-matched skill WITHIN the fold:
    skill_fold = mean(pts | endorsed ∩ fold) - mean(pts | top-|E∩fold| trivial ∩ fold)
A consistently positive per-fold skill => not concentrated / not partition-lucky.

This complements (does not replace) the game-bootstrap CI in beat2d_skill_ci.py,
and it does NOT address train/test-boundary luck (that needs retraining).

Usage: venv/bin/python beat2d_skill_folds.py
"""
import os, sys, json
import numpy as np
REPO = "/Users/issaahmed/Documents/School/AI4030/RL Project/NBA_Shot_Selection"
os.chdir(REPO); sys.path.insert(0, REPO)
from beat2d_skill_ci import extract
from beat1_rescore import forward_policy
from utils import load_config, get_device
from environment import NBAShootOrPassEnv, load_and_preprocess_dataset
from dueling_dqn_agent import DuelingDQNAgent
from dqn_agent import DQNAgent

CONFIGS = [
    ("dueling_sb110",   "dueling", "results_beat2c/dueling_sb110/dueling_dqn_weights.pth"),
    ("dqn_outcome",     "dqn",     "results_beat2c/dqn_outcome/dqn_weights.pth"),
    ("dueling_outcome", "dueling", "results_beat2c/dueling_outcome/dueling_dqn_weights.pth"),
    ("dueling_model",   "dueling", "results_beat2c/dueling_model/dueling_dqn_weights.pth"),
    ("dueling_sb090",   "dueling", "results_beat2c/dueling_sb090/dueling_dqn_weights.pth"),
]
K = 5
SEEDS = [0, 1, 2]   # fold-assignment seeds, to check partition-insensitivity


def fold_skill(pts, is3proxy, endmask, gid, fold_games):
    """Rate-matched skill within one fold (a subset of held-out games)."""
    inf = np.isin(gid, fold_games)
    e = endmask & inf
    k = int(e.sum())
    if k == 0:
        return np.nan
    fold_idx = np.where(inf)[0]
    order = fold_idx[np.argsort(-is3proxy[fold_idx])]   # top trivial WITHIN the fold
    t = np.zeros(len(pts), bool); t[order[:k]] = True
    return float(pts[e].mean() - pts[t].mean())


def main():
    device = get_device()
    cfg = load_config("config_beat2c_base.yaml")
    _, test = load_and_preprocess_dataset(cfg)
    env = NBAShootOrPassEnv(test, cfg, shot_model=None)
    S, pts, gid, is3, dist, opn, zfg = extract(test, env)
    ptval = np.where(is3 == 1, 3.0, 2.0)
    is3proxy = is3.astype(float) * 1000 + zfg * ptval * np.minimum(opn / 6.0, 1.0)
    games = np.array(sorted(set(gid.tolist())))
    print(f"held-out test: {len(pts)} shots across {len(games)} games | "
          f"K={K} disjoint folds x {len(SEEDS)} seeds = {K*len(SEEDS)} fold-estimates/config\n")

    out = {}
    print(f"{'config':17s} {'full skill':>10s} {'fold mean±sd':>14s} {'pos/all':>8s} "
          f"{'min':>8s} {'per-fold (seed0)':>34s}")
    print("-" * 104)
    for name, atype, wpath in CONFIGS:
        cls = DQNAgent if atype == "dqn" else DuelingDQNAgent
        ag = cls(cfg, device); ag.load(wpath)
        _, act = forward_policy(ag, atype, S, cfg["network"], device)
        endmask = act == 0
        k = int(endmask.sum())
        order = np.argsort(-is3proxy); triv = np.zeros(len(pts), bool); triv[order[:k]] = True
        full_skill = float(pts[endmask].mean() - pts[triv].mean())

        all_sk, seed0 = [], None
        for seed in SEEDS:
            rng = np.random.default_rng(seed)
            perm = rng.permutation(len(games))
            fold_of = {games[perm[i]]: i % K for i in range(len(games))}
            assign = np.array([fold_of[g] for g in games])
            sk = np.array([fold_skill(pts, is3proxy, endmask, gid, games[assign == f]) for f in range(K)])
            all_sk.append(sk)
            if seed == 0:
                seed0 = sk
        flat = np.concatenate(all_sk)
        valid = flat[~np.isnan(flat)]
        pos, tot = int((valid > 0).sum()), int(valid.size)
        out[name] = dict(
            full_skill=round(full_skill, 4),
            fold_mean=round(float(valid.mean()), 4), fold_sd=round(float(valid.std()), 4),
            fold_min=round(float(valid.min()), 4), fold_max=round(float(valid.max()), 4),
            pos_folds=pos, total_folds=tot,
            folds_seed0=[None if np.isnan(x) else round(float(x), 4) for x in seed0],
        )
        s0 = " ".join(f"{x:+.3f}" for x in seed0)
        print(f"{name:17s} {full_skill:+10.4f} {valid.mean():+7.3f}±{valid.std():.3f} "
              f"{pos:>3d}/{tot:<3d} {valid.min():+8.3f}   [{s0}]")

    with open("results_beat2c/beat2d_skill_folds.json", "w") as f:
        json.dump(out, f, indent=2)
    print("\nwrote results_beat2c/beat2d_skill_folds.json")
    print("Read: pos/all near total + fold mean ~ full skill => the edge is broad across disjoint")
    print("held-out games (not concentrated). It does NOT test train/test-boundary luck (needs retraining).")


if __name__ == "__main__":
    main()
