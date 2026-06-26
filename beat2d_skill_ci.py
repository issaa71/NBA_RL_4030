"""
beat2d_skill_ci.py — is the agent's selection skill over the BEST trivial rule significant?

Beat 2D verify showed the v2-retrained agents beat NBA (+0.24) and beat the strongest trivial
selector ("shoot the best threes" = is3>proxy at matched rate) by a small +0.04-0.06. Here we
test whether that increment is statistically real:

  Fix E = the agent's endorsed shot set, and T = the top-|E| shots by is3>proxy (same size).
  skill = mean(pts | E) - mean(pts | T).
  Game-level bootstrap (resample whole games) => 95% CI on skill. CI excluding 0 => real edge.

Usage: venv/bin/python beat2d_skill_ci.py [weights...]  (defaults to the 61K backups)
"""
import os, sys
import numpy as np
REPO = "/Users/issaahmed/Documents/School/AI4030/RL Project/NBA_Shot_Selection"
os.chdir(REPO); sys.path.insert(0, REPO)
import torch
from beat1_rescore import forward_policy
from utils import load_config, get_device
from environment import NBAShootOrPassEnv, load_and_preprocess_dataset
from dueling_dqn_agent import DuelingDQNAgent
from dqn_agent import DQNAgent

AGENTS = [
    ("dueling_outcome@61k", "dueling", "results_beat2c/dueling_outcome/weights_61k.pth", DuelingDQNAgent),
    ("dqn_outcome@61k", "dqn", "results_beat2c/dqn_outcome/weights_61k.pth", DQNAgent),
]


def extract(poss, env):
    S, pts, gid, is3, dist, opn, zfg = [], [], [], [], [], [], []
    for p in poss:
        t = p[-1]
        if t.get("action") != 0:
            continue
        S.append(env._build_state(t))
        m = 1 if t.get("shot_made") else 0
        three = 1 if (t.get("is_three_point_zone") or 0) else 0
        is3.append(three); pts.append(m * (3.0 if three else 2.0))
        gid.append(str(t.get("game_id", "unk")))
        dd = t.get("distance_to_basket", 25.0); dd = 25.0 if (dd is None or not np.isfinite(dd)) else float(dd)
        cd = t.get("closest_defender_dist", 6.0); cd = 6.0 if (cd is None or not np.isfinite(cd)) else float(cd)
        zf = t.get("ball_handler_zone_fg_pct", 0.40); zf = 0.40 if (zf is None or not np.isfinite(zf)) else float(zf)
        dist.append(dd); opn.append(cd); zfg.append(zf)
    return (np.asarray(S, np.float32), np.asarray(pts), np.asarray(gid),
            np.asarray(is3), np.asarray(dist), np.asarray(opn), np.asarray(zfg))


def boot_diff(pts, idxE, idxT, gid, n=4000, seed=42):
    """Game-level bootstrap of mean(pts|E) - mean(pts|T). Sets are boolean masks."""
    games = np.array(sorted(set(gid.tolist())))
    by = {g: np.where(gid == g)[0] for g in games}
    rng = np.random.default_rng(seed)
    diffs = np.empty(n)
    for b in range(n):
        samp = rng.choice(games, len(games), replace=True)
        idx = np.concatenate([by[g] for g in samp])
        e = idxE[idx]; t = idxT[idx]
        diffs[b] = (pts[idx][e].mean() if e.any() else np.nan) - (pts[idx][t].mean() if t.any() else np.nan)
    d = diffs[~np.isnan(diffs)]
    return float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5)), float(np.mean(d))


def main():
    device = get_device()
    weights = sys.argv[1:]
    def _cls(w):
        b = os.path.basename(w)  # dueling_dqn_weights.pth | dqn_weights.pth | bcq_weights.pth
        atype = "dqn" if b.startswith("dqn") else "dueling"
        return (os.path.basename(os.path.dirname(w)), atype, w,
                DQNAgent if atype == "dqn" else DuelingDQNAgent)
    agents = AGENTS if not weights else [_cls(w) for w in weights]
    cfg = load_config(os.environ.get("BEAT2D_CONFIG", "config_beat2c_base.yaml"))
    _, test = load_and_preprocess_dataset(cfg)
    env = NBAShootOrPassEnv(test, cfg, shot_model=None)
    S, pts, gid, is3, dist, opn, zfg = extract(test, env)
    nba = float(pts.mean())
    ptval = np.where(is3 == 1, 3.0, 2.0)
    is3proxy = is3.astype(float) * 1000 + zfg * ptval * np.minimum(opn / 6.0, 1.0)
    order_triv = np.argsort(-is3proxy)
    print(f"test shots={len(pts)}  NBA PPP={nba:.4f}\n")
    print(f"{'agent':22s} {'shoot%':>6s} {'end.PPP':>8s} {'trivPPP':>8s} {'skill':>8s} {'skill 95% CI':>20s} {'verdict':>10s}")
    print("-" * 92)
    for name, atype, wpath, cls in agents:
        ag = cls(cfg, device); ag.load(wpath)
        _, act = forward_policy(ag, atype, S, cfg["network"], device)
        endmask = act == 0
        k = int(endmask.sum())
        trivmask = np.zeros(len(pts), bool); trivmask[order_triv[:k]] = True
        ePPP = pts[endmask].mean(); tPPP = pts[trivmask].mean()
        lo, hi, mean = boot_diff(pts, endmask, trivmask, gid)
        sig = "REAL" if lo > 0 else ("worse" if hi < 0 else "~tie")
        print(f"{name:22s} {endmask.mean()*100:6.1f} {ePPP:8.4f} {tPPP:8.4f} {ePPP-tPPP:+8.4f} "
              f"[{lo:+.4f},{hi:+.4f}] {sig:>10s}")
    print("\nskill = endorsed PPP - (top-|E| by is3>proxy) PPP, same set size. CI excludes 0 => significant edge")
    print("over the strongest one-line 'shoot the best threes' rule.")


if __name__ == "__main__":
    main()
