"""
beat2d_verify.py — adversarial check on the Beat-2D "real selector" agents.

Beat 2D found the v2-retrained dqn_outcome/dueling_outcome out-select NBA (+0.24 gap, holdout
ok) but only marginally beat the 'shoot every 3' floor. This is exactly the Beat-1 trap (the
sb* configs were just the 3-point multiplier). So the decisive test, per pre-registration:

  Does the agent beat the BEST trivial one-line selector AT THE SAME SHOOT RATE?
  skill = agent_endorsed_gap - max_feature( top-r% selector gap ),
  where the trivial proxy NOW INCLUDES the points multiplier (the term I wrongly omitted in
  beat1_verify): proxy_pts = zone_fg * points * contest.

skill > 0 with margin => genuine learned selection beyond any feature threshold.
skill ~ 0           => the 'selection' is just the trivial rule (e.g. shoot threes).

Also profiles WHAT each agent endorses (is3 share, FG% by is3, distance) for basketball-sense.
Runs on the 61K-episode backup weights (weights_61k.pth) — preliminary; re-run on 100K later.

Run: venv/bin/python beat2d_verify.py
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
    S, pts, gid, is3, dist, opn, zfg, made = [], [], [], [], [], [], [], []
    for p in poss:
        t = p[-1]
        if t.get("action") != 0:
            continue
        S.append(env._build_state(t))
        m = 1 if t.get("shot_made") else 0
        three = 1 if (t.get("is_three_point_zone") or 0) else 0
        made.append(m); is3.append(three)
        pts.append(m * (3.0 if three else 2.0))
        gid.append(str(t.get("game_id", "unk")))
        dd = t.get("distance_to_basket", 25.0); dd = 25.0 if (dd is None or not np.isfinite(dd)) else float(dd)
        cd = t.get("closest_defender_dist", 6.0); cd = 6.0 if (cd is None or not np.isfinite(cd)) else float(cd)
        zf = t.get("ball_handler_zone_fg_pct", 0.40); zf = 0.40 if (zf is None or not np.isfinite(zf)) else float(zf)
        dist.append(dd); opn.append(cd); zfg.append(zf)
    return (np.asarray(S, np.float32), np.asarray(pts), np.asarray(gid), np.asarray(is3),
            np.asarray(dist), np.asarray(opn), np.asarray(zfg), np.asarray(made))


def topk_gap(score, pts, k, higher=True):
    order = np.argsort(-score if higher else score)
    sel = order[:max(1, k)]
    return float(pts[sel].mean() - pts.mean()), set(sel.tolist())


def mq(a, m):
    return float(a[m].mean()) if m.any() else float("nan")


def main():
    device = get_device()
    cfg = load_config("config_beat2c_base.yaml")
    _, test = load_and_preprocess_dataset(cfg)
    env = NBAShootOrPassEnv(test, cfg, shot_model=None)
    S, pts, gid, is3, dist, opn, zfg, made = extract(test, env)
    n = len(pts); nba = float(pts.mean())
    ptval = np.where(is3 == 1, 3.0, 2.0)
    proxy_pts = zfg * ptval * np.minimum(opn / 6.0, 1.0)
    # trivial baselines incl. the STRONGEST simple rules: "shoot the best threes" (is3 first,
    # tiebreak by proxy / by nearness). These are what the agent must beat to show real skill.
    is3f = is3.astype(float)
    feats = {"proxy_pts": (proxy_pts, True), "near": (dist, False), "open": (opn, True),
             "zonefg": (zfg, True),
             "is3>proxy": (is3f * 1000 + proxy_pts, True),
             "is3>near": (is3f * 1000 - dist, True)}
    m3 = is3 == 1
    print(f"test terminal shots={n}  NBA PPP={nba:.4f}  shoot-every-3 gap={pts[m3].mean()-nba:+.4f} (rate {m3.mean()*100:.0f}%)\n")
    print("TRIVIAL FRONTIER (top-r% by zone_fg*POINTS*contest):")
    for r in (0.18, 0.22, 0.25, 0.30):
        print(f"   rate={r*100:.0f}%  gap={topk_gap(proxy_pts, pts, int(r*n))[0]:+.4f}")
    print()
    hdr = (f"{'agent':20s} {'shoot%':>6s} {'RLgap':>8s} {'bestTriv@r':>11s} {'skill':>8s} "
           f"{'Jac3':>6s} {'end.is3%':>8s} {'dec.is3%':>8s} {'end.FG%':>8s} {'dec.FG%':>8s}")
    print(hdr); print("-" * len(hdr))
    for name, atype, wpath, cls in AGENTS:
        ag = cls(cfg, device); ag.load(wpath)
        _, act = forward_policy(ag, atype, S, cfg["network"], device)
        end = act == 0; dec = ~end
        k = int(end.sum())
        if k == 0:
            print(f"{name:20s} endorses 0"); continue
        rl_gap = mq(pts, end) - nba
        triv = {fk: topk_gap(sc, pts, k, hi)[0] for fk, (sc, hi) in feats.items()}
        best_fk = max(triv, key=triv.get); best_triv = triv[best_fk]
        skill = rl_gap - best_triv
        jac3 = len(set(np.where(end)[0]) & set(np.where(m3)[0])) / max(1, len(set(np.where(end)[0]) | set(np.where(m3)[0])))
        print(f"{name:20s} {end.mean()*100:6.1f} {rl_gap:+8.4f} {best_triv:+9.4f}({best_fk:9s}) {skill:+8.4f} "
              f"{jac3:5.2f} {mq(is3,end)*100:7.1f} {mq(is3,dec)*100:7.1f} {mq(made,end)*100:7.1f} {mq(made,dec)*100:7.1f}")
    print("\nskill = RLgap - best trivial selector gap at the SAME shoot rate (proxy now includes POINTS).")
    print("skill>0 w/ margin => genuine selection beyond a one-line rule.  skill~0 => trivial (the 3pt trick).")
    print("Jac3 = overlap of endorsed set with the all-3s set.  end/dec.is3% = is3 share of endorsed vs declined.")


if __name__ == "__main__":
    main()
