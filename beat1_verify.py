"""
beat1_verify.py — adversarial check on Beat-1's "selector" configs.

CLAIM UNDER TEST: 7 reward-shaping configs (sb*/baseline_055) endorse shots whose realized
PPP beats NBA behavior by +0.07..+0.12. But their reward literally thresholds the EV-proxy
(shoot only if zone_fg*contest > shoot_baseline), and endorsed-PPP rises mechanically as
shoot-rate falls. So the honest question is NOT "endorsed > NBA average" but:

  Does the RL policy out-select a TRIVIAL one-line selector AT THE SAME SHOOT RATE?

We build trivial selection frontiers — endorse the top-r fraction of shots by a single feature
(EV-proxy, nearness, openness, zone-FG) — and compare each RL config's endorsed-PPP gap to the
trivial gap at its own shoot rate. skill = RL_gap - best_trivial_gap_at_same_rate. We also report
Jaccard overlap between the RL-endorsed set and the proxy-top-r% set. If skill ~ 0 and overlap is
high, the RL "selection" is just the EV-proxy threshold — no learned value-add.

Run: venv/bin/python beat1_verify.py
"""
import os, sys, glob
import numpy as np
REPO = "/Users/issaahmed/Documents/School/AI4030/RL Project/NBA_Shot_Selection"
os.chdir(REPO); sys.path.insert(0, REPO)
import torch
from beat1_rescore import forward_policy, AGENT_BY_WEIGHT
from utils import load_config, get_device
from environment import NBAShootOrPassEnv, load_and_preprocess_dataset

CANDIDATES = ["sb060_pb045_ps10", "sb055_pb050_ps10", "sb065_pb050_ps10", "sb065_pb050_ps09",
              "sb060_pb045_ps09", "sb055_pb050_ps085", "baseline_055", "dqn_ps10", "pbrs_lr1e4"]


def extract(poss_list, env):
    states, pts, gid, proxy, dist, opn, zfg = [], [], [], [], [], [], []
    for poss in poss_list:
        t = poss[-1]
        if t.get("action") != 0:
            continue
        states.append(env._build_state(t))
        made = 1 if t.get("shot_made") else 0
        three = 1 if (t.get("is_three_point_zone") or 0) else 0
        pts.append(made * (3.0 if three else 2.0))
        gid.append(str(t.get("game_id", poss[0].get("game_id", "unk"))))
        z = float(t.get("ball_handler_zone_fg_pct", 0.40) or 0.40)
        cd = float(t.get("closest_defender_dist", 6.0) or 6.0)
        d = float(t.get("distance_to_basket", 25.0) or 25.0)
        zfg.append(z); opn.append(cd); dist.append(d); proxy.append(z * min(cd / 6.0, 1.0))
    return (np.array(states, np.float32), np.array(pts, np.float32), np.array(gid),
            np.array(proxy, np.float32), np.array(dist, np.float32),
            np.array(opn, np.float32), np.array(zfg, np.float32))


def topk_gap(score, pts, k, higher_better=True):
    """endorse the top-k shots by score; return (endorsed_ppp - overall_ppp) and the index set."""
    order = np.argsort(-score if higher_better else score)
    sel = order[:max(1, k)]
    return float(pts[sel].mean() - pts.mean()), set(sel.tolist())


def main():
    device = get_device()
    try:
        config = load_config("config_v9_pbrs_lr1e4.yaml")
    except Exception:
        config = load_config("config.yaml")
    net_cfg = config["network"]
    print("loading dataset...", flush=True)
    train_poss, test_poss = load_and_preprocess_dataset(config)
    env = NBAShootOrPassEnv(test_poss, config, shot_model=None)
    S, pts, gid, proxy, dist, opn, zfg = extract(test_poss, env)
    n = len(pts)
    nba = float(pts.mean())
    print(f"test terminal shots={n}  NBA PPP={nba:.4f}\n")

    # trivial frontier shape (for context)
    print("TRIVIAL EV-PROXY FRONTIER (endorse top-r% by zone_fg*contest):")
    for r in (0.10, 0.18, 0.20, 0.22, 0.30, 0.36, 0.39, 0.50):
        g, _ = topk_gap(proxy, pts, int(round(r * n)))
        print(f"   rate={r*100:4.0f}%  trivial endorsed-PPP gap = {g:+.4f}")
    print()

    feats = {"proxy": (proxy, True), "near": (dist, False), "open": (opn, True), "zonefg": (zfg, True)}
    hdr = (f"{'config':22s} {'agent':7s} {'shoot%':>6s} {'RLgap':>8s} "
           f"{'proxy':>8s} {'near':>8s} {'open':>8s} {'zonefg':>8s} {'skill':>8s} {'Jac(proxy)':>10s}")
    print(hdr); print("-" * len(hdr))
    for name in CANDIDATES:
        d = f"results_v9/{name}/"
        wpath = atype = AClass = None
        for fn, (typ, cls) in AGENT_BY_WEIGHT.items():
            p = os.path.join(d, fn)
            if os.path.exists(p):
                wpath, atype, AClass = p, typ, cls; break
        if wpath is None:
            print(f"{name:22s}  (no weights)"); continue
        agent = AClass(config, device); agent.load(wpath)
        _, act = forward_policy(agent, atype, S, net_cfg, device)
        end = act == 0
        k = int(end.sum())
        if k == 0:
            print(f"{name:22s} {atype:7s}  endorses 0 shots"); continue
        rl_gap = float(pts[end].mean() - nba)
        rl_set = set(np.where(end)[0].tolist())
        trivial = {}
        for fk, (sc, hb) in feats.items():
            g, s = topk_gap(sc, pts, k, hb)
            trivial[fk] = (g, s)
        best_triv = max(t[0] for t in trivial.values())
        skill = rl_gap - best_triv
        jac = len(rl_set & trivial["proxy"][1]) / len(rl_set | trivial["proxy"][1])
        print(f"{name:22s} {atype:7s} {end.mean()*100:6.1f} {rl_gap:+8.4f} "
              f"{trivial['proxy'][0]:+8.4f} {trivial['near'][0]:+8.4f} {trivial['open'][0]:+8.4f} "
              f"{trivial['zonefg'][0]:+8.4f} {skill:+8.4f} {jac:10.2f}")
    print("\nskill = RL_gap - best trivial-selector gap at the SAME shoot rate.")
    print("skill <= 0  => RL adds nothing over a one-line feature threshold (no learned selection).")
    print("Jac(proxy)  => overlap of RL-endorsed set with the EV-proxy-top-r% set (1.0 = identical).")


if __name__ == "__main__":
    main()
