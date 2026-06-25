"""
beat1_anomaly.py — what do the sb* "selector" agents actually select on?

Beat-1 found 7 reward-shaping configs (sb*/baseline_055) endorse shots that beat NBA PPP by
+0.07..+0.12, holdout-confirmed, and (beat1_verify) NOT explained by trivial geometric features
(EV-proxy/near/open/zonefg) — endorsed set is nearly disjoint from those. Leading hypothesis:
they learned a SHOOTER-IDENTITY prior via the 450-dim player embedding (state cols 73-77).

Three tests per config:
  (A) Profile endorsed vs declined: distance, openness, zone-fg, shot-clock, is3%, realized FG%,
      realized PPP.
  (B) Player-quality: each ball-handler's TRAIN-set FG%/PPP (a leakage-free prior). Are endorsed
      shots taken by better shooters than declined?
  (C) Causal identity ablation: PERMUTE the 5 player-ID columns across shots (valid embeddings,
      wrong players) and recompute the endorsed-PPP gap. If skill collapses toward the trivial
      frontier, the selection was player-identity driven; if it survives, it's the continuous state.

Run: venv/bin/python beat1_anomaly.py
"""
import os, sys
import numpy as np
REPO = "/Users/issaahmed/Documents/School/AI4030/RL Project/NBA_Shot_Selection"
os.chdir(REPO); sys.path.insert(0, REPO)
import torch
from beat1_rescore import forward_policy, AGENT_BY_WEIGHT
from utils import load_config, get_device
from environment import NBAShootOrPassEnv, load_and_preprocess_dataset

CONFIGS = ["sb055_pb050_ps10", "sb060_pb045_ps10", "sb065_pb050_ps10", "baseline_055", "pbrs_lr1e4"]


def extract(poss_list, env):
    cols = dict(states=[], pts=[], made=[], gid=[], is3=[], dist=[], opn=[], zfg=[], sc=[], hid=[])
    for poss in poss_list:
        t = poss[-1]
        if t.get("action") != 0:
            continue
        cols["states"].append(env._build_state(t))
        made = 1 if t.get("shot_made") else 0
        three = 1 if (t.get("is_three_point_zone") or 0) else 0
        cols["made"].append(made); cols["is3"].append(three)
        cols["pts"].append(made * (3.0 if three else 2.0))
        cols["gid"].append(str(t.get("game_id", poss[0].get("game_id", "unk"))))
        cols["dist"].append(float(t.get("distance_to_basket", 25.0) or 25.0))
        cols["opn"].append(float(t.get("closest_defender_dist", 6.0) or 6.0))
        cols["zfg"].append(float(t.get("ball_handler_zone_fg_pct", 0.40) or 0.40))
        cols["sc"].append(float(t.get("shot_clock", 12.0) or 12.0))
        cols["hid"].append(int(t.get("ball_handler_player_id", -1) or -1))
    out = {k: np.array(v) for k, v in cols.items()}
    out["states"] = np.asarray(cols["states"], np.float32)
    return out


def player_quality(tr, min_n=15):
    """ball-handler -> (FG%, PPP, n) from TRAIN terminal shots (leakage-free prior)."""
    q = {}
    for hid in np.unique(tr["hid"]):
        m = tr["hid"] == hid
        if m.sum() >= min_n:
            q[int(hid)] = (float(tr["made"][m].mean()), float(tr["pts"][m].mean()), int(m.sum()))
    return q


def mq(arr, mask):
    a = arr[mask]
    return float(a.mean()) if len(a) else float("nan")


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
    tr = extract(train_poss, env)
    te = extract(test_poss, env)
    n = len(te["pts"]); nba = float(te["pts"].mean())
    pq = player_quality(tr)
    # map each test shot to its handler's train FG% (NaN if handler unknown / too few train shots)
    te_pfg = np.array([pq.get(int(h), (np.nan, np.nan, 0))[0] for h in te["hid"]])
    known = ~np.isnan(te_pfg)
    print(f"test shots={n}  NBA PPP={nba:.4f}  handlers w/ train prior: {known.mean()*100:.0f}% of shots\n")

    rng = np.random.default_rng(0)
    perm = rng.permutation(n)

    for name in CONFIGS:
        d = f"results_v9/{name}/"
        wpath = atype = AClass = None
        for fn, (typ, cls) in AGENT_BY_WEIGHT.items():
            p = os.path.join(d, fn)
            if os.path.exists(p):
                wpath, atype, AClass = p, typ, cls; break
        if wpath is None:
            print(f"{name}: no weights"); continue
        agent = AClass(config, device); agent.load(wpath)
        _, act = forward_policy(agent, atype, te["states"], net_cfg, device)
        end = act == 0; dec = ~end
        if end.sum() == 0:
            print(f"{name}: endorses 0"); continue
        gap = mq(te["pts"], end) - nba

        # (C) identity ablation: permute the 5 player-ID columns (cols 73-77) across shots
        S2 = te["states"].copy()
        S2[:, 73:78] = te["states"][perm][:, 73:78]
        _, act2 = forward_policy(agent, atype, S2, net_cfg, device)
        end2 = act2 == 0
        gap2 = (mq(te["pts"], end2) - nba) if end2.sum() else float("nan")
        shoot2 = float(end2.mean())

        print(f"=== {name}  [{atype}]  shoot%={end.mean()*100:.1f}  endorsed-PPP gap={gap:+.4f} ===")
        print(f"  PROFILE      endorsed | declined")
        print(f"    realized FG%   {mq(te['made'],end)*100:5.1f} | {mq(te['made'],dec)*100:5.1f}")
        print(f"    realized PPP   {mq(te['pts'],end):5.3f} | {mq(te['pts'],dec):5.3f}")
        print(f"    is3 share %    {mq(te['is3'],end)*100:5.1f} | {mq(te['is3'],dec)*100:5.1f}")
        print(f"    distance       {mq(te['dist'],end):5.1f} | {mq(te['dist'],dec):5.1f}")
        print(f"    openness(cd)   {mq(te['opn'],end):5.1f} | {mq(te['opn'],dec):5.1f}")
        print(f"    zone_fg        {mq(te['zfg'],end):5.3f} | {mq(te['zfg'],dec):5.3f}")
        print(f"    shot_clock     {mq(te['sc'],end):5.1f} | {mq(te['sc'],dec):5.1f}")
        ek = end & known; dk = dec & known
        print(f"  (B) PLAYER train-FG% prior   endorsed={mq(te_pfg,ek)*100:5.1f}  "
              f"declined={mq(te_pfg,dk)*100:5.1f}  (delta={(mq(te_pfg,ek)-mq(te_pfg,dk))*100:+.1f} pts)")
        print(f"  (C) IDENTITY ABLATION (permute player IDs): shoot%={shoot2*100:.1f}  "
              f"endorsed-PPP gap {gap:+.4f} -> {gap2:+.4f}  (Δ={gap2-gap:+.4f})\n")

    # ---- CORRECTED trivial baselines (include the POINTS multiplier the verify script omitted) ----
    ptval = np.where(te["is3"] == 1, 3.0, 2.0)
    proxy_pts = te["zfg"] * ptval * np.minimum(te["opn"] / 6.0, 1.0)

    def topk_gap(score, k):
        sel = np.argsort(-score)[:max(1, k)]
        return float(te["pts"][sel].mean() - nba)

    print("CORRECTED trivial frontier = zone_fg x POINTS x contest (the FULL EV-proxy):")
    for r in (0.18, 0.20, 0.30, 0.39):
        print(f"   rate={r*100:4.0f}%   endorsed-PPP gap = {topk_gap(proxy_pts, int(r*n)):+.4f}")
    m3 = te["is3"] == 1
    print(f"   'shoot every 3' selector: shoot%={m3.mean()*100:.1f}  gap={te['pts'][m3].mean()-nba:+.4f}")
    print("If these match/beat the sb* gaps (+0.10..+0.12), the sb* 'skill' was just the points")
    print("multiplier — a phantom created by verify's proxy omitting POINTS, not learned selection.")

    print("\nReading: if (B) endorsed player-FG% >> declined, selection tracks SHOOTER quality.")
    print("         if (C) gap collapses toward ~0/negative after permuting IDs, the skill WAS the")
    print("         player embedding (identity), not the geometry/continuous state.")


if __name__ == "__main__":
    main()
