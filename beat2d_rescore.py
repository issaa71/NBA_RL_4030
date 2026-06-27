"""
beat2d_rescore.py  —  BEAT 2D: outcome-grounded re-scoring of the Beat 2C RL configs

This is beat1_rescore.py with exactly three changes, so the env state distribution
and the NBA-PPP bar are computed on the corrected v2 test split:
  (a) default --config_name -> "config_beat2c_base.yaml"
  (b) new --results_root arg (default "results_beat2c") used in place of the
      hardcoded glob("results_v9/*/")
  (c) output written to results_beat2c/beat2d_results.json (not eval_cache/beat1_results.json)
The metric math (Track A Q-AUC + Track B endorsed-PPP vs NBA, degenerate flag,
holdout split) is identical. A trivial 'shoot every 3' PPP floor is also reported.

WHY
---
The legacy "EPSA" metric is circular. A first re-score idea ("Q[shoot] AUC vs real makes")
was interrogated and found to test the VALUE HEAD, not the POLICY, against a target the head
was never trained on — so ~0.5 is expected-by-construction. This script reports BOTH metrics
as CO-PRIMARY (user decision), and judges "worth resurrecting" by the agreed bar:
the agent's endorsed-shot PPP must beat the NBA behavior policy's PPP (one-sided; the pass
counterfactual is unobservable offline).

WHAT (per config in {results_root}/*/ with loadable weights)
-------------------------------------------------------
Track A (value-head diagnostic): raw Q[shoot] AUC vs real shot_made (NO Platt — monotone-
  invariant), + Platt-on-train log-loss. References on the SAME shot set: base-rate, EV-proxy,
  logistic-on-distance.
Track B (policy test, the real decision): the agent's greedy argmax over 5 actions at every
  terminal taken shot (BCQ uses its BC-mask). Split into endorse (a==0) vs decline (a in 1-4);
  realized points-per-shot = shot_made * (3 if is_three else 2). Report shoot_rate, endorsed
  PPP, declined PPP, NBA-overall PPP (the bar), gap = endorsed - NBA, with game-level bootstrap
  CIs (resample whole test games).
Multiplicity discipline: all configs scored = EXPLORATION. A select/confirm holdout split of
  the test GAMES picks the winner on one half and confirms it on the other. Re-seeding a
  surviving winner (>=3 seeds) is a follow-up (only 1 seed exists on disk).

Honest one-sidedness: endorsed-PPP > NBA-PPP shows the agent SELECTS better shots than average;
it cannot credit the value of the looks it would have passed up (no counterfactual in the logs).

ADDITIVE: imports the project's own env/agents/split; writes only beat2d_results.json + stdout.
Run:  venv/bin/python beat2d_rescore.py            # all loadable configs
      venv/bin/python beat2d_rescore.py --configs dueling_outcome,dqn_outcome,bcq_outcome   # smoke
"""
import os, sys, json, glob, argparse, traceback
import numpy as np

REPO = "/Users/issaahmed/Documents/School/AI4030/RL Project/NBA_Shot_Selection"
os.chdir(REPO); sys.path.insert(0, REPO)

import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score, log_loss
from sklearn.linear_model import LogisticRegression

from utils import load_config, get_device
from environment import NBAShootOrPassEnv, load_and_preprocess_dataset
from dueling_dqn_agent import DuelingDQNAgent
from dqn_agent import DQNAgent
from bcq_agent import BCQAgent

EPS = 1e-6
AGENT_BY_WEIGHT = {
    "dueling_dqn_weights.pth": ("dueling", DuelingDQNAgent),
    "dqn_weights.pth":         ("dqn",     DQNAgent),
    "bcq_weights.pth":         ("bcq",     BCQAgent),
}


def extract_terminal_shots(poss_list, env, tag, verbose=True):
    """One row per terminal SHOT (last decision point with action==0)."""
    states, y, gid, pts, is3 = [], [], [], [], []
    for poss in poss_list:
        t = poss[-1]
        if t.get("action") != 0:
            continue
        states.append(env._build_state(t))
        made = 1 if t.get("shot_made") else 0
        three = 1 if (t.get("is_three_point_zone") or 0) else 0
        y.append(made); is3.append(three)
        pts.append(made * (3.0 if three else 2.0))
        gid.append(str(t.get("game_id", poss[0].get("game_id", "unknown"))))
    S = np.asarray(states, dtype=np.float32)
    if verbose:
        print(f"  {tag}: {len(y)} terminal shots, FG%={np.mean(y)*100:.2f}, "
              f"PPP={np.mean(pts):.4f}, 3PA share={np.mean(is3)*100:.1f}%", flush=True)
    return (S, np.asarray(y, np.int32), np.asarray(gid),
            np.asarray(pts, np.float32), np.asarray(is3, np.int32))


def forward_policy(agent, atype, S, net_cfg, device, bs=8192):
    """Returns (qshoot, greedy_action) for every row. BCQ applies its BC mask."""
    qshoot, acts = [], []
    cdim = net_cfg.get("continuous_dim", net_cfg["state_dim"])
    thr = getattr(agent, "bcq_threshold", None)
    agent.online_net.eval()
    if atype == "bcq":
        agent.bc_net.eval()
    with torch.no_grad():
        for i in range(0, len(S), bs):
            st = torch.tensor(S[i:i+bs], dtype=torch.float32, device=device)
            Q = agent.online_net(st)
            if atype == "bcq":
                bc_probs = F.softmax(agent.bc_net(st[:, :cdim]), dim=1)
                max_prob = bc_probs.max(dim=1, keepdim=True)[0]
                mask = (bc_probs >= thr * max_prob).float()
                a = (Q + (1.0 - mask) * (-1e8)).argmax(dim=1)
            else:
                a = Q.argmax(dim=1)
            qshoot.append(Q[:, 0].cpu().numpy())
            acts.append(a.cpu().numpy())
    return np.concatenate(qshoot), np.concatenate(acts)


def gap_point(pts, act):
    """endorsed PPP - NBA-overall PPP, plus components. NBA-overall = mean over ALL shots."""
    end = act == 0
    n_end = int(end.sum())
    nba = float(pts.mean())
    endorsed = float(pts[end].mean()) if n_end > 0 else np.nan
    declined = float(pts[~end].mean()) if n_end < len(pts) else np.nan
    return dict(shoot_rate=float(end.mean()), n_endorsed=n_end, nba_ppp=nba,
                endorsed_ppp=endorsed, declined_ppp=declined,
                gap=(endorsed - nba) if n_end > 0 else np.nan)


def gap_bootstrap_ci(pts, act, gid, n=2000, seed=42):
    """Game-level bootstrap CI of (endorsed PPP - NBA-overall PPP)."""
    games = np.array(sorted(set(gid.tolist())))
    idx_by = {g: np.where(gid == g)[0] for g in games}
    rng = np.random.default_rng(seed)
    out = np.empty(n)
    for b in range(n):
        samp = rng.choice(games, size=len(games), replace=True)
        idx = np.concatenate([idx_by[g] for g in samp])
        a = act[idx]; p = pts[idx]; end = a == 0
        out[b] = (p[end].mean() - p.mean()) if end.any() else np.nan
    a = out[~np.isnan(out)]
    if a.size == 0:
        return float("nan"), float("nan")
    return float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))


def trackA(qs_tr, y_tr, qs_te, y_te):
    """raw Q[shoot] AUC (no Platt) + Platt-on-train log-loss."""
    auc = float(roc_auc_score(y_te, qs_te))
    try:
        platt = LogisticRegression(max_iter=1000).fit(qs_tr.reshape(-1, 1), y_tr)
        p = np.clip(platt.predict_proba(qs_te.reshape(-1, 1))[:, 1], EPS, 1 - EPS)
        ll = float(log_loss(y_te, p, labels=[0, 1]))
    except Exception:
        ll = float("nan")
    return auc, ll


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", default="", help="comma list of results dir names; default=all")
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--config_name", default="config_beat2c_base.yaml")
    ap.add_argument("--results_root", default="results_beat2c",
                    help="directory whose */ subdirs hold the trained weights")
    args = ap.parse_args()

    device = get_device()
    try:
        config = load_config(args.config_name)
    except Exception:
        print(f"(config {args.config_name} not found; falling back to config.yaml)")
        config = load_config("config.yaml")
    net_cfg = config["network"]

    print("loading + splitting dataset (sorted-tail game split)...", flush=True)
    train_poss, test_poss = load_and_preprocess_dataset(config)
    env = NBAShootOrPassEnv(test_poss, config, shot_model=None)

    print("extracting terminal shots (states built once, reused across configs)...", flush=True)
    Str, ytr, gtr, ptr, _ = extract_terminal_shots(train_poss, env, "train")
    Ste, yte, gte, pte, is3te = extract_terminal_shots(test_poss, env, "test")

    # reference predictors on the SAME test set (Track A band)
    base = float(ytr.mean())
    refs = {}
    refs["base_rate"] = float(roc_auc_score(yte, np.full(len(yte), base)))  # ~0.5 by construction
    # EV proxy and distance need the 9-feature view; pull distance/zfg/cd from the dicts via env states is messy,
    # so recompute from decision dicts:
    def feat_arr(poss_list, key, default):
        v = []
        for poss in poss_list:
            t = poss[-1]
            if t.get("action") != 0:
                continue
            val = t.get(key, default)
            try:
                val = float(val)
            except (TypeError, ValueError):
                val = default
            if not np.isfinite(val):   # v2 release frames can have NaN cd/zfg (no defender etc.)
                val = default
            v.append(val)
        return np.asarray(v, np.float32)
    dist_te = feat_arr(test_poss, "distance_to_basket", 25.0)
    dist_tr = feat_arr(train_poss, "distance_to_basket", 25.0)
    zfg_te = feat_arr(test_poss, "ball_handler_zone_fg_pct", 0.40)
    cd_te = feat_arr(test_poss, "closest_defender_dist", 6.0)
    proxy_te = zfg_te * np.minimum(cd_te / 6.0, 1.0)
    refs["ev_proxy_auc"] = float(roc_auc_score(yte, proxy_te))
    lr_d = LogisticRegression(max_iter=1000).fit(dist_tr.reshape(-1, 1), ytr)
    refs["logistic_distance_auc"] = float(roc_auc_score(yte, lr_d.predict_proba(dist_te.reshape(-1, 1))[:, 1]))
    nba_ppp = float(pte.mean())
    # trivial 'shoot every 3' PPP floor: realized PPP of the 3PA subset of the test shots
    n3 = int(is3te.sum())
    shoot_every_3_ppp = float(pte[is3te == 1].mean()) if n3 > 0 else float("nan")
    refs["shoot_every_3_ppp"] = shoot_every_3_ppp
    refs["shoot_every_3_n"] = n3
    print(f"\nREFERENCE BAND (test n={len(yte)}): NBA-behavior PPP={nba_ppp:.4f} | "
          f"base-rate AUC={refs['base_rate']:.3f} | EV-proxy AUC={refs['ev_proxy_auc']:.3f} | "
          f"dist-logistic AUC={refs['logistic_distance_auc']:.3f} | "
          f"shoot-every-3 floor PPP={shoot_every_3_ppp:.4f} (n={n3})\n", flush=True)

    # holdout split of test GAMES (select vs confirm) for multiplicity discipline
    games = np.array(sorted(set(gte.tolist())))
    sel_games = set(games[::2].tolist()); con_games = set(games[1::2].tolist())
    sel_mask = np.array([g in sel_games for g in gte])
    con_mask = ~sel_mask

    # discover configs
    want = [c.strip() for c in args.configs.split(",") if c.strip()]
    dirs = sorted(glob.glob(os.path.join(args.results_root, "*/")))
    results, skipped = [], []
    for d in dirs:
        name = os.path.basename(d.rstrip("/"))
        if want and name not in want:
            continue
        wpath = None; atype = None; AClass = None
        for fn, (typ, cls) in AGENT_BY_WEIGHT.items():
            p = os.path.join(d, fn)
            if os.path.exists(p):
                wpath, atype, AClass = p, typ, cls; break
        if wpath is None:
            skipped.append((name, "no weights")); continue
        try:
            agent = AClass(config, device)
            agent.load(wpath)
            qs_tr, _ = forward_policy(agent, atype, Str, net_cfg, device)
            qs_te, act_te = forward_policy(agent, atype, Ste, net_cfg, device)
        except Exception as e:
            skipped.append((name, f"{atype}: {type(e).__name__}: {str(e)[:70]}"))
            continue
        auc, ll = trackA(qs_tr, ytr, qs_te, yte)
        gp = gap_point(pte, act_te)
        lo, hi = gap_bootstrap_ci(pte, act_te, gte, n=args.n_boot)
        # holdout
        gsel = gap_point(pte[sel_mask], act_te[sel_mask])["gap"]
        gcon = gap_point(pte[con_mask], act_te[con_mask])
        clo, chi = gap_bootstrap_ci(pte[con_mask], act_te[con_mask], gte[con_mask], n=args.n_boot)
        beats = bool(lo > 0)  # full-test gap CI strictly above 0
        # degenerate = barely-ever or always shoots; an endorsed-PPP "win" at <2% shoot rate
        # is cherry-picking a handful of looks, not a policy that out-selects NBA behavior.
        degenerate = bool(gp["shoot_rate"] < 0.02 or gp["shoot_rate"] > 0.98)
        survives = bool(clo > 0)  # confirm-half gap CI > 0 (holdout-confirmed)
        results.append(dict(
            config=name, agent=atype, auc_qshoot=auc, platt_logloss=ll,
            shoot_rate=gp["shoot_rate"], n_endorsed=gp["n_endorsed"],
            endorsed_ppp=gp["endorsed_ppp"], declined_ppp=gp["declined_ppp"],
            nba_ppp=gp["nba_ppp"], gap=gp["gap"], gap_ci=[lo, hi],
            gap_select=gsel, gap_confirm=gcon["gap"], gap_confirm_ci=[clo, chi],
            beats_nba=beats, degenerate=degenerate, survives_holdout=survives))
        print(f"  [{atype:7s}] {name:22s} AUC={auc:.3f} ll={ll:.4f} | "
              f"shoot%={gp['shoot_rate']*100:5.1f} endorsed={gp['endorsed_ppp']:.3f} "
              f"declined={gp['declined_ppp'] if not np.isnan(gp['declined_ppp']) else float('nan'):.3f} "
              f"gap={gp['gap']:+.4f} CI[{lo:+.4f},{hi:+.4f}] {'BEATS' if beats else '~'}", flush=True)

    # rank + report
    results.sort(key=lambda r: (-(r["gap"] if not np.isnan(r["gap"]) else -9)))
    out = dict(n_test_shots=int(len(yte)), nba_ppp=nba_ppp, refs=refs,
               n_configs=len(results), n_skipped=len(skipped),
               skipped=skipped, results=results)
    os.makedirs(args.results_root, exist_ok=True)
    out_path = os.path.join(args.results_root, "beat2d_results.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)

    print("\n" + "=" * 100)
    print("BEAT 2D SUMMARY — ranked by endorsed-minus-NBA PPP gap (full test)")
    print("=" * 100)
    print(f"{'config':24s} {'agent':8s} {'Qauc':>6s} {'shoot%':>7s} {'endPPP':>7s} {'gap':>8s} "
          f"{'gap 95% CI':>20s} {'confirm gap CI':>22s}")
    for r in results:
        ci = f"[{r['gap_ci'][0]:+.3f},{r['gap_ci'][1]:+.3f}]"
        cci = f"[{r['gap_confirm_ci'][0]:+.3f},{r['gap_confirm_ci'][1]:+.3f}]"
        if r["beats_nba"] and r["survives_holdout"] and not r["degenerate"]:
            flag = "  *** REAL SELECTOR ***"
        elif r["beats_nba"] and r["degenerate"]:
            flag = "  (degenerate shoot-rate)"
        elif r["beats_nba"] and not r["survives_holdout"]:
            flag = "  beats-full/FAILS-holdout"
        elif r["beats_nba"]:
            flag = "  beats(full+holdout,deg?)"
        else:
            flag = ""
        print(f"{r['config']:24s} {r['agent']:8s} {r['auc_qshoot']:6.3f} {r['shoot_rate']*100:7.1f} "
              f"{r['endorsed_ppp']:7.3f} {r['gap']:+8.4f} {ci:>20s} {cci:>22s}{flag}")
    winners = [r for r in results if r["beats_nba"]]
    real = [r for r in results if r["beats_nba"] and r["survives_holdout"] and not r["degenerate"]]
    print(f"\nNBA-behavior PPP bar = {nba_ppp:.4f}  |  shoot-every-3 floor PPP = {shoot_every_3_ppp:.4f}")
    print(f"configs scored: {len(results)} | skipped: {len(skipped)} -> {skipped}")
    print(f"FULL-TEST gap CI excludes 0 (endorsed>NBA): {len(winners)} -> {[w['config'] for w in winners]}")
    print(f"  ...of those, degenerate (<2% or >98% shoot): "
          f"{[w['config'] for w in winners if w['degenerate']]}")
    print(f"  ...of those, FAIL confirm-half holdout: "
          f"{[w['config'] for w in winners if not w['survives_holdout']]}")
    print(f"NON-DEGENERATE + HOLDOUT-CONFIRMED selectors (the only honest 'beats NBA'): "
          f"{len(real)} -> {[(r['config'], round(r['gap'],4), round(r['shoot_rate'],3)) for r in real]}")
    print(f"\nwrote {out_path}")


if __name__ == "__main__":
    main()
