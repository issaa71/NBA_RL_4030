"""
decision_layer.py — the EV-greedy shot-selection DECISION LAYER on the verified
                     v2 shot-quality model, evaluated HONESTLY like beat2d.

The project's original thesis was "shoot vs pass". Done right, that is a MODEL-BASED
policy, not an RL black box: at each terminal decision point, score the shot's expected
value and endorse SHOOT iff that EV clears a selectivity bar. This is the same
outcome-grounded yardstick used for the RL agents in beat2d_rescore.py /
beat2d_skill_ci.py, so the two are directly comparable.

POLICY
------
  EV_shoot(s) = P(make | [distance_to_basket, closest_defender_dist,
                          is_three_point_zone, ball_handler_zone_fg_pct]) * point_value
  point_value = 3 if is_three_point_zone else 2     (model = shot_probability_model_v2.pkl, GBC)
  ENDORSE SHOOT at a terminal taken shot  iff  EV_shoot(s) > bar.

  The bar is exposed. To compare head-to-head with an RL agent at the SAME shoot-rate r,
  we set bar = quantile of the TRAIN EV distribution at (1-r) (chosen on TRAIN, so no
  test-outcome leakage into the policy). We also report a full sweep of bars and a
  natural "EV beats an average NBA possession" bar (= train NBA PPP).

HONEST SCOPE (critical, same as beat2d)
---------------------------------------
  The logs hold NO counterfactual for the pass not thrown. The fully verifiable claim is
  realized points on the SHOOT decisions among taken shots: endorsed-PPP vs NBA-behavior
  PPP, with a game-level bootstrap CI + select/confirm holdout. The PASS (declined) branch
  is given Manski-style worst/best-case BOUNDS (a declined possession can yield anywhere in
  [0, 3] points), never a point estimate. No single "beats NBA" number without a CI.

Metric math (gap_point, gap_bootstrap_ci) is copied from beat2d_rescore.py; the skill-vs-
trivial-rule CI (boot_diff, is3>proxy "shoot the best threes") is copied from
beat2d_skill_ci.py. RL gaps are read from results_beat2c/beat2d_results.json.

Run:  venv/bin/python decision_layer.py
"""
import os, sys, json, pickle
import numpy as np

REPO = "/Users/issaahmed/Documents/School/AI4030/RL Project/NBA_Shot_Selection"
os.chdir(REPO); sys.path.insert(0, REPO)

from utils import load_config
from environment import load_and_preprocess_dataset

MODEL_PATH = "shot_probability_model_v2.pkl"
RL_RESULTS = "results_beat2c/beat2d_results.json"
CONFIG = "config_beat2c_base.yaml"
OUT_PATH = "results_beat2c/decision_layer_results.json"


# ---- terminal-shot extraction (4 model features + outcome bookkeeping) -------------
def _f(t, key, default):
    v = t.get(key, default)
    try:
        v = float(v)
    except (TypeError, ValueError):
        return default
    return v if np.isfinite(v) else default


def extract(poss_list, tag, verbose=True):
    """One row per terminal SHOT (last decision point with action==0)."""
    dist, cd, is3, zfg, y, pts, gid = [], [], [], [], [], [], []
    for poss in poss_list:
        t = poss[-1]
        if t.get("action") != 0:
            continue
        three = 1 if (t.get("is_three_point_zone") or 0) else 0
        dist.append(_f(t, "distance_to_basket", 25.0))
        cd.append(_f(t, "closest_defender_dist", 6.0))
        is3.append(three)
        zfg.append(_f(t, "ball_handler_zone_fg_pct", 0.40))
        made = 1 if t.get("shot_made") else 0
        y.append(made)
        pts.append(made * (3.0 if three else 2.0))
        gid.append(str(t.get("game_id", poss[0].get("game_id", "unknown"))))
    X = np.column_stack([np.asarray(dist, np.float32), np.asarray(cd, np.float32),
                         np.asarray(is3, np.float32), np.asarray(zfg, np.float32)])
    y = np.asarray(y, np.int32); pts = np.asarray(pts, np.float32)
    is3 = np.asarray(is3, np.int32); gid = np.asarray(gid)
    cd = np.asarray(cd, np.float32); zfg = np.asarray(zfg, np.float32)
    if verbose:
        print(f"  {tag}: {len(y)} terminal shots, FG%={y.mean()*100:.2f}, "
              f"PPP={pts.mean():.4f}, 3PA share={is3.mean()*100:.1f}%", flush=True)
    return dict(X=X, y=y, pts=pts, is3=is3, gid=gid, cd=cd, zfg=zfg)


# ---- metric math copied from beat2d_rescore.py -------------------------------------
def gap_point(pts, endorse):
    n_end = int(endorse.sum())
    nba = float(pts.mean())
    endorsed = float(pts[endorse].mean()) if n_end > 0 else float("nan")
    declined = float(pts[~endorse].mean()) if n_end < len(pts) else float("nan")
    return dict(shoot_rate=float(endorse.mean()), n_endorsed=n_end, nba_ppp=nba,
                endorsed_ppp=endorsed, declined_ppp=declined,
                gap=(endorsed - nba) if n_end > 0 else float("nan"))


def gap_bootstrap_ci(pts, endorse, gid, n=2000, seed=42):
    games = np.array(sorted(set(gid.tolist())))
    idx_by = {g: np.where(gid == g)[0] for g in games}
    rng = np.random.default_rng(seed)
    out = np.empty(n)
    for b in range(n):
        samp = rng.choice(games, size=len(games), replace=True)
        idx = np.concatenate([idx_by[g] for g in samp])
        e = endorse[idx]; p = pts[idx]
        out[b] = (p[e].mean() - p.mean()) if e.any() else np.nan
    a = out[~np.isnan(out)]
    if a.size == 0:
        return float("nan"), float("nan")
    return float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))


# ---- skill vs the rate-matched "shoot the best threes" rule (beat2d_skill_ci.py) ----
def boot_diff(pts, idxE, idxT, gid, n=4000, seed=42):
    games = np.array(sorted(set(gid.tolist())))
    by = {g: np.where(gid == g)[0] for g in games}
    rng = np.random.default_rng(seed)
    diffs = np.empty(n)
    for b in range(n):
        samp = rng.choice(games, len(games), replace=True)
        idx = np.concatenate([by[g] for g in samp])
        e = idxE[idx]; t = idxT[idx]
        diffs[b] = ((pts[idx][e].mean() if e.any() else np.nan) -
                    (pts[idx][t].mean() if t.any() else np.nan))
    d = diffs[~np.isnan(diffs)]
    return float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5)), float(np.mean(d))


def skill_vs_trivial(te, endorse, n=4000):
    """E = endorsed set; T = top-|E| shots by is3>proxy ('shoot the best threes')."""
    pts, is3, cd, zfg, gid = te["pts"], te["is3"], te["cd"], te["zfg"], te["gid"]
    ptval = np.where(is3 == 1, 3.0, 2.0)
    is3proxy = is3.astype(float) * 1000 + zfg * ptval * np.minimum(cd / 6.0, 1.0)
    order = np.argsort(-is3proxy)
    k = int(endorse.sum())
    trivmask = np.zeros(len(pts), bool); trivmask[order[:k]] = True
    ePPP = float(pts[endorse].mean()); tPPP = float(pts[trivmask].mean())
    lo, hi, mean = boot_diff(pts, endorse, trivmask, gid, n=n)
    return dict(endorsed_ppp=ePPP, trivial_ppp=tPPP, skill=ePPP - tPPP,
                skill_ci=[lo, hi], skill_boot_mean=mean,
                significant=bool(lo > 0), worse=bool(hi < 0))


def manski_bounds(pts, endorse):
    """Worst/best-case full-policy value bounds: SHOOT branch is realized; PASS (declined)
    branch is unobservable, so each declined possession contributes [0, 3] points."""
    n = len(pts)
    shoot_pts = float(pts[endorse].sum())
    n_dec = int((~endorse).sum())
    worst = (shoot_pts + 0.0 * n_dec) / n
    best = (shoot_pts + 3.0 * n_dec) / n
    return dict(policy_value_lower=worst, policy_value_upper=best, n_declined=n_dec)


def evaluate_at_bar(tr, te, bar, n_boot=2000, label=""):
    endorse = te["ev"] > bar
    gp = gap_point(te["pts"], endorse)
    lo, hi = gap_bootstrap_ci(te["pts"], endorse, te["gid"], n=n_boot)
    # select/confirm holdout on test GAMES
    games = np.array(sorted(set(te["gid"].tolist())))
    sel_games = set(games[::2].tolist())
    sel_mask = np.array([g in sel_games for g in te["gid"]])
    con_mask = ~sel_mask
    gsel = gap_point(te["pts"][sel_mask], endorse[sel_mask])["gap"]
    gcon = gap_point(te["pts"][con_mask], endorse[con_mask])["gap"]
    clo, chi = gap_bootstrap_ci(te["pts"][con_mask], endorse[con_mask],
                                te["gid"][con_mask], n=n_boot)
    skill = skill_vs_trivial(te, endorse)
    bounds = manski_bounds(te["pts"], endorse)
    degenerate = bool(gp["shoot_rate"] < 0.02 or gp["shoot_rate"] > 0.98)
    beats = bool(lo > 0)
    survives = bool(clo > 0)
    return dict(
        label=label, bar=float(bar),
        shoot_rate=gp["shoot_rate"], n_endorsed=gp["n_endorsed"],
        endorsed_ppp=gp["endorsed_ppp"], declined_ppp=gp["declined_ppp"],
        nba_ppp=gp["nba_ppp"], gap=gp["gap"], gap_ci=[lo, hi],
        gap_select=gsel, gap_confirm=gcon, gap_confirm_ci=[clo, chi],
        beats_nba=beats, survives_holdout=survives, degenerate=degenerate,
        skill_vs_trivial=skill, manski_bounds=bounds)


def main():
    print("loading shot model + dataset (sorted-tail game split)...", flush=True)
    model = pickle.load(open(MODEL_PATH, "rb"))
    config = load_config(CONFIG)
    train_poss, test_poss = load_and_preprocess_dataset(config)

    print("extracting terminal shots...", flush=True)
    tr = extract(train_poss, "train")
    te = extract(test_poss, "test")

    # EV_shoot = P(make) * point_value over the 4 model features
    def add_ev(d):
        p_make = model.predict_proba(d["X"])[:, 1]
        ptval = np.where(d["is3"] == 1, 3.0, 2.0)
        d["p_make"] = p_make.astype(np.float32)
        d["ev"] = (p_make * ptval).astype(np.float32)
    add_ev(tr); add_ev(te)

    nba_ppp = float(te["pts"].mean())
    nba_ppp_train = float(tr["pts"].mean())
    # trivial floor: PPP of the 3PA subset of test shots ("shoot every 3")
    shoot_every_3_ppp = float(te["pts"][te["is3"] == 1].mean())
    print(f"\nTEST n={len(te['y'])} | NBA-behavior PPP={nba_ppp:.4f} | "
          f"shoot-every-3 floor PPP={shoot_every_3_ppp:.4f} | "
          f"EV_shoot range=[{te['ev'].min():.3f},{te['ev'].max():.3f}]\n", flush=True)

    # ---- RL agents (read gaps) -----------------------------------------------------
    rl = json.load(open(RL_RESULTS))
    rl_agents = [r for r in rl["results"]]

    # ---- (a) natural bar: EV must beat an average NBA possession (train PPP) --------
    headline = evaluate_at_bar(tr, te, bar=nba_ppp_train, n_boot=2000,
                               label=f"EV>train_NBA_PPP({nba_ppp_train:.3f})")

    # ---- (b) bar sweep -------------------------------------------------------------
    sweep = []
    for bar in [0.6, 0.8, 0.9, 1.0, nba_ppp_train, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6]:
        sweep.append(evaluate_at_bar(tr, te, bar=bar, n_boot=1000, label=f"EV>{bar:.3f}"))

    # ---- (c) matched-rate head-to-head vs each RL agent ----------------------------
    # bar chosen on TRAIN EV quantile to hit the target shoot-rate (no test leakage)
    matched = []
    for r in rl_agents:
        target = r["shoot_rate"]
        if target <= 0 or target >= 1:
            bar = -np.inf if target >= 1 else np.inf
        else:
            bar = float(np.quantile(tr["ev"], 1.0 - target))
        m = evaluate_at_bar(tr, te, bar=bar, n_boot=2000,
                            label=f"matched_to_{r['config']}(r={target:.3f})")
        m["rl_config"] = r["config"]; m["rl_agent"] = r["agent"]
        m["rl_shoot_rate"] = target; m["rl_endorsed_ppp"] = r["endorsed_ppp"]
        m["rl_gap"] = r["gap"]; m["rl_gap_ci"] = r["gap_ci"]
        m["ev_minus_rl_endorsed_ppp"] = m["endorsed_ppp"] - r["endorsed_ppp"]
        matched.append(m)

    out = dict(
        n_test_shots=int(len(te["y"])), nba_ppp=nba_ppp, nba_ppp_train=nba_ppp_train,
        shoot_every_3_ppp=shoot_every_3_ppp,
        policy="EV_shoot = P(make|4feats)*ptval; ENDORSE SHOOT iff EV_shoot > bar",
        headline=headline, sweep=sweep, matched_to_rl=matched,
        rl_reference=[{k: r[k] for k in ("config", "agent", "shoot_rate",
                       "endorsed_ppp", "gap", "gap_ci", "survives_holdout", "degenerate")}
                      for r in rl_agents])
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    json.dump(out, open(OUT_PATH, "w"), indent=2)

    # ---- report --------------------------------------------------------------------
    def line(m):
        s = m["skill_vs_trivial"]
        return (f"  bar={m['bar']:.3f} shoot%={m['shoot_rate']*100:5.1f} "
                f"endPPP={m['endorsed_ppp']:.3f} gap={m['gap']:+.4f} "
                f"CI[{m['gap_ci'][0]:+.4f},{m['gap_ci'][1]:+.4f}] "
                f"{'BEATS' if m['beats_nba'] else '~':5s} | "
                f"skill_vs_triv={s['skill']:+.4f} CI[{s['skill_ci'][0]:+.4f},{s['skill_ci'][1]:+.4f}] "
                f"{'REAL' if s['significant'] else ('worse' if s['worse'] else '~tie')}")

    print("=" * 110)
    print(f"HEADLINE  ({headline['label']}):")
    print(line(headline))
    b = headline["manski_bounds"]
    print(f"  Manski full-policy value bounds (pass branch unobserved): "
          f"[{b['policy_value_lower']:.4f}, {b['policy_value_upper']:.4f}]  "
          f"(n_declined={b['n_declined']})")
    print("\nBAR SWEEP:")
    for m in sweep:
        print(line(m))
    print("\nMATCHED-RATE HEAD-TO-HEAD vs RL agents (EV-greedy at the agent's shoot-rate):")
    print(f"  {'rl_config':22s} {'rate':>6s} {'EV_end':>7s} {'RL_end':>7s} {'EV-RL':>7s} "
          f"{'EV_gap':>8s} {'EV_skill':>9s}")
    for m in matched:
        s = m["skill_vs_trivial"]
        print(f"  {m['rl_config']:22s} {m['rl_shoot_rate']*100:5.1f}% "
              f"{m['endorsed_ppp']:7.3f} {m['rl_endorsed_ppp']:7.3f} "
              f"{m['ev_minus_rl_endorsed_ppp']:+7.3f} {m['gap']:+8.4f} {s['skill']:+9.4f}")
    print(f"\nNBA-behavior PPP bar={nba_ppp:.4f} | shoot-every-3 floor={shoot_every_3_ppp:.4f}")
    print(f"wrote {OUT_PATH}")
    return out


if __name__ == "__main__":
    main()
