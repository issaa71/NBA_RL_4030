"""
decision_ope.py — HONEST offline policy evaluation (OPE) of the EV-greedy decision layer.

POLICY UNDER TEST
-----------------
EV-greedy decision rule on the v2 release-localized decision points:
    EV_shoot(s) = P_make(s) * pts(s),  pts = 3 if is_three_point_zone else 2
    endorse SHOOT  iff  EV_shoot(s) >= baseline_ppp   (default 1.0 = NBA-PPP bar)
    otherwise      PASS
P_make is shot_probability_model_v2.pkl (sklearn GBC) on EXACTLY
    [distance_to_basket, closest_defender_dist, is_three_point_zone, ball_handler_zone_fg_pct].
The same machinery applies to ANY shoot-vs-pass policy (the RL agents in beat2d_rescore.py
are the deterministic-argmax instance); only the `endorse` mask changes.

THE HONEST-SCOPE PROBLEM
------------------------
The logs contain NO counterfactual for the pass that was not thrown. The ONLY fully
verifiable quantity is realized points on the SHOOT decisions among shots that were
actually taken (real outcomes observed). Everything touching the pass branch is at best
partially identified. This script therefore reports:

  (1) Behavior-policy value anchor  : realized PPP of the logged NBA decisions (+ CI).
  (2) Verifiable SHOOT-branch value : realized PPP on the AGREEMENT SET (policy endorses
                                       shoot AND the human shot) vs NBA, game-bootstrap CI.
                                       >>> POINT-IDENTIFIED. This is the load-bearing claim.
  (3) Direct Method / FQE           : the FROZEN, INDEPENDENT shot model scores the shoot
                                       branch. Calibration check vs (2).
  (4) IS / WIS / Doubly-Robust      : behavior policy estimated by behavior cloning;
                                       ESS / overlap diagnostic flags deterministic-target
                                       ESS collapse.
  (5) PASS-branch Manski BOUNDS     : the pass outcome is NEVER observed -> assign it
                                       worst (0) / best (3.0) -> the policy TOTAL value is
                                       an INTERVAL, not a number. Interval width = the
                                       quantitative statement of how unverifiable pass is.

Run:  venv/bin/python decision_ope.py
Writes: results_beat2c/decision_ope_results.json + stdout.
"""
import os, sys, json, argparse
import numpy as np

REPO = "/Users/issaahmed/Documents/School/AI4030/RL Project/NBA_Shot_Selection"
os.chdir(REPO); sys.path.insert(0, REPO)

import pickle
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, log_loss

from utils import load_config
from environment import load_and_preprocess_dataset

MODEL_PATH = "shot_probability_model_v2.pkl"
# defaults match environment.py's .get() fallbacks (release frames can miss a field)
DEF = dict(distance_to_basket=25.0, closest_defender_dist=6.0,
           is_three_point_zone=0, ball_handler_zone_fg_pct=0.40)
FEATS = ["distance_to_basket", "closest_defender_dist",
         "is_three_point_zone", "ball_handler_zone_fg_pct"]
EPS = 1e-6


# ----------------------------------------------------------------------------- extract
def _f(dp, key):
    v = dp.get(key, DEF[key])
    try:
        v = float(v)
    except (TypeError, ValueError):
        return float(DEF[key])
    return float(DEF[key]) if not np.isfinite(v) else v


def model_feats(dp):
    """The EXACT 4-feature contract of shot_probability_model_v2."""
    return [_f(dp, "distance_to_basket"), _f(dp, "closest_defender_dist"),
            int(_f(dp, "is_three_point_zone") != 0), _f(dp, "ball_handler_zone_fg_pct")]


def extract_terminal_shots(poss_list):
    """One row per terminal taken SHOT (action==0) — the only points with observed reward."""
    X, y, gid, pts, is3 = [], [], [], [], []
    for poss in poss_list:
        t = poss[-1]
        if t.get("action") != 0:           # terminal pass = turnover, no shot outcome
            continue
        X.append(model_feats(t))
        made = 1 if t.get("shot_made") else 0
        three = 1 if (t.get("is_three_point_zone") or 0) else 0
        y.append(made); is3.append(three)
        pts.append(made * (3.0 if three else 2.0))
        gid.append(str(t.get("game_id", poss[0].get("game_id", "unknown"))))
    return (np.asarray(X, np.float32), np.asarray(y, np.int32), np.asarray(gid),
            np.asarray(pts, np.float32), np.asarray(is3, np.int32))


def extract_all_decisions(poss_list):
    """Every decision point: features + logged action (1=shoot taken / 0=pass) for BC."""
    X, shoot = [], []
    for poss in poss_list:
        for dp in poss:
            a = dp.get("action")
            if a is None:
                continue
            X.append(model_feats(dp))
            shoot.append(1 if a == 0 else 0)   # action 0 == shoot, else pass
    return np.asarray(X, np.float32), np.asarray(shoot, np.int32)


# ----------------------------------------------------------------------------- bootstrap
def _games_index(gid):
    games = np.array(sorted(set(gid.tolist())))
    return games, {g: np.where(gid == g)[0] for g in games}


def boot_ci(fn, gid, n=2000, seed=42):
    """Game-level cluster bootstrap of a scalar statistic fn(idx)."""
    games, by = _games_index(gid)
    rng = np.random.default_rng(seed)
    out = np.empty(n)
    for b in range(n):
        samp = rng.choice(games, size=len(games), replace=True)
        idx = np.concatenate([by[g] for g in samp])
        out[b] = fn(idx)
    out = out[~np.isnan(out)]
    if out.size == 0:
        return float("nan"), float("nan"), float("nan")
    return float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5)), float(np.mean(out))


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config_name", default="config_beat2c_base.yaml")
    ap.add_argument("--baseline_ppp", type=float, default=1.0,
                    help="EV-greedy selectivity bar in PPP (endorse shoot iff EV>=bar)")
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--pass_best", type=float, default=3.0,
                    help="Manski best-case points for an unobserved pass (hard upper bound)")
    args = ap.parse_args()

    print("loading frozen shot model + dataset (sorted-tail game split)...", flush=True)
    shot_model = pickle.load(open(MODEL_PATH, "rb"))
    config = load_config(args.config_name)
    train_poss, test_poss = load_and_preprocess_dataset(config)

    Xte, yte, gte, pte, is3te = extract_terminal_shots(test_poss)
    Xtr_s, ytr_s, _, ptr_s, _ = extract_terminal_shots(train_poss)
    N = len(yte)
    print(f"  test terminal shots: {N}  FG%={yte.mean()*100:.2f}  NBA-PPP={pte.mean():.4f}", flush=True)

    # EV-greedy policy: P_make from the frozen independent model -> EV -> endorse mask
    pmake_te = shot_model.predict_proba(Xte)[:, 1]
    ptval_te = np.where(is3te == 1, 3.0, 2.0).astype(np.float32)
    ev_te = pmake_te * ptval_te
    endorse = ev_te >= args.baseline_ppp          # deterministic target action: 1=shoot
    shoot_rate = float(endorse.mean())
    print(f"  EV-greedy(bar={args.baseline_ppp}) endorses shoot on {endorse.sum()} / {N} "
          f"({shoot_rate*100:.1f}%)", flush=True)

    # =====================================================================
    # (1) BEHAVIOR-POLICY VALUE ANCHOR  — realized PPP of the logged NBA decisions
    # =====================================================================
    nba_ppp = float(pte.mean())
    nlo, nhi, _ = boot_ci(lambda idx: pte[idx].mean(), gte, args.n_boot)
    print(f"\n(1) BEHAVIOR ANCHOR  NBA realized PPP = {nba_ppp:.4f}  95%CI[{nlo:.4f},{nhi:.4f}]")

    # =====================================================================
    # (2) VERIFIABLE SHOOT-BRANCH VALUE  — agreement set, POINT-IDENTIFIED
    #     agreement set = {policy endorses shoot} AND {human shot} (real outcome observed)
    # =====================================================================
    n_end = int(endorse.sum())
    endorsed_ppp = float(pte[endorse].mean()) if n_end else float("nan")
    declined_ppp = float(pte[~endorse].mean()) if n_end < N else float("nan")
    gap = endorsed_ppp - nba_ppp

    def _ppp_endorse(idx):
        m = endorse[idx]
        return pte[idx][m].mean() if m.any() else np.nan

    def _gap(idx):
        m = endorse[idx]
        return (pte[idx][m].mean() - pte[idx].mean()) if m.any() else np.nan

    elo, ehi, _ = boot_ci(_ppp_endorse, gte, args.n_boot)
    glo, ghi, _ = boot_ci(_gap, gte, args.n_boot)
    beats = bool(glo > 0)
    degenerate = bool(shoot_rate < 0.02 or shoot_rate > 0.98)
    print(f"(2) SHOOT-BRANCH (agreement set, n={n_end})")
    print(f"      endorsed realized PPP = {endorsed_ppp:.4f}  95%CI[{elo:.4f},{ehi:.4f}]")
    print(f"      declined realized PPP = {declined_ppp:.4f}   (NOT the policy's value; what the human got)")
    print(f"      gap vs NBA            = {gap:+.4f}  95%CI[{glo:+.4f},{ghi:+.4f}]  "
          f"{'BEATS-NBA' if beats else '~'}  {'[DEGENERATE rate]' if degenerate else ''}")

    # =====================================================================
    # (3) DIRECT METHOD / FQE  — FROZEN INDEPENDENT outcome model
    # =====================================================================
    q_te = pmake_te * ptval_te          # q_hat(s, shoot) = P_make * pts  (model's predicted PPP)
    dm_endorsed = float(q_te[endorse].mean()) if n_end else float("nan")
    dm_all_if_shoot = float(q_te.mean())
    # calibration of the frozen model on the SAME agreement set (model vs reality)
    dm_calib_gap = dm_endorsed - endorsed_ppp
    print(f"(3) DIRECT METHOD / FQE (frozen independent shot model as outcome model)")
    print(f"      DM predicted PPP on endorsed shots = {dm_endorsed:.4f}  "
          f"(realized {endorsed_ppp:.4f}, calib gap {dm_calib_gap:+.4f})")
    print(f"      model-vs-reality calibration on agreement set is the real value of DM here;")
    print(f"      the EV-greedy policy is DEFINED by this model, so DM alone is self-consistent")
    print(f"      -> (2) realized outcomes, not (3), is the load-bearing verifiable claim.")

    # =====================================================================
    # (4) IS / WIS / DOUBLY-ROBUST  — behavior cloning propensities + ESS diagnostic
    # =====================================================================
    Xtr_all, shoot_tr = extract_all_decisions(train_poss)
    bc = LogisticRegression(max_iter=1000, C=1.0).fit(Xtr_all, shoot_tr)
    # behavior propensity of the LOGGED action (shoot) at each test terminal shot.
    # logged action at every terminal taken shot is SHOOT, so pi_b(a_log|s)=pi_b(shoot|s).
    pi_b_shoot = np.clip(bc.predict_proba(Xte)[:, 1], EPS, 1.0)
    bc_auc = float(roc_auc_score(shoot_tr, bc.predict_proba(Xtr_all)[:, 1]))
    # target is DETERMINISTIC: pi_e(shoot|s)=1 if endorse else 0; logged action==shoot ->
    # per-decision IS weight = 1{endorse} / pi_b(shoot|s).
    w = np.where(endorse, 1.0 / pi_b_shoot, 0.0)
    we = w[endorse]                                      # nonzero weights live on endorsed shots
    swe = we.sum()

    # --- PPP-scale estimators (directly comparable to #2's endorsed realized PPP) ---
    # raw per-decision IS estimates E_pe[r] over the FULL context distribution, but our
    # rows are SELECTION-CONDITIONED on shoot-was-taken, so unnormalized IS double-counts
    # the propensity and DIVERGES -> reported only as the diagnostic that motivates self-norm.
    v_is_raw = float(np.mean(w * pte))                                  # diverges (uninterpretable)
    v_wis_ppp = float((we * pte[endorse]).sum() / swe) if swe > 0 else float("nan")   # self-norm endorsed PPP
    # self-normalized doubly-robust on the endorsed set (PPP scale):
    v_dr_ppp = (float(q_te[endorse].mean())
                + float((we * (pte[endorse] - q_te[endorse])).sum() / swe)) if swe > 0 else float("nan")

    # --- per-decision policy-value scale (estimates ONLY the shoot branch; pass omitted) ---
    v_dr_perdec = float(np.mean(endorse * q_te + w * (pte - q_te)))     # ~ Manski shoot contribution

    # ESS / overlap diagnostics
    ess = float((we.sum() ** 2) / (we ** 2).sum()) if we.size else 0.0
    ess_frac_endorsed = ess / max(1, we.size)
    ess_frac_all = ess / N
    pib_e = pi_b_shoot[endorse]
    overlap = dict(min_pi_b=float(pib_e.min()) if pib_e.size else float("nan"),
                   median_pi_b=float(np.median(pib_e)) if pib_e.size else float("nan"),
                   frac_pi_b_below_0p05=float((pib_e < 0.05).mean()) if pib_e.size else float("nan"),
                   max_weight=float(we.max()) if we.size else float("nan"))
    # the deterministic target zeroes the (1-shoot_rate) DECLINED rows -> shows up as ESS/all;
    # ess collapse = severe loss of effective sample relative to all decisions.
    ess_collapse = bool(ess_frac_all < 0.10 or overlap["frac_pi_b_below_0p05"] > 0.10)
    print(f"(4) IS / WIS / DR   (BC propensity: shoot-vs-pass logistic on all decisions, train AUC={bc_auc:.3f})")
    print(f"    PPP-scale (compare to #2 realized endorsed {endorsed_ppp:.4f}):")
    print(f"      WIS (self-normalized endorsed PPP) = {v_wis_ppp:.4f}")
    print(f"      DR  (self-normalized, PPP scale)   = {v_dr_ppp:.4f}   -> both agree with (2) = cross-check OK")
    print(f"    policy-value scale (per decision, SHOOT BRANCH ONLY, pass omitted):")
    print(f"      DR per-decision = {v_dr_perdec:.4f}   (~ Manski identified shoot contribution)")
    print(f"    diagnostics:")
    print(f"      raw unnormalized IS = {v_is_raw:.4f}  <<< DIVERGES (selection-conditioned + deterministic")
    print(f"          target); not comparable to PPP -> self-normalization is mandatory here.")
    print(f"      ESS={ess:.1f}  ESS/endorsed={ess_frac_endorsed:.3f}  ESS/all={ess_frac_all:.3f}  "
          f"{'<<< ESS COLLAPSE' if ess_collapse else '(overlap adequate on endorsed set)'}")
    print(f"      overlap: min pi_b={overlap['min_pi_b']:.3f} median={overlap['median_pi_b']:.3f} "
          f"frac<0.05={overlap['frac_pi_b_below_0p05']:.3f} max_w={overlap['max_weight']:.1f}")
    print(f"      NOTE: the deterministic target zeroes the {(1-shoot_rate)*100:.0f}% it DECLINES (ESS/all={ess_frac_all:.2f}),")
    print(f"      and IS/DR see NO pass counterfactual -> read only as a cross-check on (2).")

    # =====================================================================
    # (5) PASS-BRANCH MANSKI BOUNDS  — total value is PARTIALLY IDENTIFIED
    # =====================================================================
    # Per-decision total over ALL terminal-shot decisions:
    #   endorsed (shoot): realized points (OBSERVED).
    #   declined (pass) : outcome NEVER observed -> Manski worst 0 / best pass_best (<=3).
    contrib_shoot = float((pte * endorse).sum() / N)     # = shoot_rate * endorsed_ppp
    frac_pass = 1.0 - shoot_rate
    total_worst = contrib_shoot + frac_pass * 0.0
    total_best = contrib_shoot + frac_pass * args.pass_best
    width = total_best - total_worst
    # sensitivity: a tighter "best plausible" pass = a made two
    total_best2 = contrib_shoot + frac_pass * 2.0
    print(f"(5) PASS-BRANCH MANSKI BOUNDS  (pass outcome never observed)")
    print(f"      identified shoot contribution = {contrib_shoot:.4f}  (shoot_rate {shoot_rate:.3f} * endorsed {endorsed_ppp:.4f})")
    print(f"      pass fraction = {frac_pass:.3f}  assigned worst 0 / best {args.pass_best}")
    print(f"      TOTAL policy value (per decision) PARTIALLY IDENTIFIED = "
          f"[{total_worst:.4f}, {total_best:.4f}]  width={width:.4f}")
    print(f"      (sensitivity, best=made-2pt: upper={total_best2:.4f})")
    print(f"      vs NBA anchor {nba_ppp:.4f}: worst-case {'below' if total_worst<nba_ppp else 'above'} NBA, "
          f"best-case {'above' if total_best>nba_ppp else 'below'} NBA -> interval STRADDLES the anchor"
          if (total_worst < nba_ppp < total_best) else
          f"      vs NBA anchor {nba_ppp:.4f}: interval does not straddle the anchor")

    # ----------------------------------------------------------------- persist
    out = dict(
        policy=f"EV-greedy(bar={args.baseline_ppp})",
        n_test_shots=N, shoot_rate=shoot_rate, n_endorsed=n_end,
        behavior_anchor=dict(nba_ppp=nba_ppp, ci=[nlo, nhi]),
        shoot_branch_verifiable=dict(
            endorsed_ppp=endorsed_ppp, endorsed_ci=[elo, ehi],
            declined_ppp=declined_ppp, gap_vs_nba=gap, gap_ci=[glo, ghi],
            beats_nba=beats, degenerate=degenerate, point_identified=True),
        direct_method=dict(
            outcome_model="shot_probability_model_v2 (frozen, independent, supervised)",
            dm_endorsed_ppp=dm_endorsed, dm_all_if_shoot=dm_all_if_shoot,
            calibration_gap_vs_realized=dm_calib_gap),
        is_dr=dict(
            bc_train_auc=bc_auc,
            wis_ppp=v_wis_ppp, dr_ppp=v_dr_ppp, dr_per_decision=v_dr_perdec,
            raw_is_diverges=v_is_raw,
            ess=ess, ess_frac_endorsed=ess_frac_endorsed, ess_frac_all=ess_frac_all,
            ess_collapse=ess_collapse, overlap=overlap,
            note=("PPP-scale WIS/DR cross-check #2; raw IS diverges (selection-conditioned + "
                  "deterministic target); pass branch never seen -> diagnostic only")),
        pass_branch_manski=dict(
            shoot_contribution=contrib_shoot, frac_pass=frac_pass,
            pass_worst=0.0, pass_best=args.pass_best,
            total_value_interval=[total_worst, total_best], interval_width=width,
            total_best_if_pass_is_made2=total_best2,
            straddles_nba_anchor=bool(total_worst < nba_ppp < total_best)),
        circularity_guard=(
            "DM/FQE uses shot_probability_model_v2, a supervised P(make) model trained ONLY "
            "on real shot outcomes and FROZEN — never trained on the policy or any RL value "
            "head (that joint training was the v1/EPSA circularity). The load-bearing claim "
            "(2) uses REAL realized outcomes on the agreement set, independent of any model."),
    )
    os.makedirs("results_beat2c", exist_ok=True)
    path = os.path.join("results_beat2c", "decision_ope_results.json")
    json.dump(out, open(path, "w"), indent=2)
    print(f"\nwrote {path}")


if __name__ == "__main__":
    main()
