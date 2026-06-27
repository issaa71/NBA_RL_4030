"""
stepD_signal_recovery.py  —  STEP D: re-attribution + falsifiable signal-recovery test (rigorous)

Handoff §8 Step D prescribes anchoring each terminal shot to the real play-by-play
(pbp_2015_16.csv carries true distance + made/miss). FALSIFIABLE SUCCESS TEST: post-fix shot-distance
histogram becomes unimodal AND distance-alone AUC climbs from ~0.49 (corrupted) to ~0.59.

CRITICAL METHOD NOTE (avoiding a tautology):
We must assign each processed shot its TRUE distance WITHOUT using its outcome. A naive
"match made-shots to made FG events, missed to missed" join is OUTCOME-LEAKING — AUC over the two
groups is invariant to within-stream shuffling, so it merely re-encodes the population fact that made
shots are closer (≈ pbp_signal.py's 0.588) and does NOT validate per-shot re-attribution. We instead:

  (A) STRICT per-shot test (valid, outcome-free): restrict to (game, shooter) pairs whose processed
      made/miss SEQUENCE exactly matches the PBP made/miss sequence; on those, assign PBP distance by
      CHRONOLOGICAL POSITION (not by outcome). Position j refers to the same real shot in both
      orderings, so the assigned distance is that shot's true distance. distance-AUC here is a clean
      per-shot recovery test.
  (B) Transparency control: the outcome-separated join's AUC + a within-stream permutation showing it
      is invariant (hence contaminated). Reported, not used as the headline.

Also: shooter-attribution integrity (exact made-count per game-shooter) — a clean, matching-artifact-
free confirmation of F3 Layer-2; the corrupted-vs-true distance histogram + >30ft gate (artifact-free);
open-question #1 shot_clock monotonicity; and the offensive-direction reflection signature.

Run:  venv/bin/python stepD_signal_recovery.py
"""
import os, sys, re, csv, json, pickle
import numpy as np
from collections import defaultdict

REPO = "/Users/issaahmed/Documents/School/AI4030/RL Project/NBA_Shot_Selection"
os.chdir(REPO); sys.path.insert(0, REPO)
csv.field_size_limit(10**7)

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
import evaluate_outcomes as E
from evaluate_outcomes import FIG_DIR

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PKL = os.path.join(REPO, "processed_possessions.pkl")
PBP = os.path.join(REPO, "pbp_2015_16.csv")
DIST_RE = re.compile(r"(\d+)'")


def robust_offensive_direction(made_shot_ball_xs, half_court_x=47.0):
    """Replacement for determine_offensive_direction's single-anchor logic (02_segment:283):
    MAJORITY VOTE over many made-shot ball_x instead of the last one. Provided for the full re-seg;
    the falsifiable test does not need it (PBP distance is direction-invariant)."""
    xs = np.asarray(made_shot_ball_xs, dtype=float)
    if len(xs) == 0:
        return None
    return bool(np.mean(xs > half_court_x) > 0.5)


def load_processed_shots():
    print("loading processed_possessions.pkl (raw, original ids)...", flush=True)
    with open(PKL, "rb") as f:
        poss = pickle.load(f)
    games = defaultdict(list)
    for p in poss:
        games[str(p[0].get("game_id", "unknown"))].append(p)
    gids = sorted(games.keys())
    split = int(len(gids) * 0.8)
    train_g = set(gids[:split])
    print(f"  possessions={len(poss)}  games={len(gids)}  train={len(train_g)} test={len(gids)-len(train_g)}",
          flush=True)
    shots = []
    for gid in gids:
        for p in games[gid]:
            t = p[-1]
            if t.get("action") != 0:
                continue
            try:
                gint = int(gid)
            except Exception:
                continue
            shots.append(dict(
                game=gint, gid_str=gid,
                shooter=int(t.get("ball_handler_player_id", 0) or 0),
                made=1 if t.get("shot_made") else 0,
                corr_dist=float(t.get("distance_to_basket", np.nan)),
                shot_clock=float(t.get("shot_clock", 24.0) or 24.0),
                is_test=(gid not in train_g),
            ))
    return shots, gids, train_g


def parse_pbp_fg(game_ints):
    """{game_int: {shooter_id: [ (pbp_dist, made) in EVENTNUM order ]}}."""
    want = set(game_ints)
    per = defaultdict(lambda: defaultdict(list))
    rows = []
    with open(PBP, newline="") as f:
        r = csv.DictReader(f)
        for row in r:
            et = row.get("EVENTMSGTYPE")
            if et not in ("1", "2"):
                continue
            try:
                g = int(row.get("GAME_ID"))
            except Exception:
                continue
            if g not in want:
                continue
            try:
                shooter = int(float(row.get("PLAYER1_ID") or 0))
            except Exception:
                shooter = 0
            try:
                evn = int(row.get("EVENTNUM"))
            except Exception:
                evn = 0
            desc = (row.get("HOMEDESCRIPTION") or "") + " " + (row.get("VISITORDESCRIPTION") or "")
            m = DIST_RE.search(desc)
            if m:
                d = float(m.group(1))
            elif re.search(r"layup|dunk", desc, re.I):
                d = 1.0  # rim attempts carry no explicit number (made OR missed -> no outcome leak)
            else:
                d = np.nan
            made = 1 if et == "1" else 0
            rows.append((g, shooter, evn, d, made))
    rows.sort(key=lambda x: (x[0], x[1], x[2]))
    for g, shooter, evn, d, made in rows:
        per[g][shooter].append((d, made))
    return per


def build_matches(shots, pbp):
    """Returns:
      strict_dist : per-shot true distance assigned by POSITION on (game,shooter) pairs whose
                    made/miss sequence exactly matches PBP (outcome-free, valid per-shot).
      sep_dist    : per-shot distance from the outcome-separated join (contaminated; for the control).
      sep_madestream : 1 if this shot's sep_dist came from the made-stream (for permutation control).
      diag        : dict of diagnostics.
    """
    by = defaultdict(list)
    for i, s in enumerate(shots):
        by[(s["game"], s["shooter"])].append(i)
    strict_dist = np.full(len(shots), np.nan)
    sep_dist = np.full(len(shots), np.nan)
    sep_made = np.zeros(len(shots), dtype=bool)
    shooter_valid = 0; shooter_total = 0
    count_pairs = 0; count_made_exact = 0
    strict_pairs = 0; strict_shots = 0
    for (g, shooter), idxs in by.items():
        pbp_list = pbp.get(g, {}).get(shooter, [])
        shooter_total += len(idxs)
        if pbp_list:
            shooter_valid += len(idxs)
        pbp_made = [d for (d, made) in pbp_list if made == 1]
        pbp_miss = [d for (d, made) in pbp_list if made == 0]
        proc_made = [i for i in idxs if shots[i]["made"] == 1]
        proc_miss = [i for i in idxs if shots[i]["made"] == 0]
        # (1) outcome-separated join (contaminated control)
        for k, i in enumerate(proc_made):
            if k < len(pbp_made):
                sep_dist[i] = pbp_made[k]; sep_made[i] = True
        for k, i in enumerate(proc_miss):
            if k < len(pbp_miss):
                sep_dist[i] = pbp_miss[k]; sep_made[i] = False
        # shooter-attribution integrity (made-count exact)
        if pbp_list:
            count_pairs += 1
            if len(proc_made) == len(pbp_made):
                count_made_exact += 1
        # (2) STRICT per-shot join: full made/miss sequence must match, assign by position
        proc_seq = [shots[i]["made"] for i in idxs]
        pbp_seq = [made for (d, made) in pbp_list]
        if len(proc_seq) == len(pbp_seq) and proc_seq == pbp_seq and len(proc_seq) > 0:
            strict_pairs += 1
            for j, i in enumerate(idxs):
                strict_dist[i] = pbp_list[j][0]  # true distance by position (outcome-free)
                strict_shots += 1
    diag = dict(shooter_valid=shooter_valid, shooter_total=shooter_total,
                count_pairs=count_pairs, count_made_exact=count_made_exact,
                strict_pairs=strict_pairs, strict_shots=strict_shots)
    return strict_dist, sep_dist, sep_made, diag


def auc_closer(y, dist):
    return roc_auc_score(y, -dist)  # closer should make more


def main():
    shots, gids, train_g = load_processed_shots()
    game_ints = sorted({s["game"] for s in shots})
    print(f"parsing PBP FG events for {len(game_ints)} games...", flush=True)
    pbp = parse_pbp_fg(game_ints)
    strict_dist, sep_dist, sep_made, diag = build_matches(shots, pbp)

    n = len(shots)
    corr = np.array([s["corr_dist"] for s in shots])
    made = np.array([s["made"] for s in shots])
    is_test = np.array([s["is_test"] for s in shots])
    gid_arr = np.array([s["gid_str"] for s in shots])
    sc = np.array([s["shot_clock"] for s in shots])

    print("\n" + "=" * 92)
    print("STEP D — match quality (processed terminal shots <-> real PBP FG events)")
    print("=" * 92)
    print(f"  processed terminal shots: {n}")
    print(f"  shooter-validity (processed shooter is a real FG shooter in that game): "
          f"{diag['shooter_valid']/diag['shooter_total']*100:.1f}%")
    print(f"  shooter-ATTRIBUTION integrity (game,shooter pairs w/ EXACT made-count match): "
          f"{diag['count_made_exact']}/{diag['count_pairs']} "
          f"({diag['count_made_exact']/diag['count_pairs']*100:.1f}%)  [~100% if attribution were clean]")
    print(f"  STRICT subset (full made/miss sequence matches PBP): {diag['strict_pairs']} pairs, "
          f"{diag['strict_shots']} shots ({diag['strict_shots']/n*100:.1f}% of all shots)")

    # ---------- (A) STRICT per-shot falsifiable test (valid, outcome-free) ----------
    strict_ok = (~np.isnan(strict_dist))
    test_strict = is_test & strict_ok
    tr_strict = (~is_test) & strict_ok
    y_te = made[test_strict]; d_te = strict_dist[test_strict]; dc_te = corr[test_strict]
    g_te = gid_arr[test_strict]
    auc_corr = auc_closer(y_te, dc_te)
    auc_pbp = auc_closer(y_te, d_te)
    far_corr = np.mean(dc_te > 30) * 100
    far_pbp = np.mean(d_te > 30) * 100

    print("\n" + "=" * 92)
    print("FALSIFIABLE SUCCESS TEST — STRICT per-shot, outcome-free (the valid headline)")
    print("=" * 92)
    print(f"  held-out strict-matched shots: {test_strict.sum()}  (FG%={y_te.mean()*100:.1f})")
    print(f"  distance-alone AUC, CORRUPTED distance     : {auc_corr:.4f}   (expected ~0.49)")
    print(f"  distance-alone AUC, TRUE PBP distance       : {auc_pbp:.4f}   (target ~0.59)")
    print(f"  shots >30ft, CORRUPTED : {far_corr:.1f}%   |  TRUE PBP : {far_pbp:.2f}%  (gate <5%)")
    gate_pass = far_pbp < 5.0
    auc_climb = (auc_pbp >= 0.57) and (auc_pbp - auc_corr >= 0.05)
    success = gate_pass and auc_climb
    print(f"  >> GATE (<5% >30ft): {'PASS' if gate_pass else 'FAIL'}")
    print(f"  >> AUC CLIMB (TRUE>=0.57 and +>=0.05): {'PASS' if auc_climb else 'FAIL'}")
    print(f"  >> STEP-D SIGNAL-RECOVERY (strict per-shot): "
          f"{'*** PASS — signal recoverable by correct attribution ***' if success else 'FAIL'}")

    # ---------- (B) transparency: outcome-separated control + permutation invariance ----------
    test_sep = is_test & (~np.isnan(sep_dist))
    y_s = made[test_sep]; d_s = sep_dist[test_sep]; ms = sep_made[test_sep]
    auc_sep = auc_closer(y_s, d_s)
    rng = np.random.default_rng(0)
    d_perm = d_s.copy()
    for grp in (ms, ~ms):  # shuffle distances WITHIN each outcome stream
        idx = np.where(grp)[0]
        d_perm[idx] = rng.permutation(d_s[idx])
    auc_perm = auc_closer(y_s, d_perm)
    print("\n  [control] outcome-SEPARATED join (made->made,miss->miss) AUC = "
          f"{auc_sep:.4f}; after within-stream shuffle = {auc_perm:.4f}")
    print("  [control] near-identical => that number is the population made-vs-miss distance gap,")
    print("            NOT per-shot recovery. This is why the STRICT test above is the valid one.")

    # ---------- shot-quality model on STRICT subset, graded on the Step-A metric ----------
    base = float(made[tr_strict].mean())
    lr = LogisticRegression(max_iter=1000).fit(strict_dist[tr_strict].reshape(-1, 1), made[tr_strict])
    p_pbp = lr.predict_proba(d_te.reshape(-1, 1))[:, 1]
    lrc = LogisticRegression(max_iter=1000).fit(corr[tr_strict].reshape(-1, 1), made[tr_strict])
    p_corr = lrc.predict_proba(dc_te.reshape(-1, 1))[:, 1]
    entries = {"base_rate": np.full(len(y_te), base),
               "logistic_corrupted_dist": p_corr,
               "logistic_TRUE_pbp_dist": p_pbp}
    res = E.evaluate_predictors(entries, y_te, g_te,
                                os.path.join(FIG_DIR, "stepD_reliability.png"),
                                "STEP D — TRUE-distance shot-quality (strict subset) vs corrupted vs base-rate",
                                ref_keys=("base_rate",))

    print("\n  realized FG% by TRUE PBP distance bucket (strict held-out shots):")
    for lo, hi in [(0, 3), (3, 6), (6, 10), (10, 16), (16, 22), (22, 24), (24, 30), (30, 50)]:
        m = (d_te >= lo) & (d_te < hi)
        if m.sum() > 30:
            print(f"    [{lo:2d},{hi:2d})ft  n={m.sum():5d}  FG%={y_te[m].mean()*100:.1f}")

    # ---------- distance histograms (DISTRIBUTION is pairing-independent => use the large matched
    # set; the SET of assigned values is the set of real PBP distances regardless of pairing) -------
    te_sep = is_test & (~np.isnan(sep_dist))
    dc_big = corr[te_sep]; dt_big = sep_dist[te_sep]
    far_corr_big = np.mean(dc_big > 30) * 100
    far_true_big = np.mean(dt_big > 30) * 100
    plt.figure(figsize=(11, 4))
    bins = np.linspace(0, 50, 51)
    plt.subplot(1, 2, 1)
    plt.hist(dc_big, bins=bins, color="#c0392b", alpha=0.85)
    plt.axvline(30, color="k", ls="--", lw=1)
    plt.title(f"CORRUPTED distance — {te_sep.sum()} test shots\n{far_corr_big:.1f}% >30ft (reflected far-spike)")
    plt.xlabel("distance to basket (ft)"); plt.ylabel("shots")
    plt.subplot(1, 2, 2)
    plt.hist(dt_big, bins=bins, color="#27ae60", alpha=0.85)
    plt.axvline(30, color="k", ls="--", lw=1)
    plt.title(f"TRUE PBP distance — same shots\n{far_true_big:.2f}% >30ft (realistic, unimodal)")
    plt.xlabel("distance to basket (ft)"); plt.ylabel("shots")
    plt.tight_layout()
    hist_png = os.path.join(FIG_DIR, "stepD_distance_hist.png")
    plt.savefig(hist_png, dpi=130, bbox_inches="tight"); plt.close()
    print(f"distance histogram (n={te_sep.sum()}) -> {hist_png}")

    # cache per-shot arrays so this never needs the 864MB pickle again
    np.savez_compressed(os.path.join(REPO, "eval_cache", "stepD_arrays.npz"),
                        corr=corr, made=made, is_test=is_test, sep_dist=sep_dist,
                        strict_dist=strict_dist, sep_made=sep_made, gid=gid_arr, sc=sc)

    # ---------- open question #1: is shot_clock real or artifact? ----------
    print("\n" + "=" * 92)
    print("OPEN QUESTION #1 — is shot_clock a real signal or a segmentation artifact?")
    print("=" * 92)
    sc_te = sc[is_test]; y_all = made[is_test]
    print("  FG% by shot_clock bucket (real ball: early-clock transition shots make MORE):")
    for lo, hi in [(0, 4), (4, 7), (7, 12), (12, 18), (18, 23.9), (23.9, 24.1)]:
        m = (sc_te >= lo) & (sc_te < hi)
        if m.sum() > 50:
            print(f"    sc[{lo},{hi}) n={m.sum():6d} FG%={y_all[m].mean()*100:.1f}")
    print(f"    shot_clock==24.0 exactly: {np.mean(sc_te == 24.0)*100:.1f}% (missing conflated with fresh)")

    print("\n  per-game far-shot fraction (>35ft) — reflection signature:")
    by_game = defaultdict(list)
    for s in shots:
        by_game[s["gid_str"]].append(s["corr_dist"])
    fracs = np.array([np.mean(np.array(ds) > 35) for ds in by_game.values() if len(ds) >= 20])
    hist, edges = np.histogram(fracs, bins=[0, .1, .2, .3, .4, .5, .6, .7, .8, .9, 1.0])
    for i, h in enumerate(hist):
        print(f"    [{edges[i]:.1f},{edges[i+1]:.1f}) far-frac: {h} games")
    print(f"    mean far-frac/game={fracs.mean():.2f} median={np.median(fracs):.2f}")

    out = {
        "diag": diag,
        "strict_test": {"n_test": int(test_strict.sum()), "auc_corrupted": float(auc_corr),
                        "auc_true_pbp": float(auc_pbp), "far_pct_corrupted": float(far_corr),
                        "far_pct_true": float(far_pbp), "gate_pass": bool(gate_pass),
                        "auc_climb": bool(auc_climb), "success": bool(success)},
        "control_outcome_separated": {"auc": float(auc_sep), "auc_within_stream_shuffled": float(auc_perm)},
        "stepA_metric_strict": res,
    }
    with open(os.path.join(REPO, "eval_cache", "stepD_results.json"), "w") as f:
        json.dump(out, f, indent=2)
    print("\nwrote eval_cache/stepD_results.json")
    print("DONE")


if __name__ == "__main__":
    main()
