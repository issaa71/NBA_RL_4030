"""
analytics.py — the team-relevant deliverables a calibrated shot-quality model enables.

Turns P(make) into the metrics NBA analytics groups actually use (Chang/Second Spectrum ESQ/EFG+ framing):
  1. SHOT-MAKING over expected (EFG+ / qSI): per shooter, actual make-rate − expected (model), shrunk
     (empirical Bayes) -> "makes more/fewer than his shots deserve." Also POINTS ADDED (xPoints).
  2. SHOT-SELECTION quality: per player/team, average EXPECTED points of shots taken (the Moreyball diet),
     independent of whether they went in.
  3. DEFENSIVE rim protection / contest (DFG% DIFF%): per nearest-defender, FG% allowed BELOW expected.
All on **cross-fitted** expected FG% (5-fold by GAME, leak-free; the model has no player identity, so
actual − expected is a clean skill estimate), with face-validity anchors and a split-half stability check.

Run: venv/bin/python analytics.py
"""
import os, sys, json, pickle
import numpy as np
from collections import defaultdict

REPO = "/Users/issaahmed/Documents/School/AI4030/RL Project/NBA_Shot_Selection"
os.chdir(REPO); sys.path.insert(0, REPO)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.calibration import CalibratedClassifierCV
import shot_quality as SQ
import improve as I

BEST = SQ.TRACK_FEATURES + ["pd", "is3", "shot_type"]
CAT = [i for i, n in enumerate(BEST) if n == "shot_type"]


def player_names():
    """offline id->name from nba_api static data (no network)."""
    try:
        from nba_api.stats.static import players
        return {p["id"]: p["full_name"] for p in players.get_players()}
    except Exception:
        return {}


def crossfit_xfg(rows, skill):
    """Out-of-fold (5-fold by GAME) calibrated P(make) for every shot — leak-free."""
    games = sorted(set(int(r["game"]) for r in rows))
    rng = np.random.default_rng(0); perm = list(games); rng.shuffle(perm)
    fold = {g: i % 5 for i, g in enumerate(perm)}
    y = np.array([r["made"] for r in rows], int)
    X = I.matrix(rows, BEST, skill)
    xfg = np.full(len(rows), np.nan)
    foldid = np.array([fold[int(r["game"])] for r in rows])
    for k in range(5):
        tri = foldid != k; tei = foldid == k
        m = CalibratedClassifierCV(HistGradientBoostingClassifier(
            max_iter=300, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=80,
            l2_regularization=1.0, early_stopping=True, validation_fraction=0.12, n_iter_no_change=20,
            random_state=0, categorical_features=CAT), method="isotonic", cv=3)
        m.fit(X[tri], y[tri])
        xfg[tei] = m.predict_proba(X[tei])[:, 1]
    return xfg


def leaderboard(keyfn, rows, xfg, made, ptval, K, min_n):
    """Aggregate over a player key -> shrunk (actual-expected) rate + points added."""
    agg = defaultdict(lambda: [0, 0.0, 0.0, 0.0])  # n, sum_made, sum_xfg, sum_pts_added
    for i, r in enumerate(rows):
        k = keyfn(r)
        if k is None or np.isnan(xfg[i]):
            continue
        a = agg[k]; a[0] += 1; a[1] += made[i]; a[2] += xfg[i]
        a[3] += (made[i] - xfg[i]) * ptval[i]
    out = []
    for k, (n, sm, sx, pa) in agg.items():
        if n < min_n:
            continue
        raw = (sm - sx) / n                          # FG% over expected
        shrunk = raw * n / (n + K)                    # empirical-Bayes toward 0
        out.append((k, n, sm / n, sx / n, shrunk, pa / n * 100))  # per-100 points added
    return out


def main():
    rows = pickle.load(open(SQ.RESEG, "rb"))
    cache = np.load(os.path.join(REPO, "eval_cache", "shot_table.npz"), allow_pickle=True)
    keep = {int(g) for g in cache["gidtr"]} | {int(g) for g in cache["gidte"]}
    rows = [r for r in rows if int(r["game"]) in keep]
    extra = I.parse_pbp_extra(keep)
    for r in rows:
        st, sm = extra.get((int(r["game"]), r["eventnum"]), (9, 0.0)); r["shot_type"] = st
    skill = I.make_skill(rows)  # only feeds featurize's 'skill' col, unused by BEST
    made = np.array([r["made"] for r in rows], int)
    ptval = np.array([3 if r["is3"] else 2 for r in rows], float)
    names = player_names()
    nm = lambda pid: names.get(pid, f"#{pid}")
    print(f"{len(rows)} shots, {len(set(r['shooter'] for r in rows))} shooters; cross-fitting xFG...", flush=True)
    xfg = crossfit_xfg(rows, skill)
    ok = ~np.isnan(xfg)
    print(f"xFG done. league actual {made[ok].mean()*100:.1f}% vs mean xFG {xfg[ok].mean()*100:.1f}% "
          f"(calibration sanity: should match)\n")

    # 1. SHOT-MAKING over expected (EFG+ / qSI)
    sm = leaderboard(lambda r: r["shooter"], rows, xfg, made, ptval, K=180, min_n=200)
    sm.sort(key=lambda x: -x[4])
    print("=== SHOT-MAKING OVER EXPECTED (FG% above model; shrunk; >=200 shots) ===")
    print("  TOP 12 (best shot-makers):")
    for k, n, a, e, s, pa in sm[:12]:
        print(f"    {nm(k):22s} n={n:4d}  actual {a*100:4.1f}%  xFG {e*100:4.1f}%  +{s*100:+4.1f}pp  ({pa:+.1f} pts/100)")
    print("  BOTTOM 6:")
    for k, n, a, e, s, pa in sm[-6:]:
        print(f"    {nm(k):22s} n={n:4d}  actual {a*100:4.1f}%  xFG {e*100:4.1f}%  {s*100:+4.1f}pp")

    # 2. SHOT-SELECTION quality (expected points per shot taken)
    sel = defaultdict(lambda: [0, 0.0])
    for i, r in enumerate(rows):
        if np.isnan(xfg[i]):
            continue
        s = sel[r["shooter"]]; s[0] += 1; s[1] += xfg[i] * ptval[i]
    selb = sorted([(k, n, t / n) for k, (n, t) in sel.items() if n >= 200], key=lambda x: -x[2])
    print("\n=== SHOT SELECTION (expected points per shot taken; >=200 shots) ===")
    print("  TOP 8 (best shot diet):")
    for k, n, ep in selb[:8]:
        print(f"    {nm(k):22s} n={n:4d}  xPPS {ep:.3f}")

    # 3. DEFENSIVE rim protection / contest (DIFF%: expected FG allowed - actual allowed)
    df = leaderboard(lambda r: int(r.get("nearest_def_id", -1)) if int(r.get("nearest_def_id", -1)) > 0 else None,
                     rows, xfg, made, ptval, K=200, min_n=200)
    # defender good = allows LESS than expected -> suppression = (expected - actual), shrunk; sort by it
    dfb = sorted([(k, n, a, e, (e - a) * n / (n + 200)) for (k, n, a, e, s, pa) in df], key=lambda x: -x[4])
    print("\n=== DEFENSIVE IMPACT (FG% allowed BELOW expected, as nearest defender; shrunk; >=200) ===")
    print("  TOP 10 (best contest/rim protection):")
    for k, n, a, e, supp in dfb[:10]:
        print(f"    {nm(k):22s} n={n:4d}  allowed {a*100:4.1f}%  expected {e*100:4.1f}%  suppresses {supp*100:+4.1f}pp")

    # 4. split-half stability: shot-making vs raw eFG (shot-making should be MORE stable)
    rng = np.random.default_rng(7); half = rng.integers(0, 2, len(rows))
    def collect(hv):
        d = defaultdict(lambda: [0, 0.0, 0.0])
        for i, r in enumerate(rows):
            if half[i] != hv or np.isnan(xfg[i]):
                continue
            a = d[r["shooter"]]; a[0] += 1; a[1] += made[i]; a[2] += xfg[i]
        return d
    d0, d1 = collect(0), collect(1)
    common = [k for k in d0 if k in d1 and d0[k][0] >= 100 and d1[k][0] >= 100]
    efg0 = np.array([d0[k][1] / d0[k][0] for k in common]); efg1 = np.array([d1[k][1] / d1[k][0] for k in common])
    skl0 = np.array([(d0[k][1] - d0[k][2]) / d0[k][0] for k in common]); skl1 = np.array([(d1[k][1] - d1[k][2]) / d1[k][0] for k in common])
    r_efg = np.corrcoef(efg0, efg1)[0, 1]; r_skl = np.corrcoef(skl0, skl1)[0, 1]
    print(f"\n=== SPLIT-HALF STABILITY ({len(common)} players >=100 shots/half) ===")
    print(f"  raw FG%        split-half r = {r_efg:.3f}")
    print(f"  shot-making    split-half r = {r_skl:.3f}  (real, repeatable signal; r>>0). NOTE: within one")
    print(f"     season raw FG% is more stable because shot SELECTION is consistent within a season; the")
    print(f"     'shot-making > eFG stability' result in the literature is YEAR-OVER-YEAR (needs a 2nd season).")

    # figure: top/bottom shot-makers + defenders
    fig, axes = plt.subplots(1, 3, figsize=(17, 6))
    top = sm[:12][::-1]
    axes[0].barh([nm(k) for k, *_ in top], [s * 100 for *_, s, _ in top], color="#2c5f8a")
    axes[0].axvline(0, color="k", lw=0.6); axes[0].set_xlabel("FG% above expected (shrunk)")
    axes[0].set_title("Shot-making over expected (EFG+)", fontsize=10, fontweight="bold")
    selt = selb[:12][::-1]
    axes[1].barh([nm(k) for k, *_ in selt], [ep for *_, ep in selt], color="#3f72ab")
    axes[1].set_xlim(0.9, max(ep for *_, ep in selt) + 0.05); axes[1].set_xlabel("expected points per shot")
    axes[1].set_title("Shot-selection quality (xPPS)", fontsize=10, fontweight="bold")
    dft = dfb[:12][::-1]
    axes[2].barh([nm(k) for k, *_ in dft], [supp * 100 for *_, supp in dft], color="#c0504d")
    axes[2].set_xlabel("FG% allowed below expected (shrunk)")
    axes[2].set_title("Defensive impact (nearest-defender)", fontsize=10, fontweight="bold")
    fig.suptitle("NBA-team deliverables from the calibrated shot-quality model (2015-16, cross-fitted xFG)", fontsize=12, y=1.0)
    plt.tight_layout()
    out = os.path.join(REPO, "verdict_scripts", "figures", "shot_quality_analytics.png")
    plt.savefig(out, dpi=135, bbox_inches="tight"); plt.close()
    print(f"\nwrote {out}")

    json.dump({"shot_making_top": [(nm(k), n, round(s*100,2)) for k,n,a,e,s,pa in sm[:15]],
               "defense_top": [(nm(k), n, round(supp*100,2)) for k,n,a,e,supp in dfb[:15]],
               "stability": {"raw_efg_r": float(r_efg), "shot_making_r": float(r_skl)}},
              open(os.path.join(REPO, "eval_cache", "analytics_results.json"), "w"), indent=2, default=str)
    print("DONE")


if __name__ == "__main__":
    main()
