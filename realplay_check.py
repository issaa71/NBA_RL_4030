"""
realplay_check.py — does the model make SENSE on real plays? (not synthetic grids)

Scores REAL re-segmented shots with the shipped TRACK-ONLY model and interrogates them like a coach:
  1) intuitive categories (half-court heaves, wide-open rim, heavily contested) — model P vs ACTUAL FG%;
  2) the model's most EMBARRASSING predictions on real shots (half-court rated high, open dunk rated low);
  3) contested vs open at matched distance (real shots) — does the model AND reality agree;
  4) per-bin reality check — shots the model rated p went in ~p of the time?

Run: venv/bin/python realplay_check.py
"""
import os, sys, pickle
import numpy as np

REPO = "/Users/issaahmed/Documents/School/AI4030/RL Project/NBA_Shot_Selection"
os.chdir(REPO); sys.path.insert(0, REPO)
import shot_quality as SQ
import predict_shot_quality as P


def fg(mask, made):
    return f"{made[mask].mean()*100:4.1f}% (n={mask.sum()})" if mask.sum() else "  n/a"


def main():
    tr, te = SQ.load_split()
    made = np.array([r["made"] for r in te], int)
    pt = P.score_rows(te, "track"); pb = P.score_rows(te, "best")
    d = np.array([r["pbp_dist"] if not np.isnan(r["pbp_dist"]) else r["track_dist"] for r in te], float)
    td = np.array([r["track_dist"] for r in te], float)
    ct = np.array([r["contest"] if not np.isnan(r["contest"]) else 5.0 for r in te], float)
    is3 = np.array([r["is3"] for r in te], int)
    print(f"held-out TEST shots: {len(te)}  overall FG% {made.mean()*100:.1f}\n")

    print("=== 1. INTUITIVE CATEGORIES — model P(make) vs ACTUAL FG% ===")
    cats = [
        ("half-court+ heaves (dist>=32ft)",        d >= 32),
        ("very long (28-32ft)",                    (d >= 28) & (d < 32)),
        ("contested long-2 (18-23ft, def<3ft)",    (d >= 18) & (d < 23) & (ct < 3)),
        ("open long-2 (18-23ft, def>=6ft)",        (d >= 18) & (d < 23) & (ct >= 6)),
        ("wide-open rim (dist<4ft, def>=5ft)",     (td < 4) & (ct >= 5)),
        ("contested rim (dist<4ft, def<2ft)",      (td < 4) & (ct < 2)),
        ("open 3 (is3, def>=6ft)",                 (is3 == 1) & (ct >= 6)),
        ("contested 3 (is3, def<3ft)",             (is3 == 1) & (ct < 3)),
    ]
    print(f"  {'category':<40s} {'model P(track)':>14s} {'model P(best)':>14s} {'ACTUAL FG%':>18s}")
    for name, m in cats:
        mp = f"{pt[m].mean():.3f}" if m.sum() else "n/a"
        mpb = f"{pb[m].mean():.3f}" if m.sum() else "n/a"
        print(f"  {name:<40s} {mp:>14s} {mpb:>14s} {fg(m, made):>18s}")

    print("\n=== 2. MOST EMBARRASSING REAL PREDICTIONS ===")
    print("  -- TOP 6 highest-rated real shots (should be open layups/dunks) --")
    for i in np.argsort(-pt)[:6]:
        print(f"     P_track={pt[i]:.2f}  dist={d[i]:.0f}ft is3={is3[i]} contest={ct[i]:.1f}ft  -> made={made[i]}")
    print("  -- BOTTOM 6 lowest-rated real shots (should be long/contested) --")
    for i in np.argsort(pt)[:6]:
        print(f"     P_track={pt[i]:.2f}  dist={d[i]:.0f}ft is3={is3[i]} contest={ct[i]:.1f}ft  -> made={made[i]}")
    # red flags
    hc_high = (d >= 30) & (pt > 0.42)
    rim_low = (td < 3) & (ct >= 5) & (pt < 0.45)
    print(f"\n  RED FLAG — half-court+ (>=30ft) shots the model rated > 0.42: {hc_high.sum()} "
          f"(actual FG% of >=30ft shots: {fg(d>=30, made)})")
    if hc_high.sum():
        for i in np.where(hc_high)[0][:5]:
            print(f"     dist={d[i]:.0f}ft contest={ct[i]:.1f} P_track={pt[i]:.2f} P_best={pb[i]:.2f} made={made[i]}")
    print(f"  RED FLAG — wide-open rim shots rated < 0.45: {rim_low.sum()}")

    print("\n=== 3. CONTESTED vs OPEN at matched distance (real shots) ===")
    for lo, hi in [(0, 4), (4, 10), (10, 16), (16, 23)]:
        band = (d >= lo) & (d < hi)
        opn = band & (ct >= 5); con = band & (ct < 3)
        print(f"  {lo:2d}-{hi:2d}ft:  OPEN(def>=5) model {pt[opn].mean():.3f} / actual {fg(opn,made)}   "
              f"|  CONTESTED(def<3) model {pt[con].mean():.3f} / actual {fg(con,made)}")

    print("\n=== 4. REALITY CHECK — shots the model rated p went in ~p of the time? ===")
    for lo, hi in [(0.0, 0.30), (0.30, 0.40), (0.40, 0.50), (0.50, 0.65), (0.65, 1.0)]:
        m = (pt >= lo) & (pt < hi)
        print(f"  model P in [{lo:.2f},{hi:.2f}): predicted~{pt[m].mean():.3f}  actual {fg(m, made)}")


if __name__ == "__main__":
    main()
