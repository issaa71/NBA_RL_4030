"""
validate_resegment.py — basketball-sanity GATE for a regenerated possession pickle.

Judges whether a repaired possession dataset is actually trustworthy — visually AND
statistically, not just "numbers moved." A dataset PASSES only if it looks like real NBA:

  GATE (all must hold):
    - pct_over30  < 0.05      (shots beyond 30 ft are rare in the NBA)
    - share3      in [0.25, 0.42]   (real 3PA share ~0.30; the corrupt data was 0.56)
    - fg_is3      in [0.31, 0.41]   (real 3P% ~0.36)
    - fg_2s       in [0.46, 0.56]   (real 2P% ~0.50)
    - fg_by_dist monotone-ish: rim bucket FG% > 22-27ft bucket FG%

Also renders a court scatter (threes must sit at the arc, layups at the rim) + a distance
histogram, and — if terminal points carry `eventnum` — cross-checks is3/made against PBP.

Usage:
  venv/bin/python validate_resegment.py --pkl eval_cache/reseg_smoke.pkl --label smoke \
      --fig verdict_scripts/figures/reseg_smoke.png
Prints one machine-readable line:  GATE_RESULT {json}
"""
import argparse, pickle, json, os, re
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Arc

LEFT_BASKET = (5.25, 25.0)
REPO = "/Users/issaahmed/Documents/School/AI4030/RL Project/NBA_Shot_Selection"


def terminals(pkl):
    poss = pickle.load(open(pkl, "rb"))
    return [p[-1] for p in poss if p[-1].get("action") == 0]


def compute(T):
    d = np.array([t["distance_to_basket"] for t in T], float)
    is3 = np.array([int(t["is_three_point_zone"]) for t in T])
    made = np.array([1 if t["shot_made"] else 0 for t in T])
    bucks = [(0, 4), (4, 10), (10, 16), (16, 22), (22, 27), (27, 50)]
    fg_by = {}
    for a, b in bucks:
        m = (d >= a) & (d < b)
        fg_by[f"{a}-{b}"] = [float(made[m].mean()), int(m.sum())] if m.any() else [None, 0]
    return dict(
        n=len(T), dist_mean=round(float(d.mean()), 2), dist_med=round(float(np.median(d)), 2),
        dist_max=round(float(d.max()), 1),
        pct_over30=round(float((d > 30).mean()), 4),
        share3=round(float(is3.mean()), 4), fg=round(float(made.mean()), 4),
        fg_is3=round(float(made[is3 == 1].mean()), 4) if (is3 == 1).any() else None,
        fg_2s=round(float(made[is3 == 0].mean()), 4) if (is3 == 0).any() else None,
        fg_by_dist=fg_by,
    ), d, is3, made


def gate(s):
    reasons = []
    def chk(name, cond, detail):
        if not cond: reasons.append(f"{name}: {detail}")
    chk("pct_over30", s["pct_over30"] < 0.05, f"{s['pct_over30']:.3f} (want <0.05)")
    chk("share3", 0.25 <= s["share3"] <= 0.42, f"{s['share3']:.3f} (want 0.25-0.42)")
    chk("fg_is3", s["fg_is3"] is not None and 0.31 <= s["fg_is3"] <= 0.41,
        f"{s['fg_is3']} (want 0.31-0.41)")
    chk("fg_2s", s["fg_2s"] is not None and 0.46 <= s["fg_2s"] <= 0.56,
        f"{s['fg_2s']} (want 0.46-0.56)")
    rim = s["fg_by_dist"].get("0-4", [None])[0]
    three = s["fg_by_dist"].get("22-27", [None])[0]
    chk("monotone", rim is not None and three is not None and rim > three,
        f"rim {rim} vs 22-27ft {three} (want rim>far)")
    return (len(reasons) == 0), reasons


def pbp_crosscheck(T):
    """Best-effort: join terminal points to pbp_2015_16.csv by (game_id, eventnum)."""
    try:
        import pandas as pd
        pbp = pd.read_csv(os.path.join(REPO, "pbp_2015_16.csv"),
                          usecols=lambda c: c.upper() in
                          {"GAME_ID", "EVENTNUM", "EVENTMSGTYPE", "HOMEDESCRIPTION",
                           "VISITORDESCRIPTION", "NEUTRALDESCRIPTION"})
        pbp.columns = [c.upper() for c in pbp.columns]
        idx = {}
        for r in pbp.itertuples(index=False):
            desc = " ".join(str(getattr(r, c, "") or "") for c in
                            ("HOMEDESCRIPTION", "VISITORDESCRIPTION", "NEUTRALDESCRIPTION"))
            idx[(int(r.GAME_ID), int(r.EVENTNUM))] = (
                1 if r.EVENTMSGTYPE == 1 else 0, 1 if "3PT" in desc else 0)
        agt_made = agt_is3 = n = 0
        for t in T:
            ev = t.get("eventnum"); g = t.get("game_id")
            if ev is None or g is None: continue
            try: key = (int(g), int(ev))
            except Exception: continue
            if key not in idx: continue
            pm, p3 = idx[key]; n += 1
            agt_made += (pm == (1 if t["shot_made"] else 0))
            agt_is3 += (p3 == int(t["is_three_point_zone"]))
        if n == 0: return None
        return dict(n_matched=n, made_agree=round(agt_made / n, 3), is3_agree=round(agt_is3 / n, 3))
    except Exception as e:
        return {"error": str(e)[:80]}


def render(T, fig_path, label, d, is3):
    xs = [t["ball_handler_position"][0] for t in T if t.get("ball_handler_position")]
    ys = [t["ball_handler_position"][1] for t in T if t.get("ball_handler_position")]
    c = [int(t["is_three_point_zone"]) for t in T if t.get("ball_handler_position")]
    fig, ax = plt.subplots(1, 2, figsize=(15, 6))
    # court half: basket at (5.25,25), arc ~23.75 ft
    a0 = ax[0]
    a0.add_patch(Circle(LEFT_BASKET, 0.75, fill=False, color="k"))
    a0.add_patch(Arc(LEFT_BASKET, 2 * 23.75, 2 * 23.75, theta1=-68, theta2=68, color="k", lw=1))
    a0.axvline(47, color="gray", ls="--", lw=0.7)
    if xs:
        c = np.array(c)
        a0.scatter(np.array(xs)[c == 0], np.array(ys)[c == 0], s=4, alpha=0.25, c="tab:blue", label="2 (is3=0)")
        a0.scatter(np.array(xs)[c == 1], np.array(ys)[c == 1], s=4, alpha=0.25, c="tab:red", label="3 (is3=1)")
    a0.set_xlim(0, 50); a0.set_ylim(0, 50); a0.set_aspect("equal")
    a0.set_title(f"{label}: terminal-shot locations\n(red=is3 should sit at/beyond the arc)")
    a0.legend(fontsize=8, loc="upper right")
    a1 = ax[1]
    a1.hist(d, bins=np.linspace(0, 50, 51), color="tab:purple", alpha=0.8)
    a1.axvline(23.75, color="k", ls="--", lw=0.8, label="3pt arc 23.75ft")
    a1.axvline(30, color="r", ls="--", lw=0.8, label="30ft gate")
    a1.set_xlabel("distance to basket (ft)"); a1.set_ylabel("# terminal shots")
    a1.set_title(f"{label}: shot-distance histogram"); a1.legend(fontsize=8)
    os.makedirs(os.path.dirname(fig_path), exist_ok=True)
    plt.savefig(fig_path, dpi=110, bbox_inches="tight"); plt.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pkl", required=True)
    ap.add_argument("--label", default="reseg")
    ap.add_argument("--fig", default="")
    args = ap.parse_args()
    T = terminals(args.pkl)
    s, d, is3, made = compute(T)
    passed, reasons = gate(s)
    s["pbp_crosscheck"] = pbp_crosscheck(T)
    fig = args.fig or os.path.join(REPO, "verdict_scripts", "figures", f"reseg_{args.label}.png")
    try:
        render(T, fig, args.label, d, is3); s["figure"] = fig
    except Exception as e:
        s["figure_error"] = str(e)[:120]
    print(f"\n=== {args.label}: {args.pkl} ===")
    for k in ("n", "dist_mean", "dist_med", "dist_max", "pct_over30", "share3", "fg", "fg_is3", "fg_2s"):
        print(f"  {k:12s} {s[k]}")
    print(f"  fg_by_dist  {s['fg_by_dist']}")
    print(f"  pbp_check   {s['pbp_crosscheck']}")
    print(f"  GATE: {'PASS' if passed else 'FAIL'}  {('' if passed else '-> ' + '; '.join(reasons))}")
    print("GATE_RESULT " + json.dumps({"label": args.label, "pkl": args.pkl,
                                       "passed": passed, "reasons": reasons, "stats": s}))


if __name__ == "__main__":
    main()
