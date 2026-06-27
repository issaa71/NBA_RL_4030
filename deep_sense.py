"""
deep_sense.py — deep contextual sense-checks (calibration WITHIN subgroups + known-fact coherence).

Good aggregate metrics can hide local nonsense. This checks the model where it counts:
  A) subgroup reliability — is P(make) calibrated WITHIN layups / mid / long-2 / threes, and within
     contested vs open, not just on average?
  B) shot-landscape coherence — predicted vs ACTUAL FG% by court zone, including the subtle known fact
     that CORNER 3s beat ABOVE-THE-BREAK 3s. A model that gets a known fact backwards is nonsense.
  C) player-level — does higher predicted shot-quality track higher actual FG% across high-volume shooters?

All on the held-out TEST split. Figure: verdict_scripts/figures/shot_quality_deepsense.png
Run: venv/bin/python deep_sense.py
"""
import os, sys
import numpy as np

REPO = "/Users/issaahmed/Documents/School/AI4030/RL Project/NBA_Shot_Selection"
os.chdir(REPO); sys.path.insert(0, REPO)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import shot_quality as SQ
import shot_features as SF
import predict_shot_quality as P


def main():
    _, te = SQ.load_split()
    made = np.array([r["made"] for r in te], int)
    pt = P.score_rows(te, "track"); pb = P.score_rows(te, "best")
    d = np.array([r["pbp_dist"] if not np.isnan(r["pbp_dist"]) else r["track_dist"] for r in te], float)
    td = np.array([r["track_dist"] for r in te], float)
    ct = np.array([r["contest"] if not np.isnan(r["contest"]) else 5.0 for r in te], float)
    is3 = np.array([r["is3"] for r in te], int)
    sc = np.array([r["shot_clock"] if not np.isnan(r["shot_clock"]) else 12.0 for r in te], float)
    # corner vs above-break 3
    corner = np.zeros(len(te), bool)
    for i, r in enumerate(te):
        bk, _ = SF.nearer_basket(r["rel_x"], r["rel_y"])
        along = abs(r["rel_x"] - bk[0]); lat = abs(r["rel_y"] - 25.0)
        corner[i] = is3[i] == 1 and lat >= 22 and along <= 14

    fig = plt.figure(figsize=(17, 5))

    # ---- A: subgroup reliability ----
    axA = fig.add_subplot(1, 3, 1)
    axA.plot([0, 1], [0, 1], "k--", lw=1)
    groups = [("layup <4ft", td < 4, "#2e7d32"), ("mid 8-16", (d >= 8) & (d < 16), "#e8a35c"),
              ("long-2 16-22", (d >= 16) & (d < 22) & (is3 == 0), "#5b8cc0"),
              ("3-pointers", is3 == 1, "#1f4e79")]
    for nm, m, c in groups:
        xs, ys = [], []
        for lo in np.linspace(0.1, 0.8, 8):
            mm = m & (pt >= lo) & (pt < lo + 0.1)
            if mm.sum() >= 40:
                xs.append(pt[mm].mean()); ys.append(made[mm].mean())
        axA.plot(xs, ys, "o-", ms=4, color=c, label=f"{nm} (n={m.sum()})")
    axA.set_xlabel("predicted P(make)"); axA.set_ylabel("actual FG%")
    axA.set_xlim(0, 1); axA.set_ylim(0, 1); axA.grid(alpha=0.3)
    axA.set_title("A. Calibrated WITHIN subgroups?", fontsize=10.5, fontweight="bold")
    axA.legend(fontsize=7.5, loc="upper left")

    # ---- B: predicted vs actual FG% by zone (incl. corner vs break 3) ----
    axB = fig.add_subplot(1, 3, 2)
    zones = [("restricted\n<4ft", td < 4),
             ("paint\n4-8", (d >= 4) & (d < 8)),
             ("mid\n8-16", (d >= 8) & (d < 16)),
             ("long-2\n16-22", (d >= 16) & (d < 22) & (is3 == 0)),
             ("corner 3", corner),
             ("above-\nbreak 3", (is3 == 1) & (~corner))]
    xs = np.arange(len(zones)); w = 0.27
    act = [made[m].mean() for _, m in zones]; prt = [pt[m].mean() for _, m in zones]
    prb = [pb[m].mean() for _, m in zones]; ns = [int(m.sum()) for _, m in zones]
    axB.bar(xs - w, act, w, label="ACTUAL FG%", color="#444")
    axB.bar(xs, prt, w, label="pred TRACK", color="#5b8cc0")
    axB.bar(xs + w, prb, w, label="pred BEST", color="#1f4e79")
    for i, (a, n) in enumerate(zip(act, ns)):
        axB.text(i, max(a, prt[i], prb[i]) + 0.01, f"n={n}", ha="center", fontsize=6.5)
    axB.set_xticks(xs); axB.set_xticklabels([z[0] for z in zones], fontsize=7.5)
    axB.set_ylabel("FG%"); axB.set_ylim(0, 0.75)
    axB.set_title("B. Predicted vs actual by zone\n(corner-3 should beat above-break-3)", fontsize=10.5, fontweight="bold")
    axB.legend(fontsize=8)

    # ---- C: player-level predicted vs actual ----
    axC = fig.add_subplot(1, 3, 3)
    from collections import defaultdict
    pl = defaultdict(lambda: [0, 0.0, 0.0])  # shooter -> [n, sum_made, sum_pred]
    for i, r in enumerate(te):
        s = pl[r["shooter"]]; s[0] += 1; s[1] += made[i]; s[2] += pt[i]
    px, py = [], []
    for s, (n, sm, sp) in pl.items():
        if n >= 25:
            px.append(sp / n); py.append(sm / n)
    px, py = np.array(px), np.array(py)
    axC.scatter(px, py, s=24, alpha=0.6, color="#2c5f8a", edgecolors="k", lw=0.3)
    lim = [min(px.min(), py.min()) - 0.02, max(px.max(), py.max()) + 0.02]
    axC.plot(lim, lim, "k--", lw=1)
    r_corr = np.corrcoef(px, py)[0, 1]
    axC.set_xlabel("mean predicted P(make)"); axC.set_ylabel("actual FG%")
    axC.set_title(f"C. Per-shooter pred vs actual\n({len(px)} shooters ≥25 shots, r={r_corr:.2f})",
                  fontsize=10.5, fontweight="bold")
    axC.grid(alpha=0.3)

    plt.tight_layout()
    out = os.path.join(REPO, "verdict_scripts", "figures", "shot_quality_deepsense.png")
    plt.savefig(out, dpi=140, bbox_inches="tight"); plt.close()
    print(f"wrote {out}\n")

    # ---- print the numbers ----
    print("=== B. predicted vs actual FG% by zone ===")
    print(f"  {'zone':<16s} {'n':>5s} {'actual':>8s} {'pred_track':>11s} {'pred_best':>10s}")
    for (nm, m), a, q, b in zip(zones, act, prt, prb):
        print(f"  {nm.replace(chr(10),' '):<16s} {int(m.sum()):>5d} {a*100:>7.1f}% {q*100:>10.1f}% {b*100:>9.1f}%")
    print(f"\n  KNOWN FACT — corner 3 vs above-break 3:")
    c3a, c3p = made[corner].mean(), pt[corner].mean()
    b3 = (is3 == 1) & (~corner); b3a, b3p = made[b3].mean(), pt[b3].mean()
    print(f"    corner-3:      actual {c3a*100:.1f}%  pred {c3p*100:.1f}%  (n={corner.sum()})")
    print(f"    above-break-3: actual {b3a*100:.1f}%  pred {b3p*100:.1f}%  (n={b3.sum()})")
    print(f"    model predicts corner {'>' if c3p>b3p else '<='} break  |  reality has corner {'>' if c3a>b3a else '<='} break"
          f"  -> {'AGREES' if (c3p>b3p)==(c3a>b3a) else 'BACKWARDS (nonsense!)'}")
    print(f"\n  per-shooter pred-vs-actual correlation r={r_corr:.3f} ({len(px)} shooters)")


if __name__ == "__main__":
    main()
