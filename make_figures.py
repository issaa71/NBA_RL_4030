"""
make_figures.py — publication-quality deliverable figure for the repaired shot-quality model.

Three panels (verdict_scripts/figures/shot_quality_deliverable.png):
  A) AUC progression — base-rate -> broken RL -> incremental feature groups -> TRACK-ONLY -> BEST,
     with the prior session's 0.636 marked, telling the "we found the ceiling AND pushed past it" story.
  B) Reliability — base-rate vs TRACK-ONLY vs BEST (clean 3-line calibration view + diagonal).
  C) Permutation importance for the deployable TRACK-ONLY model.

Run (after shot_quality.py --save): venv/bin/python make_figures.py
"""
import os, sys, json
import numpy as np

REPO = "/Users/issaahmed/Documents/School/AI4030/RL Project/NBA_Shot_Selection"
os.chdir(REPO); sys.path.insert(0, REPO)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import shot_quality as SQ
import predict_shot_quality as P
from evaluate_outcomes import FIG_DIR

RES = json.load(open(os.path.join(REPO, "eval_cache", "shot_quality_results.json")))


def reliability_xy(p, y, nbins=10, minn=40):
    p = np.asarray(p, float); y = np.asarray(y, float)
    bins = np.linspace(0, 1, nbins + 1)
    idx = np.clip(np.digitize(p, bins) - 1, 0, nbins - 1)
    xs, ys = [], []
    for b in range(nbins):
        m = idx == b
        if m.sum() < minn:
            continue
        xs.append(p[m].mean()); ys.append(y[m].mean())
    return xs, ys


def main():
    _, te = SQ.load_split()
    yte = np.array([r["made"] for r in te], int)
    pt = P.score_rows(te, "track"); pb = P.score_rows(te, "best")
    base = RES["base_rate"]

    fig = plt.figure(figsize=(16, 5.2))

    # ---------- Panel A: AUC progression ----------
    axA = fig.add_subplot(1, 3, 1)
    pt_pts = RES["point"]
    steps = [
        ("base rate", 0.500, "#bbbbbb"),
        ("broken RL\n(pbrs_lr1e4)", 0.502, "#d9534f"),
        ("track-dist\n+is3", pt_pts["loc(track_dist+is3geom)"]["auc"], "#9ab8d8"),
        ("+contest\n/lane", pt_pts["+contest/lane"]["auc"], "#7fa8d0"),
        ("+velocity", pt_pts["+velocity"]["auc"], "#5b8cc0"),
        ("TRACK-ONLY\n(deployable)", pt_pts["TRACK-ONLY (all+clock)"]["auc"], "#2c5f8a"),
        ("BEST\n(+PBP dist)", pt_pts["BEST (track+PBP dist/is3)"]["auc"], "#244e74"),
        ("BEST\n+ shot type", pt_pts["BEST + shot_type"]["auc"], "#1f4e79"),
    ]
    labels = [s[0] for s in steps]; vals = [s[1] for s in steps]; cols = [s[2] for s in steps]
    bars = axA.bar(range(len(steps)), vals, color=cols, edgecolor="black", linewidth=0.6)
    for i, v in enumerate(vals):
        axA.text(i, v + 0.004, f"{v:.3f}", ha="center", va="bottom", fontsize=8, fontweight="bold")
    axA.axhline(0.636, ls="--", color="#888", lw=1.2)
    axA.text(len(steps) - 0.5, 0.642, "prior session 0.636", ha="right", va="bottom", fontsize=7.5, color="#555")
    axA.set_xticks(range(len(steps))); axA.set_xticklabels(labels, fontsize=7)
    axA.set_ylim(0.49, 0.75); axA.set_ylabel("AUC (held-out games, real shot_made)")
    axA.set_title("A. Repaired model recovers the ceiling — and shot type passes it", fontsize=10, fontweight="bold")
    axA.grid(axis="y", alpha=0.3)

    # ---------- Panel B: reliability ----------
    axB = fig.add_subplot(1, 3, 2)
    axB.plot([0, 1], [0, 1], "k--", lw=1, label="perfect calibration")
    for p, nm, c in [(np.full(len(yte), base), f"base rate (ECE {RES['point']['base_rate']['ece']:.3f})", "#bbbbbb"),
                     (pt, f"TRACK-ONLY (ECE {RES['point']['TRACK-ONLY (all+clock)']['ece']:.3f})", "#2c5f8a"),
                     (pb, f"BEST (ECE {RES['point']['BEST (track+PBP dist/is3)']['ece']:.3f})", "#1f4e79")]:
        xs, ys = reliability_xy(p, yte)
        axB.plot(xs, ys, "o-", ms=5, lw=1.6, color=c, label=nm)
    axB.set_xlabel("mean predicted P(make)"); axB.set_ylabel("observed make frequency")
    axB.set_xlim(0, 1); axB.set_ylim(0, 1)
    axB.set_title("B. Calibrated, and discriminates across a wide range", fontsize=10.5, fontweight="bold")
    axB.legend(fontsize=8, loc="upper left"); axB.grid(alpha=0.3)

    # ---------- Panel C: permutation importance ----------
    axC = fig.add_subplot(1, 3, 3)
    imp = RES["perm_importance"]
    items = sorted(imp.items(), key=lambda kv: kv[1])
    items = [(k, v) for k, v in items if v > 0.0003] or items
    names = [k for k, _ in items]; vs = [v for _, v in items]
    axC.barh(range(len(names)), vs, color="#3f72ab", edgecolor="black", linewidth=0.5)
    axC.set_yticks(range(len(names))); axC.set_yticklabels(names, fontsize=8)
    axC.set_xlabel("Δ log-loss when feature is shuffled (test)")
    axC.set_title("C. What the deployable model uses", fontsize=10.5, fontweight="bold")
    axC.grid(axis="x", alpha=0.3)

    plt.tight_layout()
    out = os.path.join(FIG_DIR, "shot_quality_deliverable.png")
    plt.savefig(out, dpi=140, bbox_inches="tight")
    plt.close()
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
