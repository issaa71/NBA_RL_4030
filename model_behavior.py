"""
model_behavior.py — does the shipped model behave like basketball? + the deployment story.

Four panels (verdict_scripts/figures/shot_quality_behavior.png), all scoring the deployable TRACK-ONLY model:
  A) half-court P(make) heatmap — a synthetic shot at each (x,y), typical contest/clock; should show the
     expected radial falloff from the rim with a 3-pt-line step (sanity that the model learned geometry).
  B) P(make) vs straight-on distance (rim -> 30 ft), 3-pt line marked.
  C) P(make) vs defender contest distance at a 19-ft shot — the openness effect.
  D) the deployment ladder: broken RL -> fully-autonomous deployed -> correct-id -> PBP-attributed -> BEST.

Run (after shot_quality.py --save): venv/bin/python model_behavior.py
"""
import os, sys, json
import numpy as np

REPO = "/Users/issaahmed/Documents/School/AI4030/RL Project/NBA_Shot_Selection"
os.chdir(REPO); sys.path.insert(0, REPO)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle, Arc

import shot_quality as SQ
import predict_shot_quality as P
from evaluate_outcomes import FIG_DIR

RES = json.load(open(os.path.join(REPO, "eval_cache", "shot_quality_results.json")))

LEFT = (5.25, 25.0)


def synth(rel_x, rel_y, contest=4.0, ndef4=1, ndef6=2, cangle=35.0, lane=3.5,
          speed=1.5, stb=0.0, closing=1.0, sc=12.0, gc=360.0, period=2):
    """A synthetic shot row at (rel_x,rel_y) with typical context; tracking-derived geometry."""
    td = float(np.hypot(rel_x - LEFT[0], rel_y - LEFT[1]))
    return dict(track_dist=td, rel_x=rel_x, rel_y=rel_y, angle_deg=np.nan, contest=contest,
                ndef_within4=ndef4, ndef_within6=ndef6, contest_angle=cangle, lane_dist=lane,
                shooter_speed=speed, speed_to_basket=stb, closing_speed=closing,
                shot_clock=sc, game_clock=gc, period=period, made=0)


def _angle(row):
    bx = LEFT[0]; tc = abs(row["rel_x"] - bx); lat = abs(row["rel_y"] - 25.0)
    row["angle_deg"] = float(np.degrees(np.arctan2(lat, max(tc, 1e-6))))
    return row


def court(ax):
    ax.add_patch(Circle(LEFT, 0.75, color="darkorange", fill=False, lw=1.5))           # rim
    ax.add_patch(Rectangle((4.0, 22.0), 0.2, 6.0, color="k"))                            # backboard
    ax.add_patch(Rectangle((0, 17), 19, 16, fill=False, lw=1, color="k"))               # paint
    ax.add_patch(Arc(LEFT, 12, 12, theta1=-90, theta2=90, color="k", lw=1))             # FT circle
    ax.add_patch(Arc(LEFT, 47.5, 47.5, theta1=-68, theta2=68, color="k", lw=1.2))       # 3pt arc
    ax.plot([0, 14], [3, 3], "k", lw=1.2); ax.plot([0, 14], [47, 47], "k", lw=1.2)      # corners


def main():
    fig = plt.figure(figsize=(17, 4.6))

    # ---- A: half-court heatmap ----
    axA = fig.add_subplot(1, 4, 1)
    xs = np.linspace(0.5, 40, 90); ys = np.linspace(1, 49, 90)
    rows = []; XY = []
    for y in ys:
        for x in xs:
            rows.append(_angle(synth(x, y))); XY.append((x, y))
    p = P.score_rows(rows, "track")
    Z = p.reshape(len(ys), len(xs))
    td = np.array([np.hypot(x - LEFT[0], y - LEFT[1]) for x, y in XY]).reshape(len(ys), len(xs))
    Z = np.where(td > 30, np.nan, Z)
    im = axA.imshow(Z, origin="lower", extent=[0.5, 40, 1, 49], aspect="equal",
                    cmap="RdYlGn", vmin=0.25, vmax=0.65)
    court(axA)
    axA.set_xlim(0, 40); axA.set_ylim(0, 50); axA.set_xticks([]); axA.set_yticks([])
    axA.set_title("A. Learned shot-quality map\n(typical contest/clock)", fontsize=10, fontweight="bold")
    cb = plt.colorbar(im, ax=axA, fraction=0.046, pad=0.04); cb.set_label("P(make)", fontsize=8)

    # ---- B: P(make) vs distance straight-on ----
    axB = fig.add_subplot(1, 4, 2)
    dgrid = np.linspace(1, 30, 60)
    rb = [_angle(synth(LEFT[0] + d, 25.0)) for d in dgrid]   # straight-on, increasing distance
    pb = P.score_rows(rb, "track")
    axB.plot(dgrid, pb, "-", color="#1f4e79", lw=2)
    axB.axvline(23.75, ls="--", color="#888", lw=1); axB.text(23.9, axB.get_ylim()[0], "3-pt", fontsize=8, color="#555")
    axB.set_xlabel("distance to rim (ft)"); axB.set_ylabel("P(make)")
    axB.set_title("B. P(make) vs distance", fontsize=10, fontweight="bold"); axB.grid(alpha=0.3)

    # ---- C: P(make) vs contest at 19 ft ----
    axC = fig.add_subplot(1, 4, 3)
    cgrid = np.linspace(0.5, 10, 40)
    rc = [_angle(synth(LEFT[0] + 19, 25.0, contest=c, lane=min(c, 6.0),
                       ndef4=1 if c < 4 else 0, ndef6=2 if c < 6 else 0)) for c in cgrid]
    pc = P.score_rows(rc, "track")
    axC.plot(cgrid, pc, "-", color="#2c5f8a", lw=2)
    axC.set_xlabel("nearest-defender distance (ft)"); axC.set_ylabel("P(make)")
    axC.set_title("C. Openness effect (19-ft shot)", fontsize=10, fontweight="bold"); axC.grid(alpha=0.3)

    # ---- D: AUC ladder (broken RL -> deployable -> best, v3) ----
    axD = fig.add_subplot(1, 4, 4)
    pt = RES["point"]
    rng = [("broken RL", 0.502, "#d9534f"),
           ("TRACK-ONLY\n(deployable)", pt["TRACK-ONLY (all+clock)"]["auc"], "#5b8cc0"),
           ("BEST\n(+PBP dist)", pt["BEST (track+PBP dist/is3)"]["auc"], "#2c5f8a"),
           ("BEST\n+ shot type", pt["BEST + shot_type"]["auc"], "#1f4e79")]
    labels = [r[0] for r in rng]; vals = [r[1] for r in rng]; cols = [r[2] for r in rng]
    axD.bar(range(len(rng)), vals, color=cols, edgecolor="black", lw=0.6)
    for i, v in enumerate(vals):
        axD.text(i, v + 0.004, f"{v:.3f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    axD.axhline(0.5, ls=":", color="#999", lw=1)
    axD.set_xticks(range(len(rng))); axD.set_xticklabels(labels, fontsize=7)
    axD.set_ylim(0.49, 0.75); axD.set_ylabel("AUC (held-out, real shot_made)")
    axD.set_title("D. Broken RL → deployable → best (v3)", fontsize=10, fontweight="bold")
    axD.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    out = os.path.join(FIG_DIR, "shot_quality_behavior.png")
    plt.savefig(out, dpi=140, bbox_inches="tight"); plt.close()
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
