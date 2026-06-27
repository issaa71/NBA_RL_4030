"""
feature_overlay.py — do the computed FEATURES mean what they claim? (visual)

For a few real shots, draw the release frame and overlay the actual feature values geometrically:
  - the contest line from shooter to the nearest defender, labelled with `contest` ft,
  - the shooter→basket line labelled with `track_dist`,
  - defenders inside the shot lane (perpendicular distance `lane_dist` to that segment) highlighted,
  - the shooter velocity arrow (speed / speed-to-basket),
  - the full feature vector + the model's P(make) in the title.
If the drawn geometry matches the numbers, the features are trustworthy.

Run: venv/bin/python feature_overlay.py
"""
import os, sys, glob
import numpy as np

REPO = "/Users/issaahmed/Documents/School/AI4030/RL Project/NBA_Shot_Selection"
os.chdir(REPO); sys.path.insert(0, REPO)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Arc, Rectangle

import shot_features as SF
from shot_features import frame_players
from resegment_v2 import build_pbp_index, load_game_from_7z, DATA_DIR
from resegment_v3 import reseg_game_v3 as reseg_game  # v3 rows (touch_time, contest_med, help_def, ...)
from shot_trace import localize
import predict_shot_quality as P


def release_frame(ev, shooter, ptime, period):
    loc = localize(ev, shooter, ptime, period)
    if loc is None:
        return None
    M, rel_i, _ = loc
    pl, _ = frame_players(M[rel_i])
    prev_pl = None; dt = None
    if rel_i > 0:
        prev = M[rel_i-1]; dt = (M[rel_i][1]-prev[1])/1000.0; prev_pl, _ = frame_players(prev)
    return pl, prev_pl, dt, M[rel_i]


def panel(ax, r, pl, prev_pl, dt, p):
    sh = r["shooter"]; steam, sx, sy = pl[sh]
    bk, _ = SF.nearer_basket(sx, sy)
    # zoom around shooter+basket
    xlo, xhi = sorted([sx, bk[0]]); pad = 16
    ax.set_xlim(xlo-pad, xhi+pad); ax.set_ylim(-2, 52); ax.set_aspect("equal"); ax.axis("off")
    ax.add_patch(Circle((bk[0], 25), 0.9, color="#2e7d32", fill=False, lw=2))
    ax.add_patch(Arc((bk[0], 25), 47.5, 47.5, theta1=-68 if bk[0]<47 else 112,
                     theta2=68 if bk[0]<47 else 248, color="gray", lw=0.8))
    # shooter->basket line (track_dist) + lane band
    ax.plot([sx, bk[0]], [sy, bk[1]], "-", color="#2c5f8a", lw=1.2, zorder=2)
    ax.text((sx+bk[0])/2, (sy+bk[1])/2 - 2.5, f"track_dist {r['track_dist']:.0f}ft", fontsize=7,
            color="#2c5f8a", ha="center")
    defs = [(pid, x, y) for pid, (tm, x, y) in pl.items() if tm != steam]
    # nearest defender (contest)
    if defs:
        dd = [np.hypot(sx-x, sy-y) for _, x, y in defs]
        j = int(np.argmin(dd)); _, ndx, ndy = defs[j]
        ax.plot([sx, ndx], [sy, ndy], "-", color="#d9534f", lw=1.4, zorder=2)
        ax.text((sx+ndx)/2, (sy+ndy)/2 + 1.2, f"contest {dd[j]:.1f}ft", fontsize=7, color="#c62828", ha="center")
    # lane occupancy: defenders projecting onto the shooter->basket segment
    vb = np.array([bk[0]-sx, bk[1]-sy]); nb = np.linalg.norm(vb); ub = vb/nb if nb>1e-6 else vb
    for pid, x, y in defs:
        vp = np.array([x-sx, y-sy]); t = float(np.dot(vp, ub))
        in_lane = 0 <= t <= nb and np.linalg.norm(vp - t*ub) <= 4.0
        ax.scatter([x], [y], s=70 if in_lane else 48,
                   c="#d9534f", edgecolors=("#000" if in_lane else "#888"),
                   lw=1.4 if in_lane else 0.4, zorder=3, marker=("X" if in_lane else "o"))
    for pid, (tm, x, y) in pl.items():
        if tm == steam and pid != sh:
            ax.scatter([x], [y], s=44, c="#9bbbd9", edgecolors="k", lw=0.3, zorder=3)
    ax.scatter([sx], [sy], s=180, marker="*", c="#2c5f8a", edgecolors="k", lw=0.7, zorder=5)
    # velocity arrow
    if prev_pl is not None and sh in prev_pl and dt and 0.02 <= dt <= 0.2:
        psx, psy = prev_pl[sh][1], prev_pl[sh][2]
        vx, vy = (sx-psx)/dt, (sy-psy)/dt
        sp = np.hypot(vx, vy)
        if sp > 0.5:
            ax.annotate("", xy=(sx+vx*0.4, sy+vy*0.4), xytext=(sx, sy),
                        arrowprops=dict(arrowstyle="->", color="#6a1b9a", lw=1.6), zorder=6)
    lane_s = "lane(X) " + (f"{r['lane_dist']:.1f}ft" if not np.isnan(r['lane_dist']) else "open")
    ax.set_title(f"P(make)={p:.2f}  ·  {'3PT ' if r['is3'] else ''}{r['made'] and 'MADE' or 'MISS'}\n"
                 f"contest {r['contest']:.1f} · {lane_s} · speed {r['shooter_speed'] if not np.isnan(r['shooter_speed']) else 0:.1f} ft/s "
                 f"· clock {r['shot_clock'] if not np.isnan(r['shot_clock']) else float('nan'):.0f}s",
                 fontsize=8.5)


def main():
    idx = build_pbp_index()
    # well-localized only: |track_dist - pbp_dist| < 4, so the picture matches the label
    wl = lambda r: (not np.isnan(r["pbp_dist"])) and abs(r["track_dist"] - r["pbp_dist"]) < 4
    want = [("Open layup", lambda r: wl(r) and r["track_dist"] < 3 and (r["contest"] or 0) >= 5 and r["made"] == 1),
            ("Contested mid-range", lambda r: wl(r) and 16 <= r["track_dist"] < 22 and (r["contest"] or 9) < 2.5),
            ("Open catch-and-shoot 3", lambda r: wl(r) and r["is3"] == 1 and r["track_dist"] >= 22 and (r["contest"] or 0) >= 6 and r["made"] == 1),
            ("Defender in the lane (drive)", lambda r: wl(r) and 4 < r["track_dist"] < 10 and not np.isnan(r["lane_dist"]) and r["lane_dist"] < 2 and (r["contest"] or 9) < 4)]
    picks = {}
    for f in sorted(glob.glob(os.path.join(DATA_DIR, "*.7z")))[:8]:
        gj = load_game_from_7z(f); gint = int(gj["gameid"])
        evmap = {int(ev.get("eventId")): ev for ev in gj.get("events", []) if ev.get("eventId") is not None}
        for r in reseg_game(gj, idx):
            for label, cond in want:
                if label in picks:
                    continue
                try:
                    ok = cond(r)
                except Exception:
                    ok = False
                if ok:
                    fr = release_frame(evmap.get(r["eventnum"]), r["shooter"],
                                       idx[(gint, r["eventnum"])]["ptime"], idx[(gint, r["eventnum"])]["period"])
                    if fr:
                        picks[label] = (r, fr)
        if len(picks) == len(want):
            break

    items = list(picks.items())
    fig, axes = plt.subplots(2, 2, figsize=(14, 9)); axes = axes.ravel()
    for ax, (label, (r, fr)) in zip(axes, items):
        pl, prev_pl, dt, rel = fr
        r2 = dict(r); r2["made"] = r["made"]
        p = float(P.score_rows([r], "track")[0])
        panel(ax, r, pl, prev_pl, dt, p)
        ax.text(0.5, 1.10, label, transform=ax.transAxes, ha="center", fontsize=10, fontweight="bold")
    for ax in axes[len(items):]:
        ax.axis("off")
    fig.suptitle("Feature overlay — do the numbers match the picture?  "
                 "(★ shooter · ✕ = defender in the lane · purple arrow = velocity · lines labelled with the feature values)",
                 fontsize=10.5, y=1.0)
    plt.tight_layout()
    out = os.path.join(REPO, "verdict_scripts", "figures", "shot_quality_features.png")
    plt.savefig(out, dpi=135, bbox_inches="tight"); plt.close()
    print(f"wrote {out}")
    for label, (r, _) in items:
        print(f"  {label}: contest={r['contest']:.1f} lane={r['lane_dist']:.1f} track_dist={r['track_dist']:.1f} "
              f"speed={r['shooter_speed'] if not np.isnan(r['shooter_speed']) else 0:.1f} made={r['made']}")


if __name__ == "__main__":
    main()
