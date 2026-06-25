"""
realplay_viz.py — render REAL plays on the court with the model's verdict.

Re-extracts the release frame (all 10 players + ball) for a handful of real, categorised shots and draws
them on an NBA court, annotated with the deployable TRACK-ONLY model's P(make), the shot context, and the
ACTUAL outcome. This is the "does it make sense, visually, on the play" check — half-court heaves, wide-open
rim, tightly contested jumpers, open 3s.

Run (after shot_quality.py --save): venv/bin/python realplay_viz.py
"""
import os, sys, glob
import numpy as np

REPO = "/Users/issaahmed/Documents/School/AI4030/RL Project/NBA_Shot_Selection"
os.chdir(REPO); sys.path.insert(0, REPO)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle, Arc

from resegment_v2 import (build_pbp_index, load_game_from_7z, _frame_players,
                          nearer_basket, LEFT_BASKET, RIGHT_BASKET, DATA_DIR)
from resegment_v3 import reseg_game_v3 as reseg_game  # v3 rows
import predict_shot_quality as P


def release_frame(event, shooter, ptime, period):
    """Re-run the (fixed) localization and return the release moment's full player frame."""
    moments = [mo for mo in event.get("moments", []) if len(mo) >= 6 and mo[5] and mo[0] == period]
    if not moments:
        return None
    moments.sort(key=lambda mo: mo[1])
    ci = [i for i, mo in enumerate(moments) if abs(mo[2] - ptime) <= 4.0]
    if not ci:
        return None
    arr = None; best = None
    for i in ci:
        _, b = _frame_players(moments[i])
        if b is None or not (8 <= b[2] <= 13):
            continue
        r = min(np.hypot(b[0] - LEFT_BASKET[0], b[1] - LEFT_BASKET[1]),
                np.hypot(b[0] - RIGHT_BASKET[0], b[1] - RIGHT_BASKET[1]))
        if best is None or r < best:
            best = r; arr = moments[i][2]
    if arr is None:
        arr = moments[min(ci, key=lambda i: abs(moments[i][2] - ptime))][2]
    rel_i = None; rel_gc = None; fb_i = None; fb = None
    for i in ci:
        gc = moments[i][2]
        if not (arr < gc <= arr + 3.0):
            continue
        pl, b = _frame_players(moments[i])
        if b is None or shooter not in pl:
            continue
        bsh = np.hypot(b[0] - pl[shooter][1], b[1] - pl[shooter][2])
        if fb is None or bsh < fb:
            fb = bsh; fb_i = i
        if bsh <= 3.0 and (rel_gc is None or gc < rel_gc):
            rel_gc = gc; rel_i = i
    rel_i = rel_i if rel_i is not None else fb_i
    if rel_i is None:
        return None
    pl, ball = _frame_players(moments[rel_i])
    if shooter not in pl:
        return None
    return pl, ball, pl[shooter]


def draw_court(ax):
    for bx in (LEFT_BASKET[0], RIGHT_BASKET[0]):
        ax.add_patch(Circle((bx, 25), 0.75, color="darkorange", fill=False, lw=1.4))
        s = 1 if bx < 47 else -1
        ax.add_patch(Rectangle((bx - s*0.5, 22), s*0.15, 6, color="k"))
        ax.add_patch(Rectangle((bx - (0 if s>0 else 19), 17), 19, 16, fill=False, lw=1, color="gray"))
        ax.add_patch(Arc((bx, 25), 47.5, 47.5, theta1=-68 if s>0 else 112, theta2=68 if s>0 else 248,
                         color="gray", lw=1))
        ax.plot([bx - s*0.01]*2, [3, 3], color="gray")
        ax.plot([0 if s>0 else 80, 14 if s>0 else 94], [3, 3], color="gray", lw=1)
        ax.plot([0 if s>0 else 80, 14 if s>0 else 94], [47, 47], color="gray", lw=1)
    ax.add_patch(Rectangle((0, 0), 94, 50, fill=False, lw=1.2, color="k"))
    ax.plot([47, 47], [0, 50], color="gray", lw=1)
    ax.add_patch(Circle((47, 25), 6, fill=False, color="gray", lw=1))
    ax.set_xlim(-1, 95); ax.set_ylim(-1, 51); ax.set_aspect("equal"); ax.axis("off")


def panel(ax, title, frame, shooter, p, made, dist, contest, is3):
    pl, ball, (steam, sx, sy) = frame
    draw_court(ax)
    for pid, (tm, x, y) in pl.items():
        if pid == shooter:
            continue
        opp = tm != steam
        ax.scatter([x], [y], s=70, c=("#d9534f" if opp else "#4a90d9"),
                   edgecolors="k", linewidths=0.5, zorder=3)
    ax.scatter([sx], [sy], s=170, marker="*", c="#2c5f8a", edgecolors="k", linewidths=0.8, zorder=5)
    if ball:
        ax.scatter([ball[0]], [ball[1]], s=34, c="darkorange", edgecolors="k", linewidths=0.5, zorder=6)
    bk, _ = nearer_basket(sx, sy)
    ax.plot([sx, bk[0]], [sy, bk[1]], ":", color="#2c5f8a", lw=1, zorder=2)
    res = "MADE" if made else "MISS"
    rc = "#2e7d32" if made else "#c62828"
    ax.set_title(f"{title}\nP(make)={p:.2f}  ·  {dist:.0f}ft{' 3PT' if is3 else ''}  ·  def {contest:.1f}ft  "
                 f"·  actually {res}", fontsize=9, color="k")
    ax.text(0.5, -0.04, res, transform=ax.transAxes, ha="center", va="top",
            fontsize=11, fontweight="bold", color=rc)


def main():
    idx = build_pbp_index()
    pool = []   # (row, frame)
    for f in sorted(glob.glob(os.path.join(DATA_DIR, "*.7z")))[:6]:
        gj = load_game_from_7z(f); gint = int(gj["gameid"])
        evmap = {}
        for ev in gj.get("events", []):
            try:
                evmap[int(ev.get("eventId"))] = ev
            except Exception:
                pass
        for r in reseg_game(gj, idx):
            ev = evmap.get(r["eventnum"]); info = idx.get((gint, r["eventnum"]))
            if ev is None or info is None or info["ptime"] is None:
                continue
            fr = release_frame(ev, r["shooter"], info["ptime"], info["period"])
            if fr is not None:
                pool.append((r, fr))
    rows = [r for r, _ in pool]
    pr = P.score_rows(rows, "track")
    for i, (r, _) in enumerate(pool):
        r["_p"] = pr[i]
    dist = lambda r: r["pbp_dist"] if not np.isnan(r["pbp_dist"]) else r["track_dist"]
    ct = lambda r: r["contest"] if not np.isnan(r["contest"]) else 5.0

    def pick(cond, key, rev=False):
        c = [(r, fr) for r, fr in pool if cond(r)]
        if not c:
            return None
        return sorted(c, key=lambda rf: key(rf[0]), reverse=rev)[0]

    # representative examples: realistic contest ranges (avoid bizarre broken-play extremes), clean outcomes
    near = lambda target: (lambda r: -abs(ct(r) - target))   # prefer contest near a typical value
    picks = [
        ("Half-court heave", pick(lambda r: dist(r) >= 32, dist, rev=True)),
        ("Wide-open layup/dunk", pick(lambda r: r["track_dist"] < 3 and 4 <= ct(r) <= 8 and r["made"] == 1, near(6))),
        ("Tightly contested mid-range", pick(lambda r: 16 <= dist(r) < 22 and ct(r) < 2 and r["made"] == 0, near(1))),
        ("Open catch-and-shoot 3 (made)", pick(lambda r: r["is3"] == 1 and 5 <= ct(r) <= 8 and r["made"] == 1, near(6.5))),
        ("Tightly contested 3 (missed)", pick(lambda r: r["is3"] == 1 and ct(r) < 2.5 and r["made"] == 0, near(1))),
        ("Open mid-range jumper (made)", pick(lambda r: 12 <= dist(r) < 18 and 4 <= ct(r) <= 7 and r["made"] == 1, near(5.5))),
    ]
    picks = [(t, rf) for t, rf in picks if rf is not None]

    n = len(picks); cols = 2; rows_ = (n + 1) // 2
    fig, axes = plt.subplots(rows_, cols, figsize=(15, 4.2 * rows_))
    axes = np.atleast_1d(axes).ravel()
    for ax, (title, (r, fr)) in zip(axes, picks):
        panel(ax, title, fr, r["shooter"], r["_p"], r["made"], dist(r), ct(r), r["is3"])
    for ax in axes[len(picks):]:
        ax.axis("off")
    fig.suptitle("Real plays — deployable model's P(make) vs what actually happened "
                 "(★ shooter · blue offense · red defense · orange ball)", fontsize=11, y=1.0)
    plt.tight_layout()
    out = os.path.join(REPO, "verdict_scripts", "figures", "shot_quality_realplays.png")
    plt.savefig(out, dpi=135, bbox_inches="tight"); plt.close()
    print(f"wrote {out}")
    for title, (r, _) in picks:
        print(f"  {title:<32s} P={r['_p']:.2f} dist={dist(r):.0f}ft def={ct(r):.1f}ft made={r['made']}")


if __name__ == "__main__":
    main()
