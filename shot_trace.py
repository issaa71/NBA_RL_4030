"""
shot_trace.py — frame-by-frame VISUAL trace of real shots (the foundation sense-check).

Everything (features, model, decisions) rests on the re-segmentation localizing the right shooter, the
right release frame, and a sensible ball trajectory. This renders a strip of frames around each shot
(gather → release → flight → arrival) showing all players + the ball with its height, so you can SEE that:
  - the ★ shooter is the player who actually launches the ball,
  - the marked release frame is the moment the ball leaves the hands (low, in-hands → rising),
  - the ball then arcs toward the rim (height climbs then drops to ~10 ft at the hoop).

Run: venv/bin/python shot_trace.py
"""
import os, sys, glob
import numpy as np

REPO = "/Users/issaahmed/Documents/School/AI4030/RL Project/NBA_Shot_Selection"
os.chdir(REPO); sys.path.insert(0, REPO)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle, Arc

import shot_features as SF
from shot_features import frame_players
from resegment_v2 import build_pbp_index, load_game_from_7z, DATA_DIR
from resegment_v3 import reseg_game_v3 as reseg_game  # v3 rows (touch_time, contest_med, help_def, ...)


def localize(event, shooter, ptime, period):
    """Return (sorted moments, release index) with the fixed localization, or None."""
    M = [mo for mo in event.get("moments", []) if len(mo) >= 6 and mo[5] and mo[0] == period]
    if not M:
        return None
    M.sort(key=lambda mo: mo[1])
    ci = [i for i, mo in enumerate(M) if abs(mo[2] - ptime) <= 4.0]
    if not ci:
        return None
    arr = None; best = None; arr_i = None
    for i in ci:
        _, b = frame_players(M[i])
        if b is None or not (8 <= b[2] <= 13):
            continue
        r = min(np.hypot(b[0]-SF.LEFT_BASKET[0], b[1]-SF.LEFT_BASKET[1]),
                np.hypot(b[0]-SF.RIGHT_BASKET[0], b[1]-SF.RIGHT_BASKET[1]))
        if best is None or r < best:
            best = r; arr = M[i][2]; arr_i = i
    if arr is None:
        arr_i = min(ci, key=lambda i: abs(M[i][2]-ptime)); arr = M[arr_i][2]
    rel_i = None; rel_gc = None; fb_i = None; fb = None
    for i in ci:
        gc = M[i][2]
        if not (arr < gc <= arr + 3.0):
            continue
        pl, b = frame_players(M[i])
        if b is None or shooter not in pl:
            continue
        bsh = np.hypot(b[0]-pl[shooter][1], b[1]-pl[shooter][2])
        if fb is None or bsh < fb:
            fb = bsh; fb_i = i
        if bsh <= 3.0 and (rel_gc is None or gc < rel_gc):
            rel_gc = gc; rel_i = i
    rel_i = rel_i if rel_i is not None else fb_i
    if rel_i is None:
        return None
    return M, rel_i, arr_i


def basket_for(M, rel_i, shooter):
    pl, _ = frame_players(M[rel_i])
    bk, _ = SF.nearer_basket(pl[shooter][1], pl[shooter][2])
    return bk


def draw_panel(ax, mo, shooter, bk, tag, is_release=False):
    pl, ball = frame_players(mo)
    steam = pl[shooter][0] if shooter in pl else None
    # FULL court (no zoom ambiguity); both baskets drawn, the TARGET one highlighted green
    ax.set_xlim(-2, 96); ax.set_ylim(-2, 52); ax.set_aspect("equal"); ax.axis("off")
    ax.add_patch(Rectangle((0, 0), 94, 50, fill=False, lw=1.0, color="k"))
    ax.plot([47, 47], [0, 50], color="lightgray", lw=0.8)
    for hoop in (SF.LEFT_BASKET, SF.RIGHT_BASKET):
        is_t = (hoop[0] == bk[0])
        ax.add_patch(Circle((hoop[0], 25), 0.9, color=("#2e7d32" if is_t else "#777"),
                            fill=False, lw=2.2 if is_t else 1.0, zorder=2))
        if is_t:
            ax.text(hoop[0], 47.5, "TARGET\nHOOP", ha="center", fontsize=6.5, color="#2e7d32", zorder=2)
    sx, sy = (pl[shooter][1], pl[shooter][2]) if shooter in pl else (None, None)
    if is_release and sx is not None:
        ax.plot([sx, bk[0]], [sy, bk[1]], ":", color="#2c5f8a", lw=1.1, zorder=1)
    for pid, (tm, x, y) in pl.items():
        if pid == shooter:
            ax.scatter([x], [y], s=150, marker="*", c="#2c5f8a", edgecolors="k", lw=0.7, zorder=5)
        else:
            ax.scatter([x], [y], s=42, c=("#d9534f" if tm != steam else "#9bbbd9"),
                       edgecolors="k", lw=0.3, zorder=3)
    if ball:
        ax.scatter([ball[0]], [ball[1]], s=16 + ball[2]*6, marker="o", c="#ff8c00",
                   edgecolors="k", lw=0.6, zorder=6)
        ax.text(ball[0], ball[1]+2.4, f"ball z={ball[2]:.0f}'", fontsize=6.5, ha="center", color="#a0522d", zorder=7)
    ax.set_title(tag, fontsize=8.5)


def trace_shot(M, rel_i, arr_i, shooter, label, made, dist):
    bk = basket_for(M, rel_i, shooter)
    # frames from ~0.8s before release to arrival
    offs = [-20, -12, -6, 0, max(4, (arr_i-rel_i)//2 if arr_i and arr_i > rel_i else 8),
            (arr_i - rel_i) if arr_i and arr_i > rel_i else 16]
    idxs = [min(max(rel_i + o, 0), len(M)-1) for o in offs]
    fig, axes = plt.subplots(1, len(idxs), figsize=(3.4*len(idxs), 2.6))
    for k, (ax, i) in enumerate(zip(axes, idxs)):
        gc = M[i][2]
        is_rel = (i == rel_i)
        rel_tag = "  ◀ RELEASE" if is_rel else ("  ◀ at rim" if i == arr_i else "")
        draw_panel(ax, M[i], shooter, bk, f"t={gc:.1f}s{rel_tag}", is_release=is_rel)
    fig.suptitle(f"{label}  —  PBP {dist:.0f}ft, {'MADE' if made else 'MISSED'}  "
                 f"(★ shooter · light-blue offense · red defense · orange ball, size∝height · green ring = target hoop)",
                 fontsize=9.5, y=1.06)
    plt.tight_layout()
    return fig


def main():
    idx = build_pbp_index()
    # find clear examples in a couple of games
    picks = {}   # label -> (event, info, row)
    want = [("Layup at the rim", lambda r: r["track_dist"] < 3 and r["made"] == 1),
            ("Contested jumper (18-22ft)", lambda r: 18 <= (r["pbp_dist"] if not np.isnan(r["pbp_dist"]) else 99) < 22 and (r["contest"] or 9) < 3),
            ("Catch-and-shoot 3", lambda r: r["is3"] == 1 and (r["contest"] or 0) >= 5 and r["made"] == 1)]
    for f in sorted(glob.glob(os.path.join(DATA_DIR, "*.7z")))[:6]:
        gj = load_game_from_7z(f); gint = int(gj["gameid"])
        evmap = {}
        for ev in gj.get("events", []):
            try:
                evmap[int(ev.get("eventId"))] = ev
            except Exception:
                pass
        for r in reseg_game(gj, idx):
            for label, cond in want:
                if label in picks:
                    continue
                try:
                    ok = cond(r)
                except Exception:
                    ok = False
                if ok:
                    picks[label] = (evmap.get(r["eventnum"]), idx.get((gint, r["eventnum"])), r)
        if len(picks) == len(want):
            break

    for label, (ev, info, r) in picks.items():
        if ev is None or info is None or info["ptime"] is None:
            continue
        loc = localize(ev, r["shooter"], info["ptime"], info["period"])
        if loc is None:
            print(f"  {label}: could not localize"); continue
        M, rel_i, arr_i = loc
        d = r["pbp_dist"] if not np.isnan(r["pbp_dist"]) else r["track_dist"]
        fig = trace_shot(M, rel_i, arr_i, r["shooter"], label, r["made"], d)
        out = os.path.join(REPO, "verdict_scripts", "figures",
                           f"trace_{label.split()[0].lower().replace('-','')}.png")
        fig.savefig(out, dpi=130, bbox_inches="tight"); plt.close(fig)
        # text sanity: ball height over the strip
        zs = [frame_players(M[min(max(rel_i+o,0),len(M)-1)])[1][2] for o in [-20,-12,-6,0,8,16]]
        print(f"  {label}: shooter={r['shooter']} rel_t={M[rel_i][2]:.1f}s  ball z over strip={[round(z,1) for z in zs]}  -> {out}")


if __name__ == "__main__":
    main()
