"""
passing_check.py — "should the shooter have passed to the open guy?" via the shot-quality model.

The shot-quality model scores a SHOT, not a pass. But we can use it counterfactually: at the real release
frame, score the shooter's shot AND each offensive teammate's *hypothetical* shot from where they're
standing (their distance to the basket, their nearest defender, their lane, etc. — the exact same features,
via shot_features.release_features). The teammate with the highest P(make) is the model's preferred option;
if it beats the shooter by a clear margin, the model says the shooter passed up a better look — "the open
guy."

This is the decision the retired RL agent tried (and failed) to make; here it falls straight out of the
verified shot-quality model. We (a) measure, over real contested shots, how often a teammate had a
materially better look, and (b) render a few possessions showing it.

Run: venv/bin/python passing_check.py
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
from shot_features import frame_players, nearer_basket
from resegment_v2 import build_pbp_index, load_game_from_7z, DATA_DIR
from resegment_v3 import reseg_game_v3 as reseg_game  # v3 rows (touch_time, contest_med, help_def, ...)
import shot_quality as SQ
import predict_shot_quality as P

MARGIN = 0.08   # a teammate "better look" must beat the shooter's P by at least this


def release_with_prev(event, shooter, ptime, period):
    """Return (release players, prev players, dt, shooter_team) using the fixed localization."""
    M = [mo for mo in event.get("moments", []) if len(mo) >= 6 and mo[5] and mo[0] == period]
    if not M:
        return None
    M.sort(key=lambda mo: mo[1])
    ci = [i for i, mo in enumerate(M) if abs(mo[2] - ptime) <= 4.0]
    if not ci:
        return None
    arr = None; best = None
    for i in ci:
        _, b = frame_players(M[i])
        if b is None or not (8 <= b[2] <= 13):
            continue
        r = min(np.hypot(b[0]-SF.LEFT_BASKET[0], b[1]-SF.LEFT_BASKET[1]),
                np.hypot(b[0]-SF.RIGHT_BASKET[0], b[1]-SF.RIGHT_BASKET[1]))
        if best is None or r < best:
            best = r; arr = M[i][2]
    if arr is None:
        arr = M[min(ci, key=lambda i: abs(M[i][2]-ptime))][2]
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
    rel = M[rel_i]; pl, _ = frame_players(rel)
    if shooter not in pl:
        return None
    prev_pl = None; dt = None
    if rel_i > 0:
        prev = M[rel_i-1]; dt = (rel[1]-prev[1])/1000.0; prev_pl, _ = frame_players(prev)
    return pl, prev_pl, dt, pl[shooter][0], rel


def option_quality(pl, prev_pl, dt, player, period, gc, sc):
    """P(make) if `player` shot from their current spot (same model, tracking features)."""
    feats = SF.release_features(pl, prev_pl, dt, player, period, gc, sc)
    if feats is None:
        return None
    feats["pbp_dist"] = np.nan; feats["is3"] = 0; feats["made"] = 0  # tracking-only scoring
    return float(P.score_rows([feats], "track")[0]), feats


def draw_court(ax):
    for bx in (SF.LEFT_BASKET[0], SF.RIGHT_BASKET[0]):
        ax.add_patch(Circle((bx, 25), 0.75, color="darkorange", fill=False, lw=1.4))
        ax.add_patch(Arc((bx, 25), 47.5, 47.5, theta1=-68 if bx < 47 else 112,
                         theta2=68 if bx < 47 else 248, color="gray", lw=1))
    ax.add_patch(Rectangle((0, 0), 94, 50, fill=False, lw=1.2, color="k"))
    ax.plot([47, 47], [0, 50], color="gray", lw=1)
    ax.set_xlim(-1, 95); ax.set_ylim(-1, 51); ax.set_aspect("equal"); ax.axis("off")


def main():
    idx = build_pbp_index()
    cases = []   # (shooter_p, best_tm_p, frame, shooter, tm_id, made)
    n_shots = 0; n_better = 0
    for f in sorted(glob.glob(os.path.join(DATA_DIR, "*.7z")))[:8]:
        gj = load_game_from_7z(f); gint = int(gj["gameid"])
        evmap = {}
        for ev in gj.get("events", []):
            try:
                evmap[int(ev.get("eventId"))] = ev
            except Exception:
                pass
        for r in reseg_game(gj, idx):
            info = idx.get((gint, r["eventnum"])); ev = evmap.get(r["eventnum"])
            if info is None or ev is None or info["ptime"] is None:
                continue
            got = release_with_prev(ev, r["shooter"], info["ptime"], info["period"])
            if got is None:
                continue
            pl, prev_pl, dt, steam, rel = got
            sc = rel[3] if rel[3] is not None else np.nan
            sq = option_quality(pl, prev_pl, dt, r["shooter"], rel[0], rel[2], sc)
            if sq is None:
                continue
            shooter_p = sq[0]
            mates = [pid for pid, p in pl.items() if p[0] == steam and pid != r["shooter"]]
            best = None
            for m in mates:
                oq = option_quality(pl, prev_pl, dt, m, rel[0], rel[2], sc)
                if oq and (best is None or oq[0] > best[1]):
                    best = (m, oq[0])
            if best is None:
                continue
            n_shots += 1
            if best[1] >= shooter_p + MARGIN:
                n_better += 1
                cases.append((shooter_p, best[1], pl, r["shooter"], best[0], r["made"], rel))

    print(f"contested-or-any real shots analysed: {n_shots}")
    print(f"shots where a teammate had a materially better look (Δ≥{MARGIN}): {n_better} "
          f"({n_better/max(n_shots,1)*100:.0f}%)")
    print("(So the model agrees with the shooter's choice ~"
          f"{100-n_better/max(n_shots,1)*100:.0f}% of the time, and flags the rest as 'pass to the open guy'.)")

    # render the 4 clearest "should have passed" possessions (largest gap, shooter actually missed)
    cases.sort(key=lambda c: (c[5] == 0, c[1] - c[0]), reverse=True)
    show = cases[:4]
    if show:
        fig, axes = plt.subplots(2, 2, figsize=(15, 8.6)); axes = axes.ravel()
        for ax, (sp, tp, pl, sh, tm, made, rel) in zip(axes, show):
            draw_court(ax)
            steam = pl[sh][0]
            for pid, (tmid, x, y) in pl.items():
                if pid == sh or pid == tm:
                    continue
                ax.scatter([x], [y], s=60, c=("#d9534f" if tmid != steam else "#9bbbd9"),
                           edgecolors="k", lw=0.4, zorder=3)
            sx, sy = pl[sh][1], pl[sh][2]; tx, ty = pl[tm][1], pl[tm][2]
            ax.annotate("", xy=(tx, ty), xytext=(sx, sy),
                        arrowprops=dict(arrowstyle="->", color="#2e7d32", lw=2), zorder=4)
            ax.scatter([sx], [sy], s=200, marker="*", c="#c62828", edgecolors="k", lw=0.8, zorder=5)
            ax.scatter([tx], [ty], s=200, marker="*", c="#2e7d32", edgecolors="k", lw=0.8, zorder=5)
            ax.set_title(f"shooter took it: P(make)={sp:.2f}  ({'MADE' if made else 'MISSED'})\n"
                         f"open teammate's look: P(make)={tp:.2f}  → model says PASS  (+{tp-sp:.2f})",
                         fontsize=9)
        fig.suptitle("'Pass to the open guy?' — the shot-quality model scores every option at the shot moment\n"
                     "(red ★ = shooter · green ★ = teammate with the best look · arrow = the pass the model prefers)",
                     fontsize=11, y=1.0)
        plt.tight_layout()
        out = os.path.join(REPO, "verdict_scripts", "figures", "shot_quality_passing.png")
        plt.savefig(out, dpi=135, bbox_inches="tight"); plt.close()
        print(f"\nwrote {out}")
        for sp, tp, pl, sh, tm, made, rel in show:
            print(f"  shooter P={sp:.2f} ({'made' if made else 'missed'})  vs open teammate P={tp:.2f}  (+{tp-sp:.2f})")


if __name__ == "__main__":
    main()
