"""
spacing_features.py — team-context (spacing/teamwork) features at the release frame.

Sliz (2017, arXiv:1703.07030) found offensive SPACING / ball-movement (teamwork) features rank ABOVE
individual matchup features for predicting makes. Our model is shooter-centric (shooter + nearest
defender); this adds the full-court geometry at release, all derivable from the 10 player positions:
  - off_hull   : convex-hull area of the 5 offensive players (floor spacing)
  - def_hull   : convex-hull area of the 5 defenders
  - nn_teammate: distance from shooter to nearest teammate (is he isolated / spotted-up?)
  - mean_spacing: mean shooter-to-teammate distance
  - n_def_paint: defenders in the paint at release (help/rim congestion)
  - n_off_paint: offensive players in the paint (crowding)
  - def_to_off_ratio: def_hull / off_hull (defense spread vs offense spread)

Re-localizes each PBP shot's release exactly as resegment_v3, then computes spacing -> joins by
(game, eventnum). Output: eval_cache/spacing.pkl  (list of {game, eventnum, <spacing>}).

Usage: venv/bin/python spacing_features.py run [N] [W]   /   probe
"""
import os, sys, glob, pickle, time
import numpy as np

REPO = "/Users/issaahmed/Documents/School/AI4030/RL Project/NBA_Shot_Selection"
os.chdir(REPO); sys.path.insert(0, REPO)
from resegment_v2 import build_pbp_index, load_game_from_7z, _frame_players, LEFT_BASKET, RIGHT_BASKET, DATA_DIR

OUT = os.path.join(REPO, "eval_cache", "spacing.pkl")


def _rim(bx, by):
    return min(np.hypot(bx - LEFT_BASKET[0], by - LEFT_BASKET[1]),
               np.hypot(bx - RIGHT_BASKET[0], by - RIGHT_BASKET[1]))


def release_players(event, shooter, ptime, period):
    """Return (players-at-release dict, shooter_team) using the v3 localization, or None."""
    M = [mo for mo in event.get("moments", []) if len(mo) >= 6 and mo[5] and mo[0] == period]
    if not M:
        return None
    M.sort(key=lambda mo: mo[1])
    cand = [i for i, mo in enumerate(M) if abs(mo[2] - ptime) <= 4.0]
    if not cand:
        return None
    arr = None; best = None
    for i in cand:
        _, b = _frame_players(M[i])
        if b is None or not (8 <= b[2] <= 13):
            continue
        r = _rim(b[0], b[1])
        if best is None or r < best:
            best = r; arr = M[i][2]
    if arr is None:
        arr = M[min(cand, key=lambda i: abs(M[i][2] - ptime))][2]
    rel_i = None; rel_gc = None; fb_i = None; fb = None
    for i in cand:
        gc = M[i][2]
        if not (arr < gc <= arr + 3.0):
            continue
        pl, b = _frame_players(M[i])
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
    pl, _ = _frame_players(M[rel_i])
    if shooter not in pl:
        return None
    return pl, pl[shooter][0]


def _hull_area(pts):
    if len(pts) < 3:
        return 0.0
    try:
        from scipy.spatial import ConvexHull
        return float(ConvexHull(np.array(pts)).volume)  # 'volume' = area in 2D
    except Exception:
        return 0.0


def spacing(pl, shooter, steam):
    off = [(x, y) for pid, (tm, x, y) in pl.items() if tm == steam]
    deff = [(x, y) for pid, (tm, x, y) in pl.items() if tm != steam and tm != -1]
    sx, sy = pl[shooter][1], pl[shooter][2]
    bk = LEFT_BASKET if abs(sx - LEFT_BASKET[0]) <= abs(sx - RIGHT_BASKET[0]) else RIGHT_BASKET
    mates = [(x, y) for pid, (tm, x, y) in pl.items() if tm == steam and pid != shooter]
    md = [np.hypot(sx - x, sy - y) for x, y in mates]
    in_paint = lambda x, y: abs(x - bk[0]) <= 19 and 17 <= y <= 33
    return dict(off_hull=_hull_area(off), def_hull=_hull_area(deff),
                nn_teammate=float(min(md)) if md else np.nan,
                mean_spacing=float(np.mean(md)) if md else np.nan,
                n_def_paint=int(sum(1 for x, y in deff if in_paint(x, y))),
                n_off_paint=int(sum(1 for x, y in off if in_paint(x, y))),
                def_to_off_ratio=float(_hull_area(deff) / _hull_area(off)) if _hull_area(off) > 1 else np.nan)


def game_spacing(gj, idx):
    gid = str(gj.get("gameid", "?"))
    try:
        gint = int(gid)
    except Exception:
        return []
    out = []
    for ev in gj.get("events", []):
        try:
            evn = int(ev.get("eventId"))
        except Exception:
            continue
        info = idx.get((gint, evn))
        if info is None or info["ptime"] is None:
            continue
        rp = release_players(ev, info["shooter"], info["ptime"], info["period"])
        if rp is None:
            continue
        pl, steam = rp
        out.append(dict(game=gid, eventnum=evn, **spacing(pl, info["shooter"], steam)))
    return out


_IDX = None


def _init():
    global _IDX; _IDX = build_pbp_index()


def _work(fp):
    try:
        gj = load_game_from_7z(fp)
        return ("ok", game_spacing(gj, _IDX)) if gj else ("fail", [])
    except Exception:
        return ("fail", [])


def run(n=None, workers=8):
    import multiprocessing as mp
    files = sorted(glob.glob(os.path.join(DATA_DIR, "*.7z")))
    if n:
        files = files[:n]
    print(f"spacing over {len(files)} games, {workers} workers...", flush=True)
    rows = []; t0 = time.time(); done = 0
    with mp.Pool(workers, initializer=_init) as pool:
        for status, r in pool.imap_unordered(_work, files, chunksize=2):
            done += 1; rows.extend(r)
            if done % 100 == 0:
                print(f"  {done}/{len(files)}  {len(rows)} shots  {time.time()-t0:.0f}s", flush=True)
    pickle.dump(rows, open(OUT, "wb"))
    oh = np.array([r["off_hull"] for r in rows], float)
    print(f"DONE: {len(rows)} -> {OUT} ({time.time()-t0:.0f}s); off_hull median {np.nanmedian(oh):.0f} sqft")


def probe():
    from sklearn.metrics import roc_auc_score
    idx = build_pbp_index()
    # quick univariate AUC on a few games (needs makes)
    rows = []
    for f in sorted(glob.glob(os.path.join(DATA_DIR, "*.7z")))[:5]:
        gj = load_game_from_7z(f); rows += game_spacing(gj, idx)
    # join makes via pbp
    made = []; keep = []
    for r in rows:
        info = idx.get((int(r["game"]), r["eventnum"]))
        if info: made.append(info["made"]); keep.append(r)
    made = np.array(made)
    print(f"{len(keep)} shots over 5 games")
    for k in ["off_hull", "def_hull", "nn_teammate", "mean_spacing", "n_def_paint", "n_off_paint", "def_to_off_ratio"]:
        v = np.array([r[k] for r in keep], float); m = ~np.isnan(v)
        try:
            a = roc_auc_score(made[m], v[m]); a = max(a, 1 - a)
        except Exception:
            a = float("nan")
        print(f"  {k:18s} median={np.nanmedian(v):7.1f}  |AUC-0.5|+0.5={a:.3f}")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "probe"
    if cmd == "probe":
        probe()
    elif cmd == "run":
        run(int(sys.argv[2]) if len(sys.argv) > 2 and sys.argv[2] != "-" else None,
            int(sys.argv[3]) if len(sys.argv) > 3 else 8)
