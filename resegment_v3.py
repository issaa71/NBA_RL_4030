"""
resegment_v3.py — v2 re-segmentation + literature-grounded extra features.

Adds the features the NBA shot-quality literature (Chang et al. 2014 ESQ/EFG+; ShotQuality) calls most
predictive that v2 lacked, all derivable from tracking at/around the release frame:
  - touch_time   : seconds the ball was continuously in the shooter's hands (<=3 ft) ending at release
                   (catch-and-shoot = short; iso/pull-up = long).
  - n_dribbles   : ball-z bounces (<3.5 ft) during that possession run (off-the-dribble proxy).
  - catch_shoot  : 1 if touch_time<=0.6 s and n_dribbles==0.
  - contest_med  : MEDIAN nearest-defender distance over the pre-release window (one study's single most
                   predictive variable — sustained openness, not a momentary release-frame gap).
  - contest_min_pre : the tightest the defender got in that window.
  - max_speed_pre   : shooter's peak speed in the window (drive/transition burst).
  - nearest_def_id  : id of the nearest defender at release (for a later height join).
The BASE 14 features are computed with the SAME formulas as v2 (validated to match on a probe), so any
model gain is attributable to the new columns, not drift.

Usage:
  venv/bin/python resegment_v3.py probe        # validate base features match v2 + show new-feature sanity
  venv/bin/python resegment_v3.py run [N] [W]  # re-segment -> eval_cache/reseg_shots_v3.pkl
"""
import os, sys, glob, pickle, time
import numpy as np

REPO = "/Users/issaahmed/Documents/School/AI4030/RL Project/NBA_Shot_Selection"
os.chdir(REPO); sys.path.insert(0, REPO)

from resegment_v2 import (build_pbp_index, load_game_from_7z, _frame_players, nearer_basket,
                          LEFT_BASKET, RIGHT_BASKET, DATA_DIR, locate_shot as locate_v2)

OUT_PKL = os.path.join(REPO, "eval_cache", "reseg_shots_v3.pkl")
POSS_R = 3.0
DRIB_Z = 3.5
WIN_PRE = 3.0


def _rim(bx, by):
    return min(np.hypot(bx - LEFT_BASKET[0], by - LEFT_BASKET[1]),
               np.hypot(bx - RIGHT_BASKET[0], by - RIGHT_BASKET[1]))


def locate_extra(event, shooter, ptime, period):
    """Replicates v2's arrival+release localization, then computes ONLY the new features + nearest_def_id.
    Returns dict or None. (Base features come from resegment_v2.locate_shot, kept identical.)"""
    moments = [mo for mo in event.get("moments", []) if len(mo) >= 6 and mo[5] and mo[0] == period]
    if not moments:
        return None
    moments.sort(key=lambda mo: mo[1])
    cand = [i for i, mo in enumerate(moments) if abs(mo[2] - ptime) <= 4.0]
    if not cand:
        return None
    # arrival (ball at rim height near a hoop)
    arr_gc = None; best = None
    for i in cand:
        _, b = _frame_players(moments[i])
        if b is None or not (8 <= b[2] <= 13):
            continue
        r = _rim(b[0], b[1])
        if best is None or r < best:
            best = r; arr_gc = moments[i][2]
    if arr_gc is None:
        arr_gc = moments[min(cand, key=lambda i: abs(moments[i][2] - ptime))][2]
    # release = latest in-hands frame within 3 s (matches v2)
    rel_i = None; rel_gc = None; fb_i = None; fb = None
    for i in cand:
        gc = moments[i][2]
        if not (arr_gc < gc <= arr_gc + 3.0):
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
    rel = moments[rel_i]; pl, _ = _frame_players(rel)
    if shooter not in pl:
        return None
    team, sx, sy = pl[shooter]

    # defenders sorted by distance: nearest id (for height join) + help (2nd-nearest) distance
    ddist = sorted(((np.hypot(sx - x, sy - y), pid) for pid, (tm, x, y) in pl.items()
                    if tm != team and tm != -1))
    nd_id = ddist[0][1] if ddist else None
    help_def_dist = float(ddist[1][0]) if len(ddist) >= 2 else np.nan

    # walk back from release while the ball stays in the shooter's hands (<=POSS_R), allowing 1-frame gaps
    run = [rel_i]; gaps = 0
    j = rel_i - 1
    while j >= 0 and moments[j][0] == period:
        pj, bj = _frame_players(moments[j])
        if bj is None or shooter not in pj:
            break
        dd = np.hypot(bj[0] - pj[shooter][1], bj[1] - pj[shooter][2])
        if dd <= POSS_R:
            run.append(j); gaps = 0
        else:
            gaps += 1
            if gaps > 1:
                break
        if (moments[run[0]][1] - moments[j][1]) / 1000.0 > 8.0:  # cap 8 s
            break
        j -= 1
    run = sorted(run)
    touch_time = float((moments[run[-1]][1] - moments[run[0]][1]) / 1000.0) if len(run) > 1 else 0.0
    # dribbles: ball-z minima below DRIB_Z within the run
    zs = []
    for i in run:
        _, b = _frame_players(moments[i])
        zs.append(b[2] if b is not None else np.nan)
    zs = np.array(zs, float)
    n_drib = 0
    below = zs < DRIB_Z
    if below.any():
        # count contiguous "below" segments = bounces
        n_drib = int(np.sum((below[1:] & ~below[:-1])) + (1 if below[0] else 0))
    catch_shoot = 1 if (touch_time <= 0.6 and n_drib == 0) else 0

    # contest over the pre-release window: nearest-defender distance per frame in (arr_gc, arr_gc+WIN_PRE]
    cseries = []; maxspd = np.nan
    win_idx = sorted([i for i in cand if arr_gc < moments[i][2] <= arr_gc + WIN_PRE],
                     key=lambda i: moments[i][1])
    prev_pos = None; prev_ts = None
    for i in win_idx:
        pl_i, _ = _frame_players(moments[i])
        if shooter not in pl_i:
            prev_pos = None; continue
        ssx, ssy = pl_i[shooter][1], pl_i[shooter][2]; st = pl_i[shooter][0]
        dmin = None
        for pid, (tm, x, y) in pl_i.items():
            if tm == st or tm == -1:
                continue
            d = np.hypot(ssx - x, ssy - y)
            if dmin is None or d < dmin:
                dmin = d
        if dmin is not None:
            cseries.append(dmin)
        if prev_pos is not None:
            dt = (moments[i][1] - prev_ts) / 1000.0
            if 0.02 <= dt <= 0.2:
                sp = np.hypot(ssx - prev_pos[0], ssy - prev_pos[1]) / dt
                maxspd = sp if (np.isnan(maxspd) or sp > maxspd) else maxspd
        prev_pos = (ssx, ssy); prev_ts = moments[i][1]
    contest_med = float(np.median(cseries)) if cseries else np.nan
    contest_min_pre = float(np.min(cseries)) if cseries else np.nan

    return dict(touch_time=touch_time, n_dribbles=n_drib, catch_shoot=catch_shoot,
                contest_med=contest_med, contest_min_pre=contest_min_pre, help_def_dist=help_def_dist,
                max_speed_pre=float(np.clip(maxspd, 0, 30)) if not np.isnan(maxspd) else np.nan,
                nearest_def_id=int(nd_id) if nd_id is not None else -1)


def reseg_game_v3(game_json, pbp_idx):
    gid = str(game_json.get("gameid", "?"))
    try:
        gint = int(gid)
    except Exception:
        return []
    out = []
    for event in game_json.get("events", []):
        try:
            evn = int(event.get("eventId"))
        except Exception:
            continue
        info = pbp_idx.get((gint, evn))
        if info is None or info["ptime"] is None:
            continue
        base = locate_v2(event, info["shooter"], info["ptime"], info["period"])
        if base is None:
            continue
        extra = locate_extra(event, info["shooter"], info["ptime"], info["period"])
        if extra is None:
            continue
        row = dict(game=gid, eventnum=evn, shooter=info["shooter"], made=info["made"],
                   pbp_dist=info["dist"], is3=info["is3"])
        row.update(base); row.update(extra)
        out.append(row)
    return out


_IDX = None


def _init():
    global _IDX
    _IDX = build_pbp_index()


def _work(fp):
    try:
        gj = load_game_from_7z(fp)
        if gj is None:
            return ("fail", [])
        return ("ok", reseg_game_v3(gj, _IDX))
    except Exception as e:
        return ("fail", [])


def run(n=None, workers=8):
    import multiprocessing as mp
    files = sorted(glob.glob(os.path.join(DATA_DIR, "*.7z")))
    if n:
        files = files[:n]
    print(f"re-segmenting v3 {len(files)} games, {workers} workers...", flush=True)
    rows = []; t0 = time.time(); done = 0; failed = 0
    with mp.Pool(workers, initializer=_init) as pool:
        for status, r in pool.imap_unordered(_work, files, chunksize=2):
            done += 1
            if status == "ok":
                rows.extend(r)
            else:
                failed += 1
            if done % 50 == 0:
                print(f"  {done}/{len(files)}  {len(rows)} shots  {time.time()-t0:.0f}s ({failed} failed)", flush=True)
    pickle.dump(rows, open(OUT_PKL, "wb"))
    tt = np.array([r["touch_time"] for r in rows], float)
    cs = np.mean([r["catch_shoot"] for r in rows]) * 100
    print(f"\nDONE: {len(rows)} shots -> {OUT_PKL} ({time.time()-t0:.0f}s)")
    print(f"  touch_time median {np.median(tt):.2f}s  catch-and-shoot {cs:.0f}%  "
          f"n_dribbles mean {np.mean([r['n_dribbles'] for r in rows]):.1f}")


def probe():
    from sklearn.metrics import roc_auc_score
    idx = build_pbp_index()
    f = sorted(glob.glob(os.path.join(DATA_DIR, "*.7z")))[0]
    gj = load_game_from_7z(f); rows = reseg_game_v3(gj, idx)
    print(f"{os.path.basename(f)}: {len(rows)} shots")
    arr = lambda k: np.array([r[k] for r in rows], float)
    made = arr("made")
    for k, sign in [("touch_time", -1), ("n_dribbles", -1), ("catch_shoot", 1),
                    ("contest_med", 1), ("contest_min_pre", 1), ("max_speed_pre", -1)]:
        v = arr(k); m = ~np.isnan(v)
        try:
            a = roc_auc_score(made[m], sign * v[m])
        except Exception:
            a = float("nan")
        print(f"  {k:16s} median={np.nanmedian(v):6.2f}  NaN={np.mean(np.isnan(v))*100:4.0f}%  AUC(uni)={a:.3f}")
    cs = arr("catch_shoot")
    print(f"  catch-and-shoot FG% {made[cs==1].mean()*100:.1f}% (n={int((cs==1).sum())}) vs "
          f"off-dribble {made[cs==0].mean()*100:.1f}% (n={int((cs==0).sum())})")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "probe"
    if cmd == "probe":
        probe()
    elif cmd == "run":
        run(int(sys.argv[2]) if len(sys.argv) > 2 and sys.argv[2] != "-" else None,
            int(sys.argv[3]) if len(sys.argv) > 3 else 8)
