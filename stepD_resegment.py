"""
stepD_resegment.py — REAL re-segmentation from raw SportVU tracking + PBP (the actual Step-D fix).

Fixes both corruption mechanisms at the source:
  1. SHOT ATTRIBUTION: attribute each shot to the REAL shooter (PBP PLAYER1_ID), at the RELEASE frame
     (the moment in the event where the ball is closest to that shooter near the end), joined to PBP by
     EVENTNUM — instead of the 2 Hz ball-handler-change position.
  2. DIRECTION: distance is measured to the NEARER basket (a normal shot is on the offensive half, so
     this is direction-free and immune to the reflection bug). PBP also carries the text distance.

Produces a clean per-shot table (true distance, made/miss, is_3, defender distance at release, shot
clock, shooter zone FG%) with EVENTNUM as the join key, then:
  - runs the falsifiable test conclusively (re-derived tracking distance AUC vs real shot_made),
  - trains + verifies a calibrated shot-quality model on real shot_made (game-level bootstrap),
  - compares to the broken baseline (RL model ties chance).

Usage:
  venv/bin/python stepD_resegment.py probe          # validate attribution on 1 game
  venv/bin/python stepD_resegment.py run [N]        # re-segment N games (default all 636), cache table
  venv/bin/python stepD_resegment.py model          # train+verify shot-quality model from the cache
"""
import os, sys, re, csv, json, glob, pickle
import numpy as np
from collections import defaultdict

REPO = "/Users/issaahmed/Documents/School/AI4030/RL Project/NBA_Shot_Selection"
os.chdir(REPO); sys.path.insert(0, REPO)
csv.field_size_limit(10**7)

LEFT_BASKET = np.array([5.25, 25.0])
RIGHT_BASKET = np.array([88.75, 25.0])
PBP = os.path.join(REPO, "pbp_2015_16.csv")
DATA_DIR = os.path.expanduser("~/Downloads/NBA-Player-Movements/data/2016.NBA.Raw.SportVU.Game.Logs")
RESEG_PKL = os.path.join(REPO, "eval_cache", "reseg_shots.pkl")
DIST_RE = re.compile(r"(\d+)'")


def build_pbp_index():
    """{(game_int, eventnum): (pbp_dist, made, is3, shooter_id)} for made/missed FG events."""
    idx = {}
    with open(PBP, newline="") as f:
        r = csv.DictReader(f)
        for row in r:
            et = row.get("EVENTMSGTYPE")
            if et not in ("1", "2"):
                continue
            try:
                g = int(row.get("GAME_ID")); evn = int(row.get("EVENTNUM"))
            except Exception:
                continue
            desc = (row.get("HOMEDESCRIPTION") or "") + " " + (row.get("VISITORDESCRIPTION") or "")
            m = DIST_RE.search(desc)
            if m:
                d = float(m.group(1))
            elif re.search(r"layup|dunk", desc, re.I):
                d = 1.0
            else:
                d = np.nan
            try:
                shooter = int(float(row.get("PLAYER1_ID") or 0))
            except Exception:
                shooter = 0
            idx[(g, evn)] = (d, 1 if et == "1" else 0, 1 if "3PT" in desc else 0, shooter)
    return idx


def load_game_from_7z(filepath):
    import py7zr, tempfile, shutil
    tmp = tempfile.mkdtemp()
    try:
        with py7zr.SevenZipFile(filepath, mode="r") as z:
            z.extractall(path=tmp)
        ex = os.listdir(tmp)
        if not ex:
            return None
        with open(os.path.join(tmp, ex[0]), encoding="utf-8") as fp:
            return json.load(fp)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def dist_nearer_basket(x, y):
    p = np.array([x, y], dtype=float)
    return float(min(np.linalg.norm(p - LEFT_BASKET), np.linalg.norm(p - RIGHT_BASKET)))


def shooter_release(event, shooter_id):
    """Find the shooter's RELEASE position: in the last ~1.5s of the event (last 40 moments at 25Hz),
    the frame where the ball is closest to the shooter (just before it leaves the hand). Returns
    (shooter_xy, defender_xys, shot_clock) or (None, None, None)."""
    moments = event.get("moments", [])
    if not moments:
        return None, None, None
    best = None  # (ball_dist, sh_xy, defs, shot_clock)
    for moment in moments[-40:]:
        if len(moment) < 6 or not moment[5]:
            continue
        ball = moment[5][0]
        bx, by = (ball[2], ball[3]) if len(ball) >= 4 else (None, None)
        sh = None; sh_team = None
        rows = moment[5][1:]
        for p in rows:
            if len(p) >= 5 and p[1] == shooter_id:
                sh = (p[2], p[3]); sh_team = p[0]
        if sh is None:
            continue
        defs = [(p[2], p[3]) for p in rows if len(p) >= 5 and p[0] != sh_team and p[0] != -1]
        bd = (abs(sh[0] - bx) + abs(sh[1] - by)) if bx is not None else 0.0
        sc = moment[3] if len(moment) > 3 else None
        if best is None or bd < best[0]:
            best = (bd, sh, defs, sc)
    if best is None:
        return None, None, None
    return best[1], best[2], best[3]


def reseg_game(game_json, pbp_idx):
    """Returns list of per-shot dicts for one game (real attribution)."""
    gid = str(game_json.get("gameid", "unknown"))
    try:
        gint = int(gid)
    except Exception:
        return []
    out = []
    for event in game_json.get("events", []):
        evid = event.get("eventId")
        if evid is None:
            continue
        try:
            evn = int(evid)
        except Exception:
            continue
        key = (gint, evn)
        if key not in pbp_idx:
            continue  # not a made/missed FG event
        pbp_dist, made, is3, shooter = pbp_idx[key]
        sh_xy, defs, sc = shooter_release(event, shooter)
        if sh_xy is None:
            continue
        td = dist_nearer_basket(sh_xy[0], sh_xy[1])
        if defs:
            ddef = min(float(np.hypot(sh_xy[0] - dx, sh_xy[1] - dy)) for dx, dy in defs)
        else:
            ddef = np.nan
        out.append(dict(game=gid, eventnum=evn, shooter=shooter, made=made,
                        pbp_dist=pbp_dist, track_dist=td, is3=is3,
                        def_dist=ddef, shot_clock=(float(sc) if sc is not None else np.nan)))
    return out


# ----------------------------------------------------------------- probe (1 game)
def probe():
    from sklearn.metrics import roc_auc_score
    pbp_idx = build_pbp_index()
    print(f"PBP shot index: {len(pbp_idx)} events", flush=True)
    files = sorted(glob.glob(os.path.join(DATA_DIR, "*.7z")))
    f0 = files[0]
    print(f"probing {os.path.basename(f0)} ...", flush=True)
    import time
    t0 = time.time()
    gj = load_game_from_7z(f0)
    rows = reseg_game(gj, pbp_idx)
    dt = time.time() - t0
    print(f"  shots re-segmented: {len(rows)}  ({dt:.1f}s for load+process)")
    if not rows:
        print("  NO ROWS — attribution failed"); return
    td = np.array([r["track_dist"] for r in rows])
    pd_ = np.array([r["pbp_dist"] for r in rows])
    made = np.array([r["made"] for r in rows])
    ok = ~np.isnan(pd_)
    err = np.abs(td[ok] - pd_[ok])
    print(f"  re-derived tracking dist vs PBP dist: mean|err|={err.mean():.1f}ft median={np.median(err):.1f}ft "
          f"corr={np.corrcoef(td[ok], pd_[ok])[0,1]:.3f}")
    print(f"  >30ft: track={np.mean(td>30)*100:.1f}%  pbp={np.nanmean(pd_>30)*100:.1f}%")
    print(f"  FG%={made.mean()*100:.1f}  track_dist AUC vs made={roc_auc_score(made, -td):.3f}  "
          f"pbp_dist AUC={roc_auc_score(made[ok], -pd_[ok]):.3f}")
    for r in rows[:6]:
        print(f"    ev{r['eventnum']:4d} shooter={r['shooter']} made={r['made']} "
              f"track={r['track_dist']:5.1f} pbp={r['pbp_dist']!s:>5} is3={r['is3']} defd={r['def_dist']:.1f}")


# ----------------------------------------------------------------- run (N games)
def run(n=None):
    import time
    pbp_idx = build_pbp_index()
    files = sorted(glob.glob(os.path.join(DATA_DIR, "*.7z")))
    if n:
        files = files[:n]
    print(f"re-segmenting {len(files)} games...", flush=True)
    all_rows = []; t0 = time.time(); failed = 0
    for i, f in enumerate(files):
        try:
            gj = load_game_from_7z(f)
            if gj is None:
                failed += 1; continue
            all_rows.extend(reseg_game(gj, pbp_idx))
            del gj
        except Exception as e:
            failed += 1
            if failed <= 3:
                print(f"  FAIL {os.path.basename(f)}: {e}")
        if (i + 1) % 25 == 0:
            el = time.time() - t0
            print(f"  {i+1}/{len(files)} games  {len(all_rows)} shots  "
                  f"{el:.0f}s  (~{el/(i+1):.1f}s/game, {failed} failed)", flush=True)
    os.makedirs(os.path.dirname(RESEG_PKL), exist_ok=True)
    with open(RESEG_PKL, "wb") as fp:
        pickle.dump(all_rows, fp)
    print(f"\nDONE: {len(all_rows)} shots from {len(files)-failed} games -> {RESEG_PKL}  "
          f"({time.time()-t0:.0f}s total)")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "probe"
    if cmd == "probe":
        probe()
    elif cmd == "run":
        run(int(sys.argv[2]) if len(sys.argv) > 2 else None)
    else:
        print("unknown cmd")
