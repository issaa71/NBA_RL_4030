"""
stepD_resegment.py — REAL re-segmentation from raw SportVU tracking + PBP.

Extracts, per shot, the tracking features the PBP text lacks (defender contest at release, shot clock),
with CORRECT attribution:
  - shooter = PBP PLAYER1_ID (not the 2 Hz ball-handler), joined by EVENTNUM;
  - shot moment localized by PBP game clock (PCTIMESTRING) + the ball-at-rim signature (ball reaches
    rim height ~10 ft near a hoop), then the release frame = last ball-in-hands frame before arrival;
  - distance measured to the NEARER basket (direction-free; immune to the reflection bug).

Validated on one game: re-derived distance vs PBP distance mean|err| 3.4 ft (corr 0.80); contest
median 3.7 ft (realistic). Caches a per-shot table for stepD_model.py.

Usage:
  venv/bin/python stepD_resegment.py probe       # validate on 1 game
  venv/bin/python stepD_resegment.py run [N]     # re-segment N games (default all), cache table
"""
import os, sys, re, csv, json, glob, pickle, time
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


def _to_sec(t):
    try:
        m, s = t.split(":")
        return int(m) * 60 + int(s)
    except Exception:
        return None


def build_pbp_index():
    """{(game_int, eventnum): dict(dist, made, is3, shooter, ptime_sec, period)}."""
    idx = {}
    with open(PBP, newline="") as f:
        for row in csv.DictReader(f):
            if row.get("EVENTMSGTYPE") not in ("1", "2"):
                continue
            try:
                g = int(row["GAME_ID"]); evn = int(row["EVENTNUM"])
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
                sh = int(float(row.get("PLAYER1_ID") or 0))
            except Exception:
                sh = 0
            idx[(g, evn)] = dict(dist=d, made=1 if row["EVENTMSGTYPE"] == "1" else 0,
                                 is3=1 if "3PT" in desc else 0, shooter=sh,
                                 ptime=_to_sec(row.get("PCTIMESTRING", "")),
                                 period=int(row.get("PERIOD", 0) or 0))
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


def nearer_dist(x, y):
    return float(min(np.hypot(x - LEFT_BASKET[0], y - LEFT_BASKET[1]),
                     np.hypot(x - RIGHT_BASKET[0], y - RIGHT_BASKET[1])))


def locate_shot(event, shooter, ptime, period):
    """Localize the shot release. Returns dict(shooter_xy, defs, shot_clock) or None."""
    cand = [mo for mo in event.get("moments", [])
            if len(mo) >= 6 and mo[5] and mo[0] == period and abs(mo[2] - ptime) <= 4.0]
    if not cand:
        return None
    # shot arrival: ball nearest a rim while at rim height (8-13 ft)
    arr_gc = None; best = None
    for mo in cand:
        b = mo[5][0]
        if len(b) < 5:
            continue
        bx, by, bz = b[2], b[3], b[4]
        if not (8 <= bz <= 13):
            continue
        br = min(np.hypot(bx - LEFT_BASKET[0], by - LEFT_BASKET[1]),
                 np.hypot(bx - RIGHT_BASKET[0], by - RIGHT_BASKET[1]))
        if best is None or br < best:
            best = br; arr_gc = mo[2]
    if arr_gc is None:
        arr_gc = min(cand, key=lambda mo: abs(mo[2] - ptime))[2]
    # release: in the 1.2 s before arrival (higher game clock), the frame where ball is closest
    # to the shooter (ball last in hands)
    rel = None
    for mo in cand:
        if not (arr_gc < mo[2] <= arr_gc + 1.2):
            continue
        shp = None; team = None
        for p in mo[5][1:]:
            if len(p) >= 5 and p[1] == shooter:
                shp = (p[2], p[3]); team = p[0]
        if shp is None:
            continue
        b = mo[5][0]
        bsh = np.hypot(b[2] - shp[0], b[3] - shp[1]) if len(b) >= 4 else 99.0
        if rel is None or bsh < rel[0]:
            defs = [(p[2], p[3]) for p in mo[5][1:] if len(p) >= 5 and p[0] != team and p[0] != -1]
            rel = (bsh, shp, defs, mo[3] if len(mo) > 3 else np.nan)
    if rel is None:
        return None
    _, shp, defs, sc = rel
    return dict(shooter_xy=shp, defs=defs, shot_clock=float(sc) if sc is not None else np.nan)


def reseg_game(game_json, pbp_idx):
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
        info = pbp_idx.get((gint, evn))
        if info is None or info["ptime"] is None:
            continue
        loc = locate_shot(event, info["shooter"], info["ptime"], info["period"])
        if loc is None:
            continue
        sx, sy = loc["shooter_xy"]
        defs = loc["defs"]
        if defs:
            dd = [np.hypot(sx - dx, sy - dy) for dx, dy in defs]
            contest = float(min(dd))
            ndef4 = int(sum(1 for x in dd if x <= 4.0))
        else:
            contest = np.nan; ndef4 = 0
        out.append(dict(game=gid, eventnum=evn, shooter=info["shooter"], made=info["made"],
                        pbp_dist=info["dist"], track_dist=nearer_dist(sx, sy), is3=info["is3"],
                        contest=contest, ndef_within4=ndef4, shot_clock=loc["shot_clock"]))
    return out


def probe():
    from sklearn.metrics import roc_auc_score
    idx = build_pbp_index()
    f = sorted(glob.glob(os.path.join(DATA_DIR, "*.7z")))[0]
    t0 = time.time(); gj = load_game_from_7z(f); rows = reseg_game(gj, idx); dt = time.time() - t0
    print(f"{os.path.basename(f)}: {len(rows)} shots ({dt:.1f}s)")
    td = np.array([r["track_dist"] for r in rows]); pd_ = np.array([r["pbp_dist"] for r in rows])
    ct = np.array([r["contest"] for r in rows]); made = np.array([r["made"] for r in rows])
    ok = ~np.isnan(pd_)
    print(f"  track vs PBP dist: mean|err|={np.abs(td[ok]-pd_[ok]).mean():.1f}ft corr={np.corrcoef(td[ok],pd_[ok])[0,1]:.3f}")
    print(f"  contest mean={np.nanmean(ct):.1f}ft median={np.nanmedian(ct):.1f}ft")
    print(f"  AUC(contest vs made)={roc_auc_score(made[~np.isnan(ct)], ct[~np.isnan(ct)]):.3f} "
          f"AUC(pbp_dist)={roc_auc_score(made[ok], -pd_[ok]):.3f}")


def run(n=None):
    idx = build_pbp_index()
    files = sorted(glob.glob(os.path.join(DATA_DIR, "*.7z")))
    if n:
        files = files[:n]
    print(f"re-segmenting {len(files)} games...", flush=True)
    rows = []; t0 = time.time(); failed = 0
    for i, f in enumerate(files):
        try:
            gj = load_game_from_7z(f)
            if gj is None:
                failed += 1; continue
            rows.extend(reseg_game(gj, idx)); del gj
        except Exception as e:
            failed += 1
            if failed <= 3:
                print(f"  FAIL {os.path.basename(f)}: {e}")
        if (i + 1) % 50 == 0:
            el = time.time() - t0
            print(f"  {i+1}/{len(files)}  {len(rows)} shots  {el:.0f}s ({el/(i+1):.2f}s/game, {failed} failed)", flush=True)
    os.makedirs(os.path.dirname(RESEG_PKL), exist_ok=True)
    with open(RESEG_PKL, "wb") as fp:
        pickle.dump(rows, fp)
    print(f"\nDONE: {len(rows)} shots, {len(files)-failed} games -> {RESEG_PKL} ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "probe"
    if cmd == "probe":
        probe()
    elif cmd == "run":
        run(int(sys.argv[2]) if len(sys.argv) > 2 else None)
