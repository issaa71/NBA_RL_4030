"""
resegment_v2.py — ENHANCED re-segmentation from raw SportVU tracking + PBP.

Superset of stepD_resegment.py. Keeps the proven, verified core:
  - shooter = PBP PLAYER1_ID, joined by EVENTNUM (the clean key the processed pickle threw away);
  - shot moment localized by PBP game clock (PCTIMESTRING) + the ball-at-rim signature, release =
    last ball-in-hands frame before arrival;
  - distance to the NEARER basket -> direction-free (immune to the reflection bug).

ADDS the documented-headroom features, all direction-free / reflection-invariant, derived at the
correct release frame (and its neighbour for velocities):
  - shot ANGLE off the straight-on line (0 deg = top-of-key in front of rim, 90 deg = baseline/corner);
  - shooter SPEED at release + speed component TOWARD the basket (catch-and-shoot vs pull-up / fadeaway);
  - defender CONTEST distance (nearest), defenders within 4 / 6 ft;
  - CONTEST ANGLE (angle between shooter->basket and shooter->nearest defender; small = in the shot line);
  - LANE occupancy (min perpendicular distance of any defender to the shooter->basket segment, among
    defenders in the forward half — a "is someone in the driving/shooting lane" signal);
  - nearest-defender CLOSING speed (component of the defender's velocity toward the shooter);
  - re-derived SHOT CLOCK, game-clock seconds remaining, period.

Everything is computed from the nearer basket, so no offensive-direction inference is needed and the
reflection bug cannot occur.

Usage:
  venv/bin/python resegment_v2.py probe        # validate on 1 game (prints feature sanity)
  venv/bin/python resegment_v2.py run [N] [W]  # re-segment N games (default all) with W workers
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
OUT_PKL = os.path.join(REPO, "eval_cache", "reseg_shots_v2.pkl")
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


def nearer_basket(x, y):
    dl = np.hypot(x - LEFT_BASKET[0], y - LEFT_BASKET[1])
    dr = np.hypot(x - RIGHT_BASKET[0], y - RIGHT_BASKET[1])
    return (LEFT_BASKET, dl) if dl <= dr else (RIGHT_BASKET, dr)


def _frame_players(mo):
    """{player_id: (team_id, x, y)} for a moment, plus ball (bx,by,bz)."""
    pl = {}
    ball = None
    for p in mo[5]:
        if len(p) < 5:
            continue
        if p[1] == -1:
            ball = (p[2], p[3], p[4])
        else:
            pl[p[1]] = (p[0], p[2], p[3])
    return pl, ball


def locate_shot(event, shooter, ptime, period):
    """Localize the shot release and extract the rich feature dict (direction-free). Or None."""
    moments = [mo for mo in event.get("moments", [])
               if len(mo) >= 6 and mo[5] and mo[0] == period]
    if not moments:
        return None
    moments.sort(key=lambda mo: mo[1])  # by timestamp ascending = time increasing
    # restrict to a window around the PBP game clock for the arrival search
    cand_idx = [i for i, mo in enumerate(moments) if abs(mo[2] - ptime) <= 4.0]
    if not cand_idx:
        return None

    # shot arrival: ball nearest a rim while at rim height (8-13 ft)
    arr_gc = None; best = None
    for i in cand_idx:
        _, ball = _frame_players(moments[i])
        if ball is None:
            continue
        bx, by, bz = ball
        if not (8 <= bz <= 13):
            continue
        br = min(np.hypot(bx - LEFT_BASKET[0], by - LEFT_BASKET[1]),
                 np.hypot(bx - RIGHT_BASKET[0], by - RIGHT_BASKET[1]))
        if best is None or br < best:
            best = br; arr_gc = moments[i][2]
    if arr_gc is None:
        arr_gc = moments[min(cand_idx, key=lambda i: abs(moments[i][2] - ptime))][2]

    # release: the LAST time the ball was in the shooter's hands (<=3 ft) before the arrival — searching
    # up to 3.0 s back so a long shot's flight (>1.2 s) is not mis-localized to a mid-flight frame near
    # the rim (which gave half-court heaves a tiny, wrong track_dist). Fall back to the closest approach.
    rel_i = None; rel_gc = None; fb_i = None; fb_bsh = None
    for i in cand_idx:
        gc = moments[i][2]
        if not (arr_gc < gc <= arr_gc + 3.0):
            continue
        pl, ball = _frame_players(moments[i])
        if ball is None or shooter not in pl:
            continue
        _, sx, sy = pl[shooter]
        bsh = np.hypot(ball[0] - sx, ball[1] - sy)
        if fb_bsh is None or bsh < fb_bsh:
            fb_bsh = bsh; fb_i = i
        if bsh <= 3.0 and (rel_gc is None or gc < rel_gc):   # in hands; keep the latest (closest to arrival)
            rel_gc = gc; rel_i = i
    if rel_i is None:
        rel_i = fb_i
    if rel_i is None:
        return None

    rel = moments[rel_i]
    pl, ball = _frame_players(rel)
    if shooter not in pl:
        return None
    team, sx, sy = pl[shooter]
    basket, dist = nearer_basket(sx, sy)

    # ---- shot geometry (direction-free) ----
    # vector basket->shooter; "toward court center" component vs lateral component
    toward_center = abs(sx - basket[0])          # how far in front of the baseline (always >=0)
    lateral = abs(sy - basket[1])                # how far off the centre line
    angle_deg = float(np.degrees(np.arctan2(lateral, max(toward_center, 1e-6))))  # 0=straight, 90=corner

    # ---- defenders at release ----
    defs = [(pid, p[1], p[2]) for pid, p in pl.items() if p[0] != team and p[0] != -1]
    if defs:
        dd = [np.hypot(sx - dx, sy - dy) for _, dx, dy in defs]
        j = int(np.argmin(dd))
        contest = float(dd[j])
        ndef4 = int(sum(1 for x in dd if x <= 4.0))
        ndef6 = int(sum(1 for x in dd if x <= 6.0))
        nd_pid, ndx, ndy = defs[j]
        # contest angle: angle between (shooter->basket) and (shooter->nearest defender)
        v_b = np.array([basket[0] - sx, basket[1] - sy]); nb = np.linalg.norm(v_b)
        v_d = np.array([ndx - sx, ndy - sy]); ndn = np.linalg.norm(v_d)
        if nb > 1e-6 and ndn > 1e-6:
            cos = float(np.clip(np.dot(v_b, v_d) / (nb * ndn), -1, 1))
            contest_angle = float(np.degrees(np.arccos(cos)))   # 0 = defender directly toward basket
        else:
            contest_angle = np.nan
        # lane occupancy: min perpendicular distance of any defender to the shooter->basket segment,
        # among defenders projecting into the forward half of that segment (0..nb)
        lane = np.nan
        if nb > 1e-6:
            ub = v_b / nb
            best_perp = None
            for _, dx, dy in defs:
                vp = np.array([dx - sx, dy - sy])
                t = float(np.dot(vp, ub))
                if 0.0 <= t <= nb:                              # between shooter and basket
                    perp = float(np.linalg.norm(vp - t * ub))
                    if best_perp is None or perp < best_perp:
                        best_perp = perp
            lane = best_perp if best_perp is not None else 99.0
    else:
        contest = np.nan; ndef4 = 0; ndef6 = 0; contest_angle = np.nan; lane = np.nan
        nd_pid = None; ndx = ndy = None

    # ---- velocities from the previous frame ----
    shooter_speed = np.nan; speed_to_basket = np.nan; closing_speed = np.nan
    if rel_i > 0:
        prev = moments[rel_i - 1]
        dt = (rel[1] - prev[1]) / 1000.0
        if 0.02 <= dt <= 0.2:
            ppl, _ = _frame_players(prev)
            if shooter in ppl:
                _, psx, psy = ppl[shooter]
                vx, vy = (sx - psx) / dt, (sy - psy) / dt
                shooter_speed = float(np.hypot(vx, vy))
                v_b = np.array([basket[0] - sx, basket[1] - sy]); nb = np.linalg.norm(v_b)
                if nb > 1e-6:
                    speed_to_basket = float((vx * v_b[0] + vy * v_b[1]) / nb)  # signed: + toward rim
            if nd_pid is not None and nd_pid in ppl:
                _, pdx, pdy = ppl[nd_pid]
                dvx, dvy = (ndx - pdx) / dt, (ndy - pdy) / dt
                v_s = np.array([sx - ndx, sy - ndy]); ns = np.linalg.norm(v_s)
                if ns > 1e-6:
                    closing_speed = float((dvx * v_s[0] + dvy * v_s[1]) / ns)  # + = closing on shooter

    return dict(track_dist=float(dist), angle_deg=angle_deg, contest=contest,
                ndef_within4=ndef4, ndef_within6=ndef6, contest_angle=contest_angle,
                lane_dist=float(lane) if lane is not None and not (isinstance(lane, float) and np.isnan(lane)) else np.nan,
                shooter_speed=shooter_speed, speed_to_basket=speed_to_basket, closing_speed=closing_speed,
                shot_clock=float(rel[3]) if rel[3] is not None else np.nan,
                game_clock=float(rel[2]), period=int(rel[0]), rel_x=float(sx), rel_y=float(sy))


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
        row = dict(game=gid, eventnum=evn, shooter=info["shooter"], made=info["made"],
                   pbp_dist=info["dist"], is3=info["is3"])
        row.update(loc)
        out.append(row)
    return out


# ----------------------------------------------------------------- multiprocessing worker
_PBP_IDX = None


def _init_worker():
    global _PBP_IDX
    _PBP_IDX = build_pbp_index()


def _work(filepath):
    try:
        gj = load_game_from_7z(filepath)
        if gj is None:
            return ("fail", filepath, [])
        rows = reseg_game(gj, _PBP_IDX)
        return ("ok", filepath, rows)
    except Exception as e:
        return ("fail", f"{os.path.basename(filepath)}: {e}", [])


def probe():
    from sklearn.metrics import roc_auc_score
    idx = build_pbp_index()
    f = sorted(glob.glob(os.path.join(DATA_DIR, "*.7z")))[0]
    t0 = time.time(); gj = load_game_from_7z(f); rows = reseg_game(gj, idx); dt = time.time() - t0
    print(f"{os.path.basename(f)}: {len(rows)} shots ({dt:.1f}s)")
    arr = lambda k: np.array([r[k] for r in rows], float)
    td, pd_, ang, ct, ca, lane = arr("track_dist"), arr("pbp_dist"), arr("angle_deg"), arr("contest"), arr("contest_angle"), arr("lane_dist")
    spd, stb, clo, made = arr("shooter_speed"), arr("speed_to_basket"), arr("closing_speed"), arr("made")
    ok = ~np.isnan(pd_)
    print(f"  track vs PBP dist: mean|err|={np.abs(td[ok]-pd_[ok]).mean():.2f}ft corr={np.corrcoef(td[ok],pd_[ok])[0,1]:.3f}  >30ft={np.mean(td>30)*100:.1f}%")
    print(f"  angle: median={np.nanmedian(ang):.0f}deg  corner-ish(>50)={np.mean(ang>50)*100:.0f}%")
    print(f"  contest: median={np.nanmedian(ct):.1f}ft  contest_angle median={np.nanmedian(ca):.0f}deg  lane median={np.nanmedian(lane):.1f}ft")
    print(f"  shooter_speed median={np.nanmedian(spd):.1f}ft/s  speed_to_basket median={np.nanmedian(stb):+.1f}  closing median={np.nanmedian(clo):+.1f}")
    print(f"  NaN rates: speed={np.mean(np.isnan(spd))*100:.0f}% closing={np.mean(np.isnan(clo))*100:.0f}% contest_angle={np.mean(np.isnan(ca))*100:.0f}%")
    for nm, v, sign in [("pbp_dist", pd_, -1), ("contest", ct, +1), ("angle", ang, -1), ("contest_angle", ca, +1)]:
        m = ~np.isnan(v)
        try:
            print(f"  AUC({nm}) = {roc_auc_score(made[m], sign*v[m]):.3f}")
        except Exception as e:
            print(f"  AUC({nm}) n/a ({e})")


def run(n=None, workers=8):
    import multiprocessing as mp
    files = sorted(glob.glob(os.path.join(DATA_DIR, "*.7z")))
    if n:
        files = files[:n]
    print(f"re-segmenting {len(files)} games with {workers} workers...", flush=True)
    rows = []; t0 = time.time(); failed = 0; done = 0
    with mp.Pool(workers, initializer=_init_worker) as pool:
        for status, info, r in pool.imap_unordered(_work, files, chunksize=2):
            done += 1
            if status == "ok":
                rows.extend(r)
            else:
                failed += 1
                if failed <= 3:
                    print(f"  FAIL {info}")
            if done % 50 == 0:
                el = time.time() - t0
                print(f"  {done}/{len(files)}  {len(rows)} shots  {el:.0f}s ({el/done:.2f}s/game, {failed} failed)", flush=True)
    os.makedirs(os.path.dirname(OUT_PKL), exist_ok=True)
    with open(OUT_PKL, "wb") as fp:
        pickle.dump(rows, fp)
    td = np.array([r["track_dist"] for r in rows], float)
    far = float(np.mean(td > 30) * 100)
    print(f"\nDONE: {len(rows)} shots, {len(files)-failed} games -> {OUT_PKL} ({time.time()-t0:.0f}s)")
    print(f"VALIDATION GATE >30ft = {far:.2f}%  -> {'PASS (<5%)' if far < 5 else 'FAIL'}")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "probe"
    if cmd == "probe":
        probe()
    elif cmd == "run":
        n = int(sys.argv[2]) if len(sys.argv) > 2 and sys.argv[2] != "-" else None
        w = int(sys.argv[3]) if len(sys.argv) > 3 else 8
        run(n, w)
