"""
shot_features.py — the canonical release-frame feature formulas (shared, single source of truth).

These are byte-for-byte the same computations resegment_v2.locate_shot() used to build the training data
(reseg_shots_v2.pkl), factored out so the autonomous tracking-only pipeline (autonomous_detect.py) scores
shots with IDENTICAL feature math — no train/serve skew. Direction-free (nearer basket), reflection-immune.
"""
import numpy as np

LEFT_BASKET = np.array([5.25, 25.0])
RIGHT_BASKET = np.array([88.75, 25.0])


def nearer_basket(x, y):
    dl = np.hypot(x - LEFT_BASKET[0], y - LEFT_BASKET[1])
    dr = np.hypot(x - RIGHT_BASKET[0], y - RIGHT_BASKET[1])
    return (LEFT_BASKET, dl) if dl <= dr else (RIGHT_BASKET, dr)


def frame_players(mo):
    """{player_id: (team_id, x, y)} for a moment, plus ball (bx,by,bz). Mirrors resegment_v2."""
    pl = {}; ball = None
    for p in mo[5]:
        if len(p) < 5:
            continue
        if p[1] == -1:
            ball = (p[2], p[3], p[4])
        else:
            pl[p[1]] = (p[0], p[2], p[3])
    return pl, ball


def release_features(pl, prev_pl, dt, shooter, period, gameclock, shotclock):
    """Compute the release-frame feature dict for `shooter` from the release moment's players `pl`
    ({pid:(team,x,y)}), the previous moment's players `prev_pl` (or None) and timestep `dt` (s).
    Returns the same keys resegment_v2 stored, or None if the shooter is absent."""
    if shooter not in pl:
        return None
    team, sx, sy = pl[shooter]
    basket, dist = nearer_basket(sx, sy)

    # geometry (direction-free)
    toward_center = abs(sx - basket[0]); lateral = abs(sy - basket[1])
    angle_deg = float(np.degrees(np.arctan2(lateral, max(toward_center, 1e-6))))

    # defenders = opponents
    defs = [(pid, p[1], p[2]) for pid, p in pl.items() if p[0] != team and p[0] != -1]
    if defs:
        dd = [np.hypot(sx - dx, sy - dy) for _, dx, dy in defs]
        j = int(np.argmin(dd))
        contest = float(dd[j]); ndef4 = int(sum(1 for x in dd if x <= 4.0))
        ndef6 = int(sum(1 for x in dd if x <= 6.0))
        nd_pid, ndx, ndy = defs[j]
        v_b = np.array([basket[0] - sx, basket[1] - sy]); nb = np.linalg.norm(v_b)
        v_d = np.array([ndx - sx, ndy - sy]); ndn = np.linalg.norm(v_d)
        if nb > 1e-6 and ndn > 1e-6:
            cos = float(np.clip(np.dot(v_b, v_d) / (nb * ndn), -1, 1))
            contest_angle = float(np.degrees(np.arccos(cos)))
        else:
            contest_angle = np.nan
        lane = np.nan
        if nb > 1e-6:
            ub = v_b / nb; best_perp = None
            for _, dx, dy in defs:
                vp = np.array([dx - sx, dy - sy]); t = float(np.dot(vp, ub))
                if 0.0 <= t <= nb:
                    perp = float(np.linalg.norm(vp - t * ub))
                    if best_perp is None or perp < best_perp:
                        best_perp = perp
            lane = best_perp if best_perp is not None else 99.0
    else:
        contest = np.nan; ndef4 = 0; ndef6 = 0; contest_angle = np.nan; lane = np.nan
        nd_pid = None; ndx = ndy = None

    # velocities from the previous frame
    shooter_speed = np.nan; speed_to_basket = np.nan; closing_speed = np.nan
    if prev_pl is not None and dt is not None and 0.02 <= dt <= 0.2:
        if shooter in prev_pl:
            _, psx, psy = prev_pl[shooter]
            vx, vy = (sx - psx) / dt, (sy - psy) / dt
            shooter_speed = float(np.hypot(vx, vy))
            v_b = np.array([basket[0] - sx, basket[1] - sy]); nb = np.linalg.norm(v_b)
            if nb > 1e-6:
                speed_to_basket = float((vx * v_b[0] + vy * v_b[1]) / nb)
        if nd_pid is not None and nd_pid in prev_pl:
            _, pdx, pdy = prev_pl[nd_pid]
            dvx, dvy = (ndx - pdx) / dt, (ndy - pdy) / dt
            v_s = np.array([sx - ndx, sy - ndy]); ns = np.linalg.norm(v_s)
            if ns > 1e-6:
                closing_speed = float((dvx * v_s[0] + dvy * v_s[1]) / ns)

    lane_out = float(lane) if not (isinstance(lane, float) and np.isnan(lane)) else np.nan
    return dict(track_dist=float(dist), angle_deg=angle_deg, contest=contest,
                ndef_within4=ndef4, ndef_within6=ndef6, contest_angle=contest_angle,
                lane_dist=lane_out, shooter_speed=shooter_speed, speed_to_basket=speed_to_basket,
                closing_speed=closing_speed,
                shot_clock=float(shotclock) if shotclock is not None else np.nan,
                game_clock=float(gameclock), period=int(period), rel_x=float(sx), rel_y=float(sy))
