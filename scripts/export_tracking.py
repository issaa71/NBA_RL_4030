"""
export_tracking.py
==================
ADDITIVE companion to scripts/export_demo_data.py + export_stream_possessions.py.

The demo possessions in export_demo/possessions.json (40 curated) and
possessions_stream.json (160 stream) ship ONLY sparse decision-point snapshots
(one frame per pass / shot commit). Those look terrible in playback. This script
exports the REAL high-frequency SportVU tracking for EVERY demo possession,
re-derived directly from the raw .7z game logs with the project's OWN
dedup / coordinate / segmentation conventions, so the UI can render smooth motion
AND snap to the exact parity moments.

For each demo possession we:
  1. Re-derive the held-out test possession list EXACTLY as the exporters do
     (same pickle, same split_games, same test_game_ids order) so possession id
     {game_id}_{pi}_{si} resolves to the identical pickle possession (the parity
     ground truth).
  2. Re-run the project's segmentation (02_segment_possessions.py logic) on the
     raw .7z, instrumented to record, for every decision point, the index of the
     RAW (deduped) moment it came from. Per-game possession order is identical to
     the pickle (same event iteration, same convert_raw_event_to_hf_format match),
     so the i-th segmented possession of a game IS test_poss[pi].
  3. HARD-VERIFY: at each recorded decision frame, the transformed raw entity
     positions must match the pickle's stored half-court positions within 0.5 ft
     for >= 9 of 10 players. Possessions failing this are DROPPED (and reported).
  4. Emit downsampled tracking frames (every 2nd deduped moment => 12.5 fps; falls
     back to every 3rd => 8.33 fps only if the byte budget demands) spanning ~1 s
     before the first decision frame to ~1.5 s after the last (to catch the
     shot / pass-outcome flight). Each frame carries wall-time offset, shot clock,
     game clock, all 10 players in the SAME network order + SAME half-court frame
     as the snapshot export, and the REAL ball x/y(/z).
  5. For each recorded decision point, store the index of the nearest tracking
     frame so the UI can snap to parity-exact moments.

Outputs (export_demo/, then copied to the web app's public/data/ with sha256):
    tracking_curated.json   (40 curated possessions)
    tracking_stream.json    (160 stream possessions)
    players_jersey.json     compact id -> jersey number (from raw headers)

------------------------------------------------------------------------------
ADDITIVE-ONLY. Lives under scripts/, writes ONLY into export_demo/ (+ copies to
the nba-rl-sim public/data/ dir). It re-uses app.py / 02_segment_possessions.py
conventions verbatim (dedup by moment timestamp, normalize_to_half_court, the
sample_rate=12 segmentation, the same ball-handler-change decision logic).
Modifies nothing, deletes nothing, commits nothing. The 824 MB pickle loads ONCE.
------------------------------------------------------------------------------

Usage:
    <project>/venv/bin/python scripts/export_tracking.py
"""

import os
import sys
import json
import pickle
import time
import shutil
import hashlib
import tempfile
from collections import defaultdict

import numpy as np

# --- Make the project root importable regardless of cwd ----------------------
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

# -----------------------------------------------------------------------------
# Constants — verbatim from 02_segment_possessions.py / app.py
# -----------------------------------------------------------------------------
COURT_LENGTH = 94.0
COURT_WIDTH = 50.0
HALF_COURT_LENGTH = 47.0
LEFT_BASKET = np.array([5.25, 25.0])
RIGHT_BASKET = np.array([88.75, 25.0])

BALL_HANDLER_RADIUS = 5.0      # feet (02_segment get_ball_handler)
SAMPLE_RATE = 12               # every 12th raw moment (02_segment segmentation)
SEG_TIME_DELTA = SAMPLE_RATE / 25.0

MADE_SHOT = 1
MISSED_SHOT = 2
TURNOVER = 5
MIN_POSSESSION_STEPS = 1

# SportVU native frame rate after timestamp-dedup is ~25 Hz.
NATIVE_FPS = 25.0
# Tracking downsample: every 2nd deduped moment => 12.5 fps (budget fallback: 3rd)
DEFAULT_STRIDE = 2
FALLBACK_STRIDE = 3

PRE_DECISION_S = 1.0           # span: ~1 s before first decision frame
POST_DECISION_S = 1.5          # ~1.5 s after last decision frame

POS_MATCH_TOL = 0.5            # ft — per-player position match tolerance
MIN_PLAYERS_MATCH = 9          # >= 9 of 10 players must match per decision frame
ALIGN_FAIL_THRESHOLD = 0.95    # if < 95% of possessions align, STOP

BUDGET_BYTES = 12 * 1024 * 1024  # total raw <= 12 MB

EXPORT_DIR = os.path.join(PROJECT_ROOT, "export_demo")
DATA_DIR = os.path.expanduser(
    "~/Downloads/NBA-Player-Movements/data/2016.NBA.Raw.SportVU.Game.Logs")
WEB_PUBLIC_DATA = os.path.expanduser("~/Documents/nba-rl-sim/public/data")

PBP_PATH = os.path.join(PROJECT_ROOT, "pbp_2015_16.csv")
FN_TO_GID_PATH = os.path.join(PROJECT_ROOT, "filename_to_gameid.json")
TEST_GIDS_PATH = os.path.join(PROJECT_ROOT, "test_game_ids.json")


# -----------------------------------------------------------------------------
# Coordinate helpers — verbatim from 02_segment_possessions.py / app.py
# -----------------------------------------------------------------------------
def normalize_to_half_court(x, y, attacking_right):
    """Half-court basket-relative transform (basket at 5.25,25). Identical to
    02_segment_possessions.normalize_to_half_court (incl. the clip)."""
    if attacking_right:
        hc_x = COURT_LENGTH - x
        hc_y = COURT_WIDTH - y
    else:
        hc_x = x
        hc_y = y
    hc_x = float(np.clip(hc_x, 0, HALF_COURT_LENGTH))
    hc_y = float(np.clip(hc_y, 0, COURT_WIDTH))
    return hc_x, hc_y


def get_ball_handler(ball_x, ball_y, player_coords, offensive_team_id):
    """Closest offensive player to the ball within BALL_HANDLER_RADIUS.
    Verbatim from 02_segment_possessions.get_ball_handler."""
    ball_pos = np.array([ball_x, ball_y])
    closest_dist = float("inf")
    closest_player_id = None
    for p in player_coords:
        if p["teamid"] != offensive_team_id:
            continue
        d = np.linalg.norm(np.array([p["x"], p["y"]]) - ball_pos)
        if d < closest_dist:
            closest_dist = d
            closest_player_id = p["playerid"]
    if closest_dist <= BALL_HANDLER_RADIUS:
        return closest_player_id
    return None


# -----------------------------------------------------------------------------
# Raw .7z loading — verbatim from app.py / 02_segment_possessions.py
# -----------------------------------------------------------------------------
def load_game_7z(filepath):
    import py7zr
    tmpdir = tempfile.mkdtemp()
    try:
        with py7zr.SevenZipFile(filepath, mode="r") as z:
            z.extractall(path=tmpdir)
        extracted = os.listdir(tmpdir)
        if not extracted:
            return None
        with open(os.path.join(tmpdir, extracted[0]), encoding="utf-8") as fp:
            return json.load(fp)
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


def convert_raw_event_to_hf_format(event, game_id, game_date, pbp_df):
    """Convert a raw JSON event to the HF-compatible dict process_game expects,
    but ALSO keep the raw moment list so we can recover wall time / ball z and
    the full high-frequency span. Returns None if the event can't be PBP-matched
    (identical filter to 02_segment_possessions.convert_raw_event_to_hf_format)."""
    event_id = event.get("eventId")
    if event_id is None:
        return None
    event_row = pbp_df.loc[
        (pbp_df.GAME_ID == int(game_id)) & (pbp_df.EVENTNUM == int(event_id))
    ]
    if len(event_row) != 1:
        return None
    event_type = int(event_row["EVENTMSGTYPE"].item())
    primary_player_id = event_row["PLAYER1_ID"].item()
    primary_team_id = event_row["PLAYER1_TEAM_ID"].item()

    moments = []
    for moment in event.get("moments", []):
        if len(moment) < 6 or len(moment[5]) < 1:
            continue
        player_coords = []
        for i in moment[5][1:]:
            if len(i) >= 5:
                player_coords.append({
                    "teamid": i[0], "playerid": i[1],
                    "x": i[2], "y": i[3], "z": i[4],
                })
        ball = moment[5][0]
        moments.append({
            "quarter": moment[0],
            "wall_ts": moment[1],            # epoch ms timestamp (dedup key)
            "game_clock": moment[2],
            "shot_clock": moment[3],
            "ball_coordinates": {
                "x": ball[2], "y": ball[3],
                "z": ball[4] if len(ball) > 4 else 0.0,
            },
            "player_coordinates": player_coords,
        })

    return {
        "gameid": game_id,
        "gamedate": game_date,
        "event_info": {"id": event_id, "type": event_type},
        "primary_info": {
            "player_id": primary_player_id,
            "team_id": primary_team_id,
        },
        "home": event["home"],
        "visitor": event["visitor"],
        "moments": moments,
    }


def determine_offensive_direction(game_events, home_team_id, visitor_team_id):
    """(team_id, quarter) -> attacking_right, inferred from made-shot ball x.
    Verbatim from 02_segment_possessions.determine_offensive_direction."""
    directions = {}
    for ev in game_events:
        if ev["event_info"]["type"] != MADE_SHOT:
            continue
        moments = ev["moments"]
        if not moments:
            continue
        shooter_team_id = ev["primary_info"]["team_id"]
        if shooter_team_id is None or (isinstance(shooter_team_id, float)
                                       and np.isnan(shooter_team_id)):
            continue
        shooter_team_id = int(shooter_team_id)
        last_moment = moments[-1]
        quarter = last_moment["quarter"]
        ball_x = last_moment["ball_coordinates"]["x"]
        directions[(shooter_team_id, quarter)] = ball_x > HALF_COURT_LENGTH
    return directions


# -----------------------------------------------------------------------------
# Instrumented segmentation: reproduce 02_segment_possessions exactly, but
# carry the index of the RAW moment each decision point came from.
# -----------------------------------------------------------------------------
def segment_event_with_indices(event, offensive_team_id, attacking_right):
    """Re-run extract_possession_from_event's control flow on ONE event and
    return (decision_moment_indices, sampled_moments, event_type) where
    decision_moment_indices[k] is the index (into sampled_moments) of the k-th
    decision point. sampled_moments == event['moments'][::SAMPLE_RATE], the EXACT
    list 02_segment iterates. Returns None if the event yields no possession
    (mirrors the original's None returns)."""
    moments = event["moments"]
    if not moments or len(moments) < 2:
        return None

    sampled_moments = moments[::SAMPLE_RATE]
    decision_indices = []
    prev_ball_handler = None

    for mi, moment in enumerate(sampled_moments):
        player_coords = moment["player_coordinates"]
        if len(player_coords) < 10:
            continue
        ball = moment["ball_coordinates"]
        bh_id = get_ball_handler(
            ball["x"], ball["y"], player_coords, offensive_team_id)
        if bh_id is None:
            continue
        # ball-handler-change == decision point (or first detection)
        if bh_id == prev_ball_handler:
            prev_ball_handler = bh_id
            continue
        prev_ball_handler = bh_id
        # original also requires a ball_handler_raw; with >=10 players and a
        # detected bh_id it is always found, so this is a decision point.
        decision_indices.append(mi)

    if not decision_indices:
        return None
    if len(decision_indices) < MIN_POSSESSION_STEPS:
        return None
    return decision_indices, sampled_moments, event["event_info"]["type"]


def segment_game_with_indices(game_events, home_id, visitor_id):
    """Yield, in pickle order, a seg dict per possession of a game. Order matches
    02_segment_possessions.process_game exactly (same event filter + iteration).

    Each seg dict has:
      decision_indices : list of indices into sampled_moments (the decision pts)
      sampled_moments  : event['moments'][::SAMPLE_RATE] (the strided list the
                         segmentation iterates; used for parity verification)
      dense_moments    : event['moments'] (full ~25 Hz list; used for playback)
      attacking_right, offensive_team_id, event_type
    """
    directions = determine_offensive_direction(game_events, home_id, visitor_id)
    out = []
    for ev in game_events:
        event_type = ev["event_info"]["type"]
        if event_type not in (MADE_SHOT, MISSED_SHOT, TURNOVER):
            continue
        primary_team_id = ev["primary_info"]["team_id"]
        if primary_team_id is None or (isinstance(primary_team_id, float)
                                       and np.isnan(primary_team_id)):
            continue
        offensive_team_id = int(primary_team_id)
        moments = ev["moments"]
        if not moments:
            continue
        quarter = moments[0]["quarter"]
        attacking_right = directions.get((offensive_team_id, quarter), True)
        seg = segment_event_with_indices(ev, offensive_team_id, attacking_right)
        if seg is None:
            continue
        decision_indices, sampled_moments, etype = seg
        out.append({
            "decision_indices": decision_indices,
            "sampled_moments": sampled_moments,
            "dense_moments": moments,
            "attacking_right": attacking_right,
            "offensive_team_id": offensive_team_id,
            "event_type": etype,
        })
    return out


# -----------------------------------------------------------------------------
# Network-order entity transform (matches app.build_state / frame_payload order)
# -----------------------------------------------------------------------------
def transform_moment(moment, attacking_right, offensive_team_id, ref_bh_id):
    """Build a render frame from a raw moment in the env half-court frame, in
    network order: ball-handler first, then teammates (dist-to-BH sorted), then
    defenders (dist-to-BH sorted). Uses ref_bh_id (the possession's ball handler
    at this decision point) when present; otherwise the closest offensive player
    to the ball (so non-decision interpolation frames still order sanely).

    Returns dict: bh {hc_x,hc_y,id}, teammates[], defenders[], ball{x,y,z},
    or None if the moment lacks 10 players."""
    pcs = moment["player_coordinates"]
    if len(pcs) < 10:
        return None
    ball = moment["ball_coordinates"]
    ball_pos = np.array([ball["x"], ball["y"]])

    # Resolve ball handler: prefer ref_bh_id if it is on court this moment.
    bh_pc = None
    if ref_bh_id is not None:
        for p in pcs:
            if p["playerid"] == ref_bh_id:
                bh_pc = p
                break
    if bh_pc is None:
        # closest offensive player to ball
        best_d = float("inf")
        for p in pcs:
            if p["teamid"] != offensive_team_id:
                continue
            d = np.linalg.norm(np.array([p["x"], p["y"]]) - ball_pos)
            if d < best_d:
                best_d = d
                bh_pc = p
    if bh_pc is None:
        return None

    bh_id = bh_pc["playerid"]
    bh_hc = np.array(normalize_to_half_court(bh_pc["x"], bh_pc["y"], attacking_right))

    teammates = []
    defenders = []
    for p in pcs:
        if p["playerid"] == bh_id:
            continue
        hc = np.array(normalize_to_half_court(p["x"], p["y"], attacking_right))
        raw = (float(p["x"]), float(p["y"]))
        if p["teamid"] == offensive_team_id:
            teammates.append((p["playerid"], hc, raw))
        else:
            defenders.append((p["playerid"], hc, raw))

    teammates.sort(key=lambda t: np.linalg.norm(bh_hc - t[1]))
    defenders.sort(key=lambda d: np.linalg.norm(bh_hc - d[1]))

    ball_hc_x, ball_hc_y = normalize_to_half_court(ball["x"], ball["y"], attacking_right)
    return {
        "bh_id": bh_id,
        "bh": [round(float(bh_hc[0]), 2), round(float(bh_hc[1]), 2)],
        "teammates": [[round(float(h[0]), 2), round(float(h[1]), 2)] for _, h, _r in teammates],
        "teammate_ids": [pid for pid, _h, _r in teammates],
        "defenders": [[round(float(h[0]), 2), round(float(h[1]), 2)] for _, h, _r in defenders],
        "defender_ids": [pid for pid, _h, _r in defenders],
        "ball": [round(float(ball_hc_x), 2), round(float(ball_hc_y), 2),
                 round(float(ball.get("z", 0.0)), 2)],
        # RAW full-court coords (NOT folded) in the SAME network order — for the
        # full-court renderer. The reflect+clip of normalize_to_half_court is NOT
        # applied; offense attacks its real basket per attacking_right ((88.75,25)
        # when True, (5.25,25) when False). Ordering still uses the half-court
        # distance-to-BH sort above (reflection-invariant), so frame i / slot j is
        # the SAME physical entity as in the half-court output.
        "bh_raw": [round(float(bh_pc["x"]), 2), round(float(bh_pc["y"]), 2)],
        "teammates_raw": [[round(r[0], 2), round(r[1], 2)] for _, _h, r in teammates],
        "defenders_raw": [[round(r[0], 2), round(r[1], 2)] for _, _h, r in defenders],
        "ball_raw": [round(float(ball["x"]), 2), round(float(ball["y"]), 2),
                     round(float(ball.get("z", 0.0)), 2)],
        "quarter": moment["quarter"],
        "game_clock": moment["game_clock"],
        "shot_clock": moment["shot_clock"],
        "wall_ts": moment["wall_ts"],
    }


# -----------------------------------------------------------------------------
# Per-possession tracking build + hard verification
# -----------------------------------------------------------------------------
def verify_against_pickle(decision_frames_xform, pkl_poss):
    """For each pickle decision point, the transformed raw positions must match
    the pickle's stored half-court positions within POS_MATCH_TOL for
    >= MIN_PLAYERS_MATCH of 10 players. Returns (ok, per_frame_matched_counts).

    pickle stores: ball_handler at distance_to_basket along the long axis (no
    stored BH x/y), defender_positions[5] + teammate_positions[4] (dist-sorted,
    padded). We compare the 4 teammates + 5 defenders + ball-handler-distance:
    that is 10 entities. Padding (25,25)/(47,25) rows in the pickle are skipped
    (they don't correspond to a real player on court)."""
    matched_counts = []
    n_ok_frames = 0
    for xform, dp in zip(decision_frames_xform, pkl_poss):
        if xform is None:
            matched_counts.append(0)
            continue
        matched = 0
        total = 0

        # ball handler: compare distance_to_basket (pickle) vs transform's BH
        # distance to basket (5.25, 25).
        bh_hc = np.array(xform["bh"])
        bh_dist = float(np.linalg.norm(bh_hc - LEFT_BASKET))
        pkl_bh_dist = float(dp.get("distance_to_basket", 0.0))
        total += 1
        if abs(bh_dist - pkl_bh_dist) <= POS_MATCH_TOL:
            matched += 1

        # teammates (dist-sorted both sides). Skip pickle padding rows.
        pkl_tm = dp.get("teammate_positions", [])
        xf_tm = xform["teammates"]
        for i in range(min(len(pkl_tm), len(xf_tm))):
            px, py = pkl_tm[i]
            if (abs(px - 25.0) < 1e-6 and abs(py - 25.0) < 1e-6):
                continue  # padding row
            total += 1
            if np.linalg.norm(np.array([px, py]) - np.array(xf_tm[i])) <= POS_MATCH_TOL:
                matched += 1

        # defenders (dist-sorted both sides). Skip pickle padding rows (47,25).
        pkl_def = dp.get("defender_positions", [])
        xf_def = xform["defenders"]
        for i in range(min(len(pkl_def), len(xf_def))):
            px, py = pkl_def[i]
            if (abs(px - 47.0) < 1e-6 and abs(py - 25.0) < 1e-6):
                continue  # padding row
            total += 1
            if np.linalg.norm(np.array([px, py]) - np.array(xf_def[i])) <= POS_MATCH_TOL:
                matched += 1

        matched_counts.append(matched)
        # require >= MIN_PLAYERS_MATCH matched out of the (up to 10) compared
        if matched >= min(MIN_PLAYERS_MATCH, total):
            n_ok_frames += 1

    ok = (n_ok_frames == len(pkl_poss))
    return ok, matched_counts


def build_tracking_for_possession(seg, pkl_poss, stride):
    """seg = dict from segment_game_with_indices. Build the high-frequency
    tracking span + decision-frame snap indices, after verifying parity at the
    recorded decision frames. Returns (track_dict, ok, matched_counts) or
    (None, False, matched_counts) on verification failure."""
    decision_indices = seg["decision_indices"]
    sampled_moments = seg["sampled_moments"]
    full_moments = seg["dense_moments"]
    attacking_right = seg["attacking_right"]
    off_team = seg["offensive_team_id"]

    # --- transform the EXACT decision moments to verify parity ----------------
    decision_frames_xform = []
    for mi in decision_indices:
        # ball handler id at this decision point (the offensive player closest
        # to the ball — exactly the segmentation's bh detection).
        m = sampled_moments[mi]
        bh_id = get_ball_handler(
            m["ball_coordinates"]["x"], m["ball_coordinates"]["y"],
            m["player_coordinates"], off_team)
        decision_frames_xform.append(
            transform_moment(m, attacking_right, off_team, bh_id))

    ok, matched_counts = verify_against_pickle(decision_frames_xform, pkl_poss)
    if not ok:
        return None, False, matched_counts

    # --- dedup + sort the dense moments by wall timestamp ---------------------
    # PROJECT CONVENTION (app.process_game): SportVU moments overlap across
    # events and repeat, so we dedup by moment timestamp and sort chronologically
    # before building playback. Within one event this is usually a no-op (unique,
    # monotonically increasing ts), but we apply it for faithfulness + safety.
    seen_ts = set()
    dense = []
    for m in full_moments:
        ts = m["wall_ts"]
        if ts in seen_ts:
            continue
        seen_ts.add(ts)
        dense.append(m)
    dense.sort(key=lambda m: m["wall_ts"])  # ascending epoch ms == game order
    n_dense = len(dense)

    # Decision moment k is sampled_moments[mi] == raw moment mi*SAMPLE_RATE; find
    # its timestamp, then locate it in the deduped/sorted dense list by timestamp.
    decision_ts = [sampled_moments[mi]["wall_ts"] for mi in decision_indices]
    ts_to_dense_idx = {m["wall_ts"]: j for j, m in enumerate(dense)}

    # span: ~PRE_DECISION_S before the first decision moment to ~POST_DECISION_S
    # after the last, measured in dense frames (~25 Hz native).
    first_dj = ts_to_dense_idx.get(decision_ts[0], 0)
    last_dj = ts_to_dense_idx.get(decision_ts[-1], n_dense - 1)
    pre_frames = int(round(PRE_DECISION_S * NATIVE_FPS))
    post_frames = int(round(POST_DECISION_S * NATIVE_FPS))
    span_start = max(0, first_dj - pre_frames)
    span_end = min(n_dense - 1, last_dj + post_frames)

    # downsample dense span at `stride` (2 => 12.5 fps, 3 => 8.33 fps), but ALWAYS
    # include the exact decision dense indices so decision_snap_indices land on
    # parity-exact moments (not just the nearest sampled frame).
    decision_dj = sorted(set(
        ts_to_dense_idx.get(t) for t in decision_ts
        if ts_to_dense_idx.get(t) is not None
        and span_start <= ts_to_dense_idx.get(t) <= span_end))
    frame_dense_indices = sorted(set(
        list(range(span_start, span_end + 1, stride)) + [span_end] + decision_dj))

    t0_ts = dense[span_start]["wall_ts"]
    frames = []
    frames_fc = []             # parallel full-court (raw 0-94) frames, index-aligned
    dense_idx_for_frame = []   # dense idx kept per emitted frame (for snap)
    for dj in frame_dense_indices:
        m = dense[dj]
        xf = transform_moment(m, attacking_right, off_team, None)
        if xf is None:
            continue
        # wall-time offset (s) from span start; ts increases over game time.
        dt = (m["wall_ts"] - t0_ts) / 1000.0
        sc = m["shot_clock"]
        frame_common = {
            "t": round(float(dt), 3),
            "sc": (round(float(sc), 1) if sc is not None else None),
            "gc": round(float(m["game_clock"]), 1),
            "q": int(m["quarter"]),
        }
        frames.append({
            **frame_common,
            "players": build_players_array(xf),    # 10 x [x,y] half-court, net order
            "ball": xf["ball"],                    # [x,y,z] half-court
        })
        frames_fc.append({
            **frame_common,
            "players": build_players_array_fc(xf), # 10 x [x,y] RAW full-court
            "ball": xf["ball_raw"],                # raw [x,y,z]
        })
        dense_idx_for_frame.append(dj)

    # --- decision-frame -> nearest tracking-frame snap index ------------------
    snap = []
    for ddj in (ts_to_dense_idx.get(t, 0) for t in decision_ts):
        best_j, best_d = 0, float("inf")
        for j, dj in enumerate(dense_idx_for_frame):
            d = abs(dj - ddj)
            if d < best_d:
                best_d = d
                best_j = j
        snap.append(best_j)

    track = {
        "n_frames": len(frames),
        "fps": round(NATIVE_FPS / stride, 3),
        "attacking_right": bool(attacking_right),
        "decision_snap_indices": snap,    # parity moment -> tracking frame idx
        "frames": frames,
        "frames_fc": frames_fc,           # same frames, RAW full-court coords
    }
    return track, True, matched_counts


def build_players_array(xf):
    """10 players in network order: BH, tm1..4, def1..5; each [x,y] rounded."""
    arr = [xf["bh"]]
    arr.extend(xf["teammates"][:4])
    arr.extend(xf["defenders"][:5])
    # pad defensively (should not trigger: transform requires 10 players)
    while len(arr) < 10:
        arr.append([47.0, 25.0])
    return arr[:10]


def build_players_array_fc(xf):
    """10 players in network order, RAW full-court coords [x,y] (x in [0,94],
    y in [0,50]). Same ordering as build_players_array (the half-court sort)."""
    arr = [xf["bh_raw"]]
    arr.extend(xf["teammates_raw"][:4])
    arr.extend(xf["defenders_raw"][:5])
    # pad defensively (mid-court): should not trigger (transform requires 10)
    while len(arr) < 10:
        arr.append([47.0, 25.0])
    return arr[:10]


# -----------------------------------------------------------------------------
# Jersey numbers from raw headers
# -----------------------------------------------------------------------------
def collect_jerseys(game_json, raw_to_compact, jersey_by_compact):
    """SportVU event headers carry per-player jersey numbers. Fill compact-id ->
    jersey for any compact id we haven't seen yet."""
    events = game_json.get("events", [])
    for ev in events[:5]:
        for side in ("home", "visitor"):
            for p in ev.get(side, {}).get("players", []):
                pid = int(p["playerid"])
                cid = raw_to_compact.get(pid)
                if cid and str(cid) not in jersey_by_compact:
                    jersey = p.get("jersey", "")
                    if jersey not in (None, ""):
                        jersey_by_compact[str(cid)] = str(jersey)


# -----------------------------------------------------------------------------
# sha256 copy helper
# -----------------------------------------------------------------------------
def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def copy_with_verify(src, dst_dir):
    os.makedirs(dst_dir, exist_ok=True)
    dst = os.path.join(dst_dir, os.path.basename(src))
    shutil.copy2(src, dst)
    s1, s2 = sha256_of(src), sha256_of(dst)
    if s1 != s2:
        raise RuntimeError(f"sha256 mismatch copying {src} -> {dst}")
    return dst, s1


# =============================================================================
# Main
# =============================================================================
def main():
    import pandas as pd

    os.makedirs(EXPORT_DIR, exist_ok=True)
    print("=" * 70)
    print("EXPORT TRACKING — nba-rl-sim (real high-frequency SportVU)")
    print("=" * 70)

    # --- demo possession ids --------------------------------------------------
    with open(os.path.join(EXPORT_DIR, "possessions.json")) as f:
        curated = json.load(f)
    with open(os.path.join(EXPORT_DIR, "possessions_stream.json")) as f:
        stream = json.load(f)

    def parse_id(pid):
        g, pi, si = pid.rsplit("_", 2)
        return g, int(pi), int(si)

    curated_ids = [p["id"] for p in curated["possessions"]]
    stream_ids = [p["id"] for p in stream["possessions"]]
    demo_pi = {}            # pi -> (kind, id, game_id, si)
    for p in curated["possessions"]:
        g, pi, si = parse_id(p["id"])
        demo_pi[pi] = ("curated", p["id"], g, si)
    for p in stream["possessions"]:
        g, pi, si = parse_id(p["id"])
        demo_pi[pi] = ("stream", p["id"], g, si)
    print(f"\n[1/6] demo possessions: {len(curated_ids)} curated + "
          f"{len(stream_ids)} stream = {len(demo_pi)} unique pis")

    # --- load pickle ONCE; rebuild test_poss + pid remap exactly --------------
    print("\n[2/6] Loading processed_possessions.pkl (ONCE) + pid remap ...")
    t0 = time.time()
    with open(os.path.join(PROJECT_ROOT, "processed_possessions.pkl"), "rb") as f:
        all_poss = pickle.load(f)
    # pid remap (sorted ids, +1 offset, 0=padding) — byte-identical to exporters
    all_ids = set()
    for poss in all_poss:
        for dp in poss:
            pid = dp.get("ball_handler_player_id", 0)
            if pid:
                all_ids.add(pid)
            for tid in dp.get("teammate_player_ids", []):
                if tid:
                    all_ids.add(tid)
    raw_to_compact = {pid: i + 1 for i, pid in enumerate(sorted(all_ids))}
    raw_to_compact[0] = 0

    games = defaultdict(list)
    for poss in all_poss:
        games[poss[0].get("game_id", "unknown")].append(poss)
    with open(TEST_GIDS_PATH) as f:
        test_gids = json.load(f)
    test_poss = [p for g in test_gids for p in games.get(g, [])]
    print(f"      {len(all_poss)} possessions, test_poss {len(test_poss)}, "
          f"{len(all_ids)} players, {time.time()-t0:.1f}s")

    # group demo pis by game so each .7z loads once
    pis_by_game = defaultdict(list)
    for pi, (kind, pid_str, g, si) in demo_pi.items():
        pis_by_game[g].append(pi)

    with open(FN_TO_GID_PATH) as f:
        fn2gid = json.load(f)
    gid2fn = {v: k for k, v in fn2gid.items()}

    print("\n[3/6] Loading PBP CSV (for event<->possession match) ...")
    pbp_df = pd.read_csv(PBP_PATH)
    print(f"      {len(pbp_df)} pbp rows")

    # --- per game: re-segment raw, match to pickle order, build tracking ------
    print(f"\n[4/6] Re-segmenting {len(pis_by_game)} demo games + "
          f"verifying parity ...")
    results = {}           # pi -> track dict
    drop_reasons = {}      # pi -> reason
    align_matched = {}     # pi -> list of matched counts
    jersey_by_compact = {}

    # We must know, within a game, which segmented possession index corresponds
    # to test_poss[pi]. test_poss is built by iterating test_gids and within each
    # game taking games[g] (pickle order). The segmentation yields possessions in
    # the SAME pickle order. So: build per-game pickle-order list AND the parallel
    # segmentation list; the j-th of each correspond.
    #
    # Map pi -> (game_id, within_game_index): within_game_index is the position of
    # test_poss[pi]'s possession within games[game_id] (pickle order).
    pi_to_local = {}
    # Build, per game, the pickle-order list of (global test_poss idx).
    cursor = 0
    per_game_pickle_order = {}  # game_id -> list of test_poss indices
    for g in test_gids:
        glist = games.get(g, [])
        idxs = list(range(cursor, cursor + len(glist)))
        per_game_pickle_order[g] = idxs
        cursor += len(glist)
    for g, idxs in per_game_pickle_order.items():
        for local, gpi in enumerate(idxs):
            if gpi in demo_pi:
                pi_to_local[gpi] = (g, local)

    games_done = 0
    for g, pis in sorted(pis_by_game.items()):
        fn = gid2fn.get(g)
        fpath = os.path.join(DATA_DIR, fn) if fn else None
        if not fpath or not os.path.exists(fpath):
            for pi in pis:
                drop_reasons[pi] = f"raw .7z not found ({fn})"
            continue
        game_json = load_game_7z(fpath)
        if game_json is None:
            for pi in pis:
                drop_reasons[pi] = "raw .7z failed to load"
            continue
        game_id = game_json.get("gameid", g)
        game_date = game_json.get("gamedate", "unknown")
        collect_jerseys(game_json, raw_to_compact, jersey_by_compact)

        # convert events -> HF format in raw order (mirrors 02_segment loop)
        hf_events = []
        for event in game_json.get("events", []):
            hf = convert_raw_event_to_hf_format(event, game_id, game_date, pbp_df)
            if hf is not None:
                hf_events.append(hf)
        del game_json

        if not hf_events:
            for pi in pis:
                drop_reasons[pi] = "no PBP-matched events in game"
            continue

        home_id = hf_events[0]["home"]["teamid"]
        visitor_id = hf_events[0]["visitor"]["teamid"]
        segs = segment_game_with_indices(hf_events, home_id, visitor_id)

        glist = games.get(g, [])
        if len(segs) != len(glist):
            # Order/count mismatch => cannot trust local indexing. Drop this
            # game's demo pis with a clear reason (must be reported, not shipped).
            for pi in pis:
                drop_reasons[pi] = (
                    f"segment count {len(segs)} != pickle count {len(glist)} "
                    f"(cannot align possession order)")
            games_done += 1
            continue

        for pi in pis:
            g2, local = pi_to_local[pi]
            seg = segs[local]
            pkl_poss = glist[local]
            track, ok, matched = build_tracking_for_possession(
                seg, pkl_poss, DEFAULT_STRIDE)
            align_matched[pi] = matched
            if not ok:
                drop_reasons[pi] = (
                    f"parity verify failed (matched/frame={matched})")
                continue
            results[pi] = track
        games_done += 1
        if games_done % 20 == 0:
            print(f"      {games_done}/{len(pis_by_game)} games "
                  f"({len(results)} aligned, {len(drop_reasons)} dropped)")

    # --- alignment match rate -------------------------------------------------
    n_total = len(demo_pi)
    n_aligned = len(results)
    match_rate = n_aligned / n_total if n_total else 0.0
    print(f"\n[5/6] Alignment: {n_aligned}/{n_total} possessions verified "
          f"({match_rate*100:.1f}%)")
    if drop_reasons:
        print(f"      dropped {len(drop_reasons)}:")
        from collections import Counter
        rc = Counter(v.split("(")[0].strip() for v in drop_reasons.values())
        for reason, c in rc.most_common():
            print(f"        {c:>3}  {reason}")

    if match_rate < ALIGN_FAIL_THRESHOLD:
        print("\n" + "!" * 70)
        print(f"STOP: only {match_rate*100:.1f}% of demo possessions aligned "
              f"(< {ALIGN_FAIL_THRESHOLD*100:.0f}%).")
        print("Refusing to ship garbage. Failure pattern above. No files written.")
        print("!" * 70)
        _report = {
            "ok": False,
            "match_rate": f"{match_rate*100:.1f}%",
            "n_aligned": n_aligned,
            "n_total": n_total,
            "drop_reasons": {str(k): v for k, v in drop_reasons.items()},
        }
        with open("/tmp/export_tracking_report.json", "w") as f:
            json.dump(_report, f, indent=2)
        return _report

    # --- assemble output files, fit budget ------------------------------------
    print("\n[6/6] Writing tracking files + jersey map ...")

    def assemble(kind, id_list, frames_key="frames"):
        out = []
        for pid_str in id_list:
            g, pi, si = parse_id(pid_str)
            if pi not in results:
                continue
            tr = results[pi]
            out.append({
                "id": pid_str,
                "game_id": g,
                "fps": tr["fps"],
                "n_frames": tr["n_frames"],
                "attacking_right": tr["attacking_right"],
                "decision_snap_indices": tr["decision_snap_indices"],
                "frames": tr[frames_key],
            })
        return out

    curated_out = assemble("curated", curated_ids)
    stream_out = assemble("stream", stream_ids)

    def make_payload(kind, poss_list, stride):
        return {
            "note": (
                "Real high-frequency SportVU tracking for the nba-rl-sim demo "
                "possessions, re-derived from the raw .7z logs with the project's "
                "own dedup + half-court basket-relative transform "
                "(02_segment_possessions.normalize_to_half_court) and segmentation. "
                "players[] are 10 entities in NETWORK order [BH, tm1..4, def1..5], "
                "[x,y] in the env half-court frame (x in [0,47], basket at "
                "(5.25,25); y in [0,50]) — same frame as possessions.json snapshots. "
                "ball is [x,y,z] (z for shot-arc rendering). decision_snap_indices "
                "maps each recorded decision point to its nearest tracking frame "
                "(parity-exact snap). t is wall-time offset (s) from span start; "
                "span runs ~1s before the first decision frame to ~1.5s after the "
                "last to catch the shot/pass outcome flight."),
            "fps": round(NATIVE_FPS / stride, 3),
            "frame_player_order": ["ball_handler", "teammate_1", "teammate_2",
                                   "teammate_3", "teammate_4", "defender_1",
                                   "defender_2", "defender_3", "defender_4",
                                   "defender_5"],
            "ball_format": "[x, y, z]",
            "court_frame": "half-court basket-relative; x in [0,47] basket (5.25,25); y in [0,50]",
            "category": kind,
            "n_possessions": len(poss_list),
            "possessions": poss_list,
        }

    def make_payload_fc(kind, poss_list, fps):
        return {
            "note": (
                "Real high-frequency SportVU tracking for the nba-rl-sim demo "
                "possessions, re-derived from the raw .7z logs — FULL-COURT RAW "
                "coordinates (the reflect+clip of normalize_to_half_court is NOT "
                "applied). players[] are 10 entities in NETWORK order "
                "[BH, tm1..4, def1..5], [x,y] in RAW SportVU feet (x in [0,94], "
                "baskets at (5.25,25) LEFT and (88.75,25) RIGHT; y in [0,50]). "
                "Offense attacks per attacking_right (True => the RIGHT basket at "
                "x=88.75). ball is [x,y,z] (z for shot-arc rendering). Frame order, "
                "count, t/sc/gc/q and decision_snap_indices are IDENTICAL to "
                "tracking_*.json (same possessions, same frames) — ONLY the "
                "coordinate frame differs (raw full-court vs half-court folded). The "
                "agent's features are derived on the client by folding these raw "
                "coords back to the basket-right half-court frame; in the frontcourt "
                "that fold is clip-free and reproduces the half-court export exactly."),
            "fps": fps,
            "frame_player_order": ["ball_handler", "teammate_1", "teammate_2",
                                   "teammate_3", "teammate_4", "defender_1",
                                   "defender_2", "defender_3", "defender_4",
                                   "defender_5"],
            "ball_format": "[x, y, z]",
            "court_frame": ("full court raw SportVU; x in [0,94] baskets (5.25,25) "
                            "& (88.75,25); y in [0,50]; orientation per attacking_right"),
            "category": kind,
            "n_possessions": len(poss_list),
            "possessions": poss_list,
        }

    cur_path = os.path.join(EXPORT_DIR, "tracking_curated.json")
    str_path = os.path.join(EXPORT_DIR, "tracking_stream.json")
    with open(cur_path, "w") as f:
        json.dump(make_payload("curated", curated_out, DEFAULT_STRIDE), f)
    with open(str_path, "w") as f:
        json.dump(make_payload("stream", stream_out, DEFAULT_STRIDE), f)

    total = os.path.getsize(cur_path) + os.path.getsize(str_path)
    chosen_fps = round(NATIVE_FPS / DEFAULT_STRIDE, 3)
    if total > BUDGET_BYTES:
        print(f"      over budget ({total/1024/1024:.2f} MB > "
              f"{BUDGET_BYTES/1024/1024:.0f} MB) -> rebuild at "
              f"{round(NATIVE_FPS/FALLBACK_STRIDE,2)} fps")
        # rebuild all tracking at fallback stride
        results2 = {}
        for pi in results:
            g, local = pi_to_local[pi]
            # we no longer have segs in memory; rebuild is per-game heavy, so
            # instead re-resample the already-stored dense frames is not possible
            # (we kept only emitted frames). Cleanest: re-run with fallback stride.
            pass
        # Re-run the per-game build at fallback stride.
        results = _rebuild_all(
            pis_by_game, gid2fn, pbp_df, games, per_game_pickle_order,
            pi_to_local, demo_pi, FALLBACK_STRIDE)
        curated_out = assemble("curated", curated_ids)
        stream_out = assemble("stream", stream_ids)
        with open(cur_path, "w") as f:
            json.dump(make_payload("curated", curated_out, FALLBACK_STRIDE), f)
        with open(str_path, "w") as f:
            json.dump(make_payload("stream", stream_out, FALLBACK_STRIDE), f)
        total = os.path.getsize(cur_path) + os.path.getsize(str_path)
        chosen_fps = round(NATIVE_FPS / FALLBACK_STRIDE, 3)

    # --- full-court tracking files (raw 0-94 coords; the web renders these) ----
    # Built from the SAME results at the SAME (possibly fallback) stride, so they
    # are frame-for-frame aligned with the half-court files above.
    cur_fc_path = os.path.join(EXPORT_DIR, "tracking_curated_fullcourt.json")
    str_fc_path = os.path.join(EXPORT_DIR, "tracking_stream_fullcourt.json")
    curated_fc = assemble("curated", curated_ids, "frames_fc")
    stream_fc = assemble("stream", stream_ids, "frames_fc")
    with open(cur_fc_path, "w") as f:
        json.dump(make_payload_fc("curated", curated_fc, chosen_fps), f)
    with open(str_fc_path, "w") as f:
        json.dump(make_payload_fc("stream", stream_fc, chosen_fps), f)
    cur_fc_sz = os.path.getsize(cur_fc_path)
    str_fc_sz = os.path.getsize(str_fc_path)

    # --- jersey map -----------------------------------------------------------
    jersey_path = os.path.join(EXPORT_DIR, "players_jersey.json")
    with open(jersey_path, "w") as f:
        json.dump({
            "note": ("compact player id -> jersey number, scraped from the raw "
                     "SportVU .7z event headers (home/visitor players)."),
            "n": len(jersey_by_compact),
            "jersey_by_compact_id": jersey_by_compact,
        }, f)

    # --- copy to web public/data with sha256 ----------------------------------
    copied = []
    shas = {}
    for src in (cur_path, str_path, cur_fc_path, str_fc_path, jersey_path):
        dst, sha = copy_with_verify(src, WEB_PUBLIC_DATA)
        copied.append(dst)
        shas[os.path.basename(src)] = sha

    cur_sz = os.path.getsize(cur_path)
    str_sz = os.path.getsize(str_path)
    jer_sz = os.path.getsize(jersey_path)

    print("\n" + "=" * 70)
    print("DONE")
    print("=" * 70)
    print(f"  alignment match rate : {match_rate*100:.1f}% "
          f"({n_aligned}/{n_total})")
    print(f"  fps chosen           : {chosen_fps}")
    print(f"  tracking_curated.json: {cur_sz:,} B  ({len(curated_out)} poss)")
    print(f"  tracking_stream.json : {str_sz:,} B  ({len(stream_out)} poss)")
    print(f"  ..._curated_fullcourt: {cur_fc_sz:,} B  ({len(curated_fc)} poss)")
    print(f"  ..._stream_fullcourt : {str_fc_sz:,} B  ({len(stream_fc)} poss)")
    print(f"  players_jersey.json  : {jer_sz:,} B  ({len(jersey_by_compact)} jerseys)")
    print(f"  total tracking bytes : {total:,} ({total/1024/1024:.2f} MB) "
          f"<= {BUDGET_BYTES/1024/1024:.0f} MB budget: "
          f"{'OK' if total <= BUDGET_BYTES else 'OVER'}")
    print(f"  dropped              : {len(drop_reasons)}")
    print(f"  copied to            : {WEB_PUBLIC_DATA}")
    for k, v in shas.items():
        print(f"    {k}: sha256 {v[:16]}...")
    print("=" * 70)

    report = {
        "ok": True,
        "match_rate": f"{match_rate*100:.1f}%",
        "fps": chosen_fps,
        "sizes": (f"curated={cur_sz}B stream={str_sz}B "
                  f"jersey={jer_sz}B total={total}B ({total/1024/1024:.2f}MB)"),
        "n_curated": len(curated_out),
        "n_stream": len(stream_out),
        "dropped": {str(k): {"id": demo_pi[k][1], "reason": v}
                    for k, v in drop_reasons.items()},
        "files": copied + [cur_path, str_path, jersey_path],
        "sha256": shas,
    }
    with open("/tmp/export_tracking_report.json", "w") as f:
        json.dump(report, f, indent=2)
    return report


def _rebuild_all(pis_by_game, gid2fn, pbp_df, games, per_game_pickle_order,
                 pi_to_local, demo_pi, stride):
    """Re-run the per-game tracking build at a different stride (budget fallback)."""
    results = {}
    for g, pis in sorted(pis_by_game.items()):
        fn = gid2fn.get(g)
        fpath = os.path.join(DATA_DIR, fn) if fn else None
        if not fpath or not os.path.exists(fpath):
            continue
        game_json = load_game_7z(fpath)
        if game_json is None:
            continue
        game_id = game_json.get("gameid", g)
        game_date = game_json.get("gamedate", "unknown")
        hf_events = []
        for event in game_json.get("events", []):
            hf = convert_raw_event_to_hf_format(event, game_id, game_date, pbp_df)
            if hf is not None:
                hf_events.append(hf)
        del game_json
        if not hf_events:
            continue
        home_id = hf_events[0]["home"]["teamid"]
        visitor_id = hf_events[0]["visitor"]["teamid"]
        segs = segment_game_with_indices(hf_events, home_id, visitor_id)
        glist = games.get(g, [])
        if len(segs) != len(glist):
            continue
        for pi in pis:
            if pi not in pi_to_local:
                continue
            g2, local = pi_to_local[pi]
            seg = segs[local]
            pkl_poss = glist[local]
            track, ok, _ = build_tracking_for_possession(seg, pkl_poss, stride)
            if ok:
                results[pi] = track
    return results


if __name__ == "__main__":
    main()
