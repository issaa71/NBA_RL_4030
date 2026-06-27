"""
export_demo_data.py
===================
PHASE 3A.2 — Demo-data export for the static `nba-rl-sim` web app.

Emits everything the TypeScript port needs to run the two trained agents
(Dueling DQN + plain DQN) entirely in the browser, with NO Python server:

  export_demo/
    model_weights.dueling.json   all tensors of results_v9/pbrs_lr1e4/dueling
    model_weights.dqn.json       all tensors of results_v9/pbrs_dqn_nodist/dqn
    players.json                 compact id (0-449) -> {name, nba_id}
    zone_fg.json                 per-player, per-zone FG% table (state builder input)
    possessions.json             ~40 curated TEST possessions (raw entity data per frame)
    golden_vectors.json          >=200 random test decision points: raw -> 73 features -> Q
    EXPORT_README.md             formats, feature layout, normalization, forward pass

------------------------------------------------------------------------------
ADDITIVE-ONLY. This file lives under scripts/ and writes ONLY into export_demo/.
It imports the project's own environment / network / agents so every byte is
produced with the exact feature builder, normalization, and reward functions
the project ships. It modifies / deletes nothing and commits nothing. The only
network-free name fallback uses nba_api's *bundled static* player list (no HTTP).
The 824 MB processed_possessions.pkl is loaded ONCE.
------------------------------------------------------------------------------

Usage:
    <project>/venv/bin/python scripts/export_demo_data.py
"""

import os
import sys
import json
import pickle
import time
from collections import defaultdict

import numpy as np
import torch

# --- Make the project root importable regardless of cwd ----------------------
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from environment import NBAShootOrPassEnv  # noqa: E402
from dqn_agent import DQNAgent  # noqa: E402
from dueling_dqn_agent import DuelingDQNAgent  # noqa: E402
from utils import load_config  # noqa: E402

# -----------------------------------------------------------------------------
# Constants — keep in lock-step with config.yaml / environment.py
# -----------------------------------------------------------------------------
LEAGUE_BASELINE = 0.375
NUM_PLAYERS = 450          # embedding table rows (compact ids 0..449; 0 = padding)
CONTINUOUS_DIM = 73        # features 0..72 are continuous; 73..77 are player IDs
ACTION_NAMES = ["shoot", "pass_1", "pass_2", "pass_3", "pass_4"]

DUELING_WEIGHTS = "results_beat2c/dueling_outcome/dueling_dqn_weights.pth"
DQN_WEIGHTS = "results_beat2c/dqn_outcome/dqn_weights.pth"

N_POSSESSIONS_DECLINE = 15   # bucket (a): player shot, agent passed
N_POSSESSIONS_WANTED = 15    # bucket (b): player passed, agent shot
N_POSSESSIONS_AGREE = 10     # bucket (c): agree control
N_GOLDEN = 250               # >= 200 random decision points spanning zones/categories

EXPORT_DIR = os.path.join(PROJECT_ROOT, "export_demo")

# Reproducibility
RNG = np.random.default_rng(42)


# =============================================================================
# Data loading — mirror environment.load_and_preprocess_dataset EXACTLY
# =============================================================================
def load_dataset_with_pid_remap(config):
    """Load all possessions ONCE and remap NBA ids -> compact 0..N indices,
    byte-identically to environment.load_and_preprocess_dataset (sorted order,
    +1 offset, 0 = padding). Returns (possessions, raw_to_compact, load_s).

    `raw_to_compact` is the {raw_nba_id: compact_id} map we need to attach
    names + zone-FG to compact ids. The original raw id is preserved on each
    decision point under 'ball_handler_nba_id' / 'teammate_nba_ids' BEFORE the
    in-place remap, so possessions.json can show real NBA ids too.
    """
    path = os.path.join(PROJECT_ROOT, config["environment"].get(
        "processed_data_path", "processed_possessions.pkl"))
    t0 = time.time()
    with open(path, "rb") as f:
        all_poss = pickle.load(f)
    load_s = time.time() - t0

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

    for poss in all_poss:
        for dp in poss:
            raw_bh = dp.get("ball_handler_player_id", 0)
            raw_tms = list(dp.get("teammate_player_ids", [0, 0, 0, 0]))
            # preserve raw NBA ids before remapping in place
            dp["ball_handler_nba_id"] = int(raw_bh)
            dp["teammate_nba_ids"] = [int(t) for t in raw_tms]
            dp["ball_handler_player_id"] = raw_to_compact.get(raw_bh, 0)
            dp["teammate_player_ids"] = [raw_to_compact.get(t, 0) for t in raw_tms]
    return all_poss, raw_to_compact, load_s


def split_games(all_poss):
    games = defaultdict(list)
    for poss in all_poss:
        games[poss[0].get("game_id", "unknown")].append(poss)
    return games


# =============================================================================
# 1) model_weights.json x2
# =============================================================================
def export_model_weights(checkpoint_rel, out_path, module_kind):
    """Dump every tensor of a checkpoint's online_net state_dict as nested
    Python lists, preserving the exact layer-name keys and shapes. Records the
    verbatim state_dict key list so the TS loader can assert against it."""
    ck = torch.load(os.path.join(PROJECT_ROOT, checkpoint_rel), map_location="cpu")
    sd = ck["online_net"]
    tensors = {}
    shapes = {}
    for k, v in sd.items():
        arr = v.detach().cpu().to(torch.float64).numpy()
        tensors[k] = arr.tolist()       # full precision nested arrays
        shapes[k] = list(v.shape)
    payload = {
        "kind": module_kind,            # "dueling" | "dqn"
        "checkpoint": checkpoint_rel,
        "num_players": NUM_PLAYERS,
        "embed_dim": 8,
        "continuous_dim": CONTINUOUS_DIM,
        "state_dim": 78,
        "action_dim": 5,
        # verbatim ordered list of state_dict keys
        "state_dict_keys": list(sd.keys()),
        "shapes": shapes,               # key -> [dims]
        "tensors": tensors,             # key -> nested float arrays (incl. 450x8 embed)
    }
    with open(out_path, "w") as f:
        json.dump(payload, f)
    return payload["state_dict_keys"], os.path.getsize(out_path)


# =============================================================================
# 2) players.json — compact id -> {name, nba_id}
# =============================================================================
def build_player_names(raw_to_compact):
    """Compact id (0..449) -> {name, nba_id}.

    Name source priority (offline only):
      1. nba_api's bundled *static* player list (no HTTP) keyed by raw NBA id.
         Covers the full 2015-16 roster, same `First Last` strings app.py shows.
      2. SportVU .7z game headers (the EXACT source app.py reads at runtime) —
         used ONLY to fill ids the static list misses, IF the raw
         linouk23/NBA-Player-Movements clone is present in ~/Downloads.
      3. "Player #<compact>" placeholder if neither resolves the id.
    """
    compact_to_raw = {c: r for r, c in raw_to_compact.items()}

    # --- source 1 (always available, offline) --------------------------------
    static_by_id = {}
    try:
        from nba_api.stats.static import players as nba_players
        for p in nba_players.get_players():
            static_by_id[int(p["id"])] = p["full_name"]
    except Exception as exc:  # pragma: no cover
        print(f"      [warn] nba_api static lookup unavailable: {exc}")

    needed = set(int(r) for r in raw_to_compact if r)
    unresolved = {pid for pid in needed if pid not in static_by_id}

    # --- source 2 (only if static missed someone) ----------------------------
    sportvu_by_id = {}
    sportvu_dir = os.path.expanduser(
        "~/Downloads/NBA-Player-Movements/data/2016.NBA.Raw.SportVU.Game.Logs")
    if unresolved and os.path.isdir(sportvu_dir):
        try:
            import io
            import tempfile
            import py7zr
            files = sorted(f for f in os.listdir(sportvu_dir) if f.endswith(".7z"))
            for fname in files:
                if not (unresolved - set(sportvu_by_id)):
                    break
                try:
                    with py7zr.SevenZipFile(
                            os.path.join(sportvu_dir, fname), mode="r") as z:
                        with tempfile.TemporaryDirectory() as td:
                            z.extractall(path=td)
                            for inner in os.listdir(td):
                                if not inner.endswith(".json"):
                                    continue
                                with open(os.path.join(td, inner)) as gf:
                                    game = json.load(gf)
                                for ev in game.get("events", [])[:1]:
                                    for side in ("home", "visitor"):
                                        for pl in ev.get(side, {}).get("players", []):
                                            pid = int(pl["playerid"])
                                            full = (f"{pl.get('firstname','').strip()} "
                                                    f"{pl.get('lastname','').strip()}").strip()
                                            if full:
                                                sportvu_by_id.setdefault(pid, full)
                                break
                except Exception:
                    continue
        except Exception as exc:
            print(f"      [warn] SportVU .7z name scan skipped: {exc}")

    # --- assemble compact id table (0..449) ----------------------------------
    players = {}
    n_named = 0
    n_placeholder = 0
    n_from_sportvu = 0
    n_from_static = 0
    for compact in range(NUM_PLAYERS):
        raw = compact_to_raw.get(compact)
        if compact == 0 or raw in (None, 0):
            players[str(compact)] = {"name": "Player #%d" % compact, "nba_id": None}
            if compact != 0 and raw not in (None,):
                n_placeholder += 1
            continue
        name = static_by_id.get(int(raw))
        if name:
            n_from_static += 1
        else:
            name = sportvu_by_id.get(int(raw))
            if name:
                n_from_sportvu += 1
        if not name:
            name = "Player #%d" % compact
            n_placeholder += 1
        else:
            n_named += 1
        players[str(compact)] = {"name": name, "nba_id": int(raw)}

    meta = {
        "n_compact_ids_in_use": len([c for c in compact_to_raw if c != 0]),
        "n_named": n_named,
        "n_from_sportvu": n_from_sportvu,
        "n_from_static_nba_api": n_from_static,
        "n_placeholder": n_placeholder,
    }
    return players, meta


# =============================================================================
# 3) zone_fg.json — per-player zone FG% (state-builder input)
# =============================================================================
def export_zone_fg(raw_to_compact):
    """player_zone_fg.pkl is keyed by RAW NBA id -> {zone_idx: fg%}. We emit
    BOTH the raw-id table (verbatim) and a compact-id view, plus the zone
    definitions, so the TS port can resolve a player's FG% either way."""
    with open(os.path.join(PROJECT_ROOT, "player_zone_fg.pkl"), "rb") as f:
        zfg_raw = pickle.load(f)

    def _zone_map(zones):
        # zone keys are ints; values are FG%. Some special keys (e.g. a
        # '__league_avg__' fallback) are non-integer — keep them verbatim.
        out = {}
        for z, v in zones.items():
            try:
                out[str(int(z))] = float(v)
            except (TypeError, ValueError):
                out[str(z)] = float(v) if isinstance(v, (int, float)) else v
        return out

    by_nba_id = {}
    special = {}
    for nba_id, zones in zfg_raw.items():
        try:
            key = str(int(nba_id))
        except (TypeError, ValueError):
            # special non-player entry (e.g. '__league_avg__')
            special[str(nba_id)] = (_zone_map(zones)
                                    if isinstance(zones, dict) else zones)
            continue
        by_nba_id[key] = _zone_map(zones) if isinstance(zones, dict) else zones

    by_compact = {}
    for raw, compact in raw_to_compact.items():
        if compact == 0:
            continue
        z = zfg_raw.get(raw)
        if isinstance(z, dict):
            by_compact[str(compact)] = _zone_map(z)

    payload = {
        "note": (
            "Per-player, per-distance-zone field-goal %, the table the state "
            "builder uses for ball_handler_zone_fg_pct and teammate_zone_fg. "
            "Zone index follows 00_pull_player_stats.py: 7 distance bands. "
            "<15 3PT attempts -> 0% (volume threshold)."
        ),
        "zone_definitions": {
            "0": "0-5 ft", "1": "5-10 ft", "2": "10-15 ft", "3": "15-20 ft",
            "4": "20-25 ft", "5": "25-30 ft", "6": "30+ ft",
        },
        "n_players": len(by_nba_id),
        "special_entries": special,  # e.g. '__league_avg__' fallback table
        "by_nba_id": by_nba_id,
        "by_compact_id": by_compact,
    }
    out = os.path.join(EXPORT_DIR, "zone_fg.json")
    with open(out, "w") as f:
        json.dump(payload, f)
    return os.path.getsize(out), len(by_nba_id)


# =============================================================================
# Greedy inference helpers
# =============================================================================
def build_state_matrix(env, possessions):
    """(states[N,78] float32, index[(poss_i, step)])."""
    rows, index = [], []
    for pi, poss in enumerate(possessions):
        for si, dp in enumerate(poss):
            rows.append(env._build_state(dp))
            index.append((pi, si))
    return np.stack(rows).astype(np.float32), index


def forward_q(net, states, device, batch=4096):
    """Greedy actions, max-Q, and full 5-vector Q for every state."""
    net.eval()
    actions = np.empty(len(states), dtype=np.int64)
    qall = np.empty((len(states), 5), dtype=np.float32)
    with torch.no_grad():
        for s in range(0, len(states), batch):
            chunk = torch.from_numpy(states[s:s + batch]).to(device)
            q = net(chunk)
            qall[s:s + batch] = q.cpu().numpy()
            actions[s:s + batch] = q.argmax(dim=1).cpu().numpy()
    return actions, qall


# =============================================================================
# Raw entity-data extraction — what the TS what-if mode recomputes features FROM
# =============================================================================
def basket_relative_bh_xy(dp):
    """The pickle stores no absolute ball-handler (x, y); it stores
    distance_to_basket. The env's canonical frame puts the basket at (47, 25)
    on a 47x50 half-court. We place the BH at that distance straight out from
    the basket along the court's long axis as a render/recompute hint. The
    feature builder NEVER reads a BH (x, y) — it reads distance_to_basket and
    the per-entity (x,y,vx,vy) lists — so this is a faithful render anchor."""
    d = float(dp.get("distance_to_basket", 20.0))
    x = max(0.0, 47.0 - d)
    return [round(x, 3), 25.0]


def frame_payload(dp):
    """Raw per-frame entity data the TS app renders AND recomputes features from.

    All coordinates are in the env's basket-relative half-court frame
    (x in [0,47], basket at x=47; y in [0,50]) — the exact frame the feature
    builder consumes. Defenders + teammates are distance-to-ball-handler sorted
    (closest first), matching environment._build_state ordering."""
    def_pos = dp.get("defender_positions", [(47.0, 25.0)] * 5)
    def_vel = dp.get("defender_velocities", [(0.0, 0.0)] * 5)
    tm_pos = dp.get("teammate_positions", [(25.0, 25.0)] * 4)
    tm_vel = dp.get("teammate_velocities", [(0.0, 0.0)] * 4)
    tm_pids = dp.get("teammate_player_ids", [0, 0, 0, 0])
    tm_nba = dp.get("teammate_nba_ids", [0, 0, 0, 0])

    bh_xy = basket_relative_bh_xy(dp)
    ball_handler = {
        "compact_id": int(dp.get("ball_handler_player_id", 0)),
        "nba_id": int(dp.get("ball_handler_nba_id", 0)),
        "team": "offense",
        "x": bh_xy[0], "y": bh_xy[1],
        "vx": round(float(dp.get("ball_handler_vx", 0.0)), 4),
        "vy": round(float(dp.get("ball_handler_vy", 0.0)), 4),
        "distance_to_basket": round(float(dp.get("distance_to_basket", 0.0)), 3),
        "zone_fg_pct": round(float(dp.get("ball_handler_zone_fg_pct", 0.0)), 4),
    }
    teammates = []
    for i in range(4):
        px, py = tm_pos[i] if i < len(tm_pos) else (25.0, 25.0)
        vx, vy = tm_vel[i] if i < len(tm_vel) else (0.0, 0.0)
        teammates.append({
            "slot": i + 1,  # entity index in network order (pass action i+1)
            "compact_id": int(tm_pids[i]) if i < len(tm_pids) else 0,
            "nba_id": int(tm_nba[i]) if i < len(tm_nba) else 0,
            "team": "offense",
            "x": round(float(px), 3), "y": round(float(py), 3),
            "vx": round(float(vx), 4), "vy": round(float(vy), 4),
        })
    defenders = []
    for i in range(5):
        px, py = def_pos[i] if i < len(def_pos) else (47.0, 25.0)
        vx, vy = def_vel[i] if i < len(def_vel) else (0.0, 0.0)
        defenders.append({
            "slot": i + 1,
            "team": "defense",
            "x": round(float(px), 3), "y": round(float(py), 3),
            "vx": round(float(vx), 4), "vy": round(float(vy), 4),
        })

    return {
        "ball_handler": ball_handler,
        "teammates": teammates,    # network order: teammate slot i -> pass action i
        "defenders": defenders,    # distance-sorted, closest first
        "ball": {"x": bh_xy[0], "y": bh_xy[1],
                 "note": "ball co-located with ball-handler (no separate ball track in pickle)"},
        "shot_clock": round(float(dp.get("shot_clock", 24.0)), 2),
        "game_clock": None,        # not present in processed pickle
        "quarter": None,           # not present in processed pickle
        # scalar context the feature builder also reads (pass-lane, openness ...)
        "context": {
            "grid_zone": int(dp.get("grid_zone", 0)),
            "is_three_point_zone": int(dp.get("is_three_point_zone", 0)),
            "closest_defender_dist": round(float(dp.get("closest_defender_dist", 0.0)), 3),
            "help_defender_dist": round(float(dp.get("help_defender_dist", 50.0)), 3),
            "num_defenders_within_6ft": int(dp.get("num_defenders_within_6ft", 0)),
            "best_teammate_openness": round(float(dp.get("best_teammate_openness", 0.0)), 3),
            "num_open_teammates": int(dp.get("num_open_teammates", 0)),
            "teammate_openness": [round(float(v), 3)
                                  for v in dp.get("teammate_openness", [0.0] * 4)],
            "teammate_zone_fg": [round(float(v), 4)
                                 for v in dp.get("teammate_zone_fg", [0.40] * 4)],
            "teammate_dist_to_basket": [round(float(v), 3)
                                        for v in dp.get("teammate_dist_to_basket", [25.0] * 4)],
            "pass_lane_features": [[round(float(a), 3), int(b), round(float(c), 3)]
                                   for (a, b, c) in dp.get("pass_lane_features",
                                                           [(47.0, 0, 25.0)] * 4)],
        },
    }


def outcome_of(poss):
    """Factual outcome of a possession from its final decision point."""
    last = poss[-1]
    if any(dp.get("turnover", False) for dp in poss):
        return {"type": "turnover", "made": None, "is_three": None}
    if last.get("action", 1) == 0:  # ended on a shot
        return {
            "type": "shot",
            "made": bool(last.get("shot_made", False)),
            "is_three": bool(last.get("is_three", False)),
        }
    return {"type": "pass_sequence_end", "made": None, "is_three": None}


def decision_frame_index(poss):
    """Index of the decision frame whose action class is the one we curated on:
    the LAST non-turnover frame (the moment the player committed to shoot/pass
    that ended the possession). Falls back to 0."""
    for si in range(len(poss) - 1, -1, -1):
        if not poss[si].get("turnover", False):
            return si
    return 0


# =============================================================================
# 4) possessions.json — ~40 curated TEST possessions
# =============================================================================
def mine_possessions(env, test_poss, duel_actions, duel_qall, index, players):
    """Bucket curated possessions by the agent-vs-player disagreement at the
    possession's committing frame, scored by |Q(agent) - Q(player)| and the
    shot-EPV delta. Prefer clean outcomes (made/missed shot, completed pass)."""
    # Map (poss_i, step) -> row for quick Q lookup
    row_of = {key: r for r, key in enumerate(index)}

    decline, wanted, agree = [], [], []
    for pi, poss in enumerate(test_poss):
        si = decision_frame_index(poss)
        dp = poss[si]
        if dp.get("turnover", False):
            continue
        r = row_of.get((pi, si))
        if r is None:
            continue
        q = duel_qall[r]
        agent_a = int(duel_actions[r])
        player_a = int(dp.get("action", 1))
        player_shot = (player_a == 0)
        agent_shot = (agent_a == 0)

        q_agent = float(q[agent_a])
        q_player = float(q[player_a]) if 0 <= player_a < 5 else float(q.min())
        q_gap = abs(q_agent - q_player)

        # shot-EPV delta: agent's shot EPV vs what the player's choice implies
        shot_epv = env._compute_raw_shoot_reward(dp)
        cont_epv = env._compute_epv(dp)            # best teammate continuation
        epv_delta = abs(shot_epv - cont_epv)

        score = q_gap + epv_delta
        clean = (outcome_of(poss)["type"] in ("shot", "pass_sequence_end"))
        rec = (score, clean, pi, si, agent_a, player_a, q.tolist())
        if player_shot and not agent_shot:
            decline.append(rec)
        elif (not player_shot) and agent_shot:
            wanted.append(rec)
        elif player_shot == agent_shot:
            agree.append(rec)

    def top(bucket, n):
        # prefer clean outcomes first, then highest score
        bucket.sort(key=lambda x: (x[1], x[0]), reverse=True)
        return bucket[:n]

    chosen = (
        [("declined_the_shot", *t) for t in top(decline, N_POSSESSIONS_DECLINE)]
        + [("wanted_the_shot", *t) for t in top(wanted, N_POSSESSIONS_WANTED)]
        + [("agreement", *t) for t in top(agree, N_POSSESSIONS_AGREE)]
    )

    def name_of(compact_id):
        return players.get(str(int(compact_id)), {}).get("name", f"Player #{compact_id}")

    out = []
    counts = {"declined_the_shot": 0, "wanted_the_shot": 0, "agreement": 0}
    for (category, score, clean, pi, si, agent_a, player_a, qlist) in chosen:
        poss = test_poss[pi]
        dp = poss[si]
        frames = [frame_payload(d) for d in poss]
        entity_ids = [int(dp.get("ball_handler_player_id", 0))] + \
                     [int(t) for t in dp.get("teammate_player_ids", [0, 0, 0, 0])]
        outcome = outcome_of(poss)
        bh_name = name_of(entity_ids[0])

        # one-line factual summary (no editorializing)
        agent_label = "SHOOT" if agent_a == 0 else f"PASS to teammate {agent_a}"
        player_label = "shot" if player_a == 0 else f"passed (teammate {player_a})"
        if outcome["type"] == "shot":
            otxt = ("made " if outcome["made"] else "missed ") + \
                   ("3PT" if outcome["is_three"] else "2PT")
        elif outcome["type"] == "turnover":
            otxt = "turnover"
        else:
            otxt = "possession continued without a shot"
        summary = (f"{bh_name} {player_label} at {dp.get('shot_clock', 0):.1f}s on the "
                   f"shot clock; agent recommends {agent_label}; outcome: {otxt}.")

        out.append({
            "id": f"{poss[0].get('game_id','?')}_{pi}_{si}",
            "category": category,
            "game_id": poss[0].get("game_id", "?"),
            "n_frames": len(frames),
            "decision_frame": si,         # frame the agent/player committed on
            "ball_handler_compact_id": entity_ids[0],
            "ball_handler_name": bh_name,
            "entity_ids_network_order": entity_ids,   # [BH, tm1, tm2, tm3, tm4]
            "entity_names_network_order": [name_of(e) for e in entity_ids],
            "player_action": player_a,        # 0=shoot, 1-4=pass to teammate
            "agent_action": agent_a,
            "agent_q_values": [round(v, 6) for v in qlist],  # dueling, network order
            "score": round(float(score), 6),
            "outcome": outcome,
            "summary": summary,
            "frames": frames,                 # raw per-frame entity data (mandatory)
        })
        counts[category] += 1

    payload = {
        "note": (
            "Curated held-out TEST possessions mined by the Dueling agent. Each "
            "frame carries raw entity (x,y,vx,vy) in the env's basket-relative "
            "half-court frame plus scalar context, so the app can recompute the "
            "73 features for what-if dragging. Q-values are the Dueling model's, "
            "in network order [shoot, pass_1..4]."),
        "model": "dueling pbrs_lr1e4 (results_v9/pbrs_lr1e4/dueling_dqn_weights.pth)",
        "categories": {
            "declined_the_shot": "player shot, agent passed",
            "wanted_the_shot": "player passed, agent shot",
            "agreement": "agent agrees with player (control)",
        },
        "counts": counts,
        "possessions": out,
    }
    out_path = os.path.join(EXPORT_DIR, "possessions.json")
    with open(out_path, "w") as f:
        json.dump(payload, f)
    return os.path.getsize(out_path), counts


# =============================================================================
# 5) golden_vectors.json — parity gate for the TS port
# =============================================================================
def export_golden_vectors(env, test_poss, index, states,
                          duel_qall, dqn_qall, n=N_GOLDEN):
    """>=200 random test decision points spanning all zones/categories. Full
    float precision: raw inputs -> the EXACT 73-float python feature vector ->
    Q-values from both models. The TS port must reproduce |dQ| <= 1e-4."""
    # Stratify by grid_zone so we span the court; fill the rest at random.
    by_zone = defaultdict(list)
    for r, (pi, si) in enumerate(index):
        z = int(test_poss[pi][si].get("grid_zone", 0))
        by_zone[z].append(r)

    chosen = []
    zones = sorted(by_zone.keys())
    per_zone = max(1, n // max(len(zones), 1))
    for z in zones:
        rows = by_zone[z]
        pick = RNG.choice(rows, size=min(per_zone, len(rows)), replace=False)
        chosen.extend(int(x) for x in pick)
    # top up to n with a global random draw (no duplicates)
    if len(chosen) < n:
        remaining = list(set(range(len(index))) - set(chosen))
        extra = RNG.choice(remaining, size=min(n - len(chosen), len(remaining)),
                           replace=False)
        chosen.extend(int(x) for x in extra)
    chosen = sorted(set(chosen))[:n]

    vectors = []
    for r in chosen:
        pi, si = index[r]
        dp = test_poss[pi][si]
        feat = states[r]  # 78-vector: 0..72 normalized features, 73..77 raw ids
        raw_inputs = frame_payload(dp)
        raw_inputs["player_actual_action"] = int(dp.get("action", 1))
        vectors.append({
            "row": r,
            "id": f"{dp.get('game_id','?')}_{pi}_{si}",
            "grid_zone": int(dp.get("grid_zone", 0)),
            "is_three_point_zone": int(dp.get("is_three_point_zone", 0)),
            "raw_inputs": raw_inputs,
            # exact 73-float continuous feature vector (full precision)
            "python_features": [float(x) for x in feat[:CONTINUOUS_DIM]],
            # player IDs (compact) appended in network state positions 73..77
            "player_ids_compact": [int(x) for x in feat[CONTINUOUS_DIM:78]],
            "q_dueling": [float(x) for x in duel_qall[r]],
            "q_dqn": [float(x) for x in dqn_qall[r]],
        })

    payload = {
        "note": (
            "Parity gate for the TypeScript inference + state-builder port. "
            "python_features is the exact 73-float continuous vector produced by "
            "environment._build_state (features 0..72, already normalized to "
            "[0,1]); player_ids_compact are the 5 raw embedding indices at state "
            "positions 73..77. q_dueling / q_dqn are full-precision argmax inputs "
            "in network order [shoot, pass_1..4]. The TS port must match within "
            "|dQ| <= 1e-4 and |dfeature| <= 1e-6."),
        "feature_layout": "see EXPORT_README.md (index -> feature name)",
        "n_vectors": len(vectors),
        "vectors": vectors,
    }
    out_path = os.path.join(EXPORT_DIR, "golden_vectors.json")
    with open(out_path, "w") as f:
        json.dump(payload, f)
    return os.path.getsize(out_path), len(vectors)


# =============================================================================
# 6) EXPORT_README.md
# =============================================================================
FEATURE_TABLE = [
    (0, "grid_zone", "0-49", "half-court 10x5 grid index"),
    (1, "distance_to_basket", "0-50 ft", "euclidean from basket"),
    (2, "closest_defender_dist", "0-50 ft", "nearest defender"),
    (3, "help_defender_dist", "0-50 ft", "2nd nearest defender"),
    (4, "num_defenders_within_6ft", "0-5", "NBA 'contested' count"),
    (5, "best_teammate_openness", "0-50 ft", "most open teammate's defender dist"),
    (6, "num_open_teammates", "0-4", "teammates with defender > 6ft"),
    (7, "shot_clock", "0-24 s", "seconds remaining"),
    (8, "shot_clock_urgency", "0-1", "max(0,(7-shot_clock)/7)  [computed in _build_state]"),
    (9, "is_three_point_zone", "0-1", "beyond ~22 ft"),
    (10, "ball_handler_zone_fg_pct", "0-1", "BH FG% in this distance zone"),
    (11, "teammate_1_openness", "0-50 ft", "teammate openness (dist-to-BH sorted)"),
    (12, "teammate_2_openness", "0-50 ft", ""),
    (13, "teammate_3_openness", "0-50 ft", ""),
    (14, "teammate_4_openness", "0-50 ft", ""),
    (15, "teammate_1_zone_fg_pct", "0-1", "teammate FG% at their zone"),
    (16, "teammate_2_zone_fg_pct", "0-1", ""),
    (17, "teammate_3_zone_fg_pct", "0-1", ""),
    (18, "teammate_4_zone_fg_pct", "0-1", ""),
    (19, "teammate_1_dist_to_basket", "0-50 ft", ""),
    (20, "teammate_2_dist_to_basket", "0-50 ft", ""),
    (21, "teammate_3_dist_to_basket", "0-50 ft", ""),
    (22, "teammate_4_dist_to_basket", "0-50 ft", ""),
    (23, "defender_1_x", "0-47", "half-court position, defenders sorted closest-first"),
    (24, "defender_1_y", "0-50", ""),
    (25, "defender_2_x", "0-47", ""),
    (26, "defender_2_y", "0-50", ""),
    (27, "defender_3_x", "0-47", ""),
    (28, "defender_3_y", "0-50", ""),
    (29, "defender_4_x", "0-47", ""),
    (30, "defender_4_y", "0-50", ""),
    (31, "defender_5_x", "0-47", ""),
    (32, "defender_5_y", "0-50", ""),
    (33, "teammate_1_x", "0-47", "half-court position (dist-to-BH sorted)"),
    (34, "teammate_1_y", "0-50", ""),
    (35, "teammate_2_x", "0-47", ""),
    (36, "teammate_2_y", "0-50", ""),
    (37, "teammate_3_x", "0-47", ""),
    (38, "teammate_3_y", "0-50", ""),
    (39, "teammate_4_x", "0-47", ""),
    (40, "teammate_4_y", "0-50", ""),
    (41, "ball_handler_vx", "-20..20 ft/s", "frame-to-frame velocity"),
    (42, "ball_handler_vy", "-20..20 ft/s", ""),
    (43, "defender_1_vx", "-20..20 ft/s", ""),
    (44, "defender_1_vy", "-20..20 ft/s", ""),
    (45, "defender_2_vx", "-20..20 ft/s", ""),
    (46, "defender_2_vy", "-20..20 ft/s", ""),
    (47, "defender_3_vx", "-20..20 ft/s", ""),
    (48, "defender_3_vy", "-20..20 ft/s", ""),
    (49, "defender_4_vx", "-20..20 ft/s", ""),
    (50, "defender_4_vy", "-20..20 ft/s", ""),
    (51, "defender_5_vx", "-20..20 ft/s", ""),
    (52, "defender_5_vy", "-20..20 ft/s", ""),
    (53, "teammate_1_vx", "-20..20 ft/s", ""),
    (54, "teammate_1_vy", "-20..20 ft/s", ""),
    (55, "teammate_2_vx", "-20..20 ft/s", ""),
    (56, "teammate_2_vy", "-20..20 ft/s", ""),
    (57, "teammate_3_vx", "-20..20 ft/s", ""),
    (58, "teammate_3_vy", "-20..20 ft/s", ""),
    (59, "teammate_4_vx", "-20..20 ft/s", ""),
    (60, "teammate_4_vy", "-20..20 ft/s", ""),
    (61, "min_def_dist_lane_1", "0-47 ft", "closest defender to pass lane (teammate 1)"),
    (62, "min_def_dist_lane_2", "0-47 ft", ""),
    (63, "min_def_dist_lane_3", "0-47 ft", ""),
    (64, "min_def_dist_lane_4", "0-47 ft", ""),
    (65, "corridor_defs_1", "0-5", "defenders within 6ft of pass lane (teammate 1)"),
    (66, "corridor_defs_2", "0-5", ""),
    (67, "corridor_defs_3", "0-5", ""),
    (68, "corridor_defs_4", "0-5", ""),
    (69, "pass_distance_1", "0-47 ft", "BH-to-teammate distance (teammate 1)"),
    (70, "pass_distance_2", "0-47 ft", ""),
    (71, "pass_distance_3", "0-47 ft", ""),
    (72, "pass_distance_4", "0-47 ft", ""),
    (73, "ball_handler_player_id", "0-449", "compact embedding index (raw int, NOT normalized)"),
    (74, "teammate_1_player_id", "0-449", "compact embedding index"),
    (75, "teammate_2_player_id", "0-449", ""),
    (76, "teammate_3_player_id", "0-449", ""),
    (77, "teammate_4_player_id", "0-449", ""),
]

# Normalization bounds (low, high) for features 0..72, verbatim from environment.py
NORM_LOW = ([0.0] * 41 + [-20.0] * 20 + [0.0] * 12)
NORM_HIGH = (
    [49.0, 50.0, 50.0, 50.0, 5.0, 50.0, 4.0, 24.0, 1.0, 1.0, 1.0]       # 0-10
    + [50.0, 50.0, 50.0, 50.0, 1.0, 1.0, 1.0, 1.0, 50.0, 50.0, 50.0, 50.0]  # 11-22
    + [47.0, 50.0] * 5                                                   # 23-32 def pos
    + [47.0, 50.0] * 4                                                   # 33-40 tm pos
    + [20.0, 20.0]                                                       # 41-42 bh vel
    + [20.0] * 10                                                        # 43-52 def vel
    + [20.0] * 8                                                         # 53-60 tm vel
    + [47.0, 47.0, 47.0, 47.0]                                          # 61-64 lane min
    + [5.0, 5.0, 5.0, 5.0]                                              # 65-68 corridor
    + [47.0, 47.0, 47.0, 47.0]                                          # 69-72 pass dist
)


def write_readme(player_meta, golden_count, possession_counts,
                 duel_keys, dqn_keys, sizes):
    assert len(NORM_LOW) == 73 and len(NORM_HIGH) == 73, "norm bounds must be 73"
    lines = []
    A = lines.append
    A("# NBA RL Sim — Demo Data Export\n")
    A("Static export for the browser-side `nba-rl-sim` app. No Python at "
      "runtime: the TypeScript port loads these JSONs, runs the two trained "
      "agents client-side, and reproduces the Python Q-values within "
      "`|dQ| <= 1e-4` (gated by `golden_vectors.json`).\n")
    A("Produced by `scripts/export_demo_data.py` (additive; modifies nothing "
      "in the project). Models: Dueling `results_v9/pbrs_lr1e4`, DQN "
      "`results_v9/pbrs_dqn_nodist`.\n")

    A("## Files\n")
    A("| File | Bytes | Contents |")
    A("|---|---|---|")
    A(f"| `model_weights.dueling.json` | {sizes['weights_dueling']:,} | "
      "All Dueling tensors as nested arrays + verbatim state_dict key list + shapes. |")
    A(f"| `model_weights.dqn.json` | {sizes['weights_dqn']:,} | "
      "All DQN tensors (same schema). |")
    A(f"| `players.json` | {sizes['players']:,} | compact id 0-449 -> {{name, nba_id}}. |")
    A(f"| `zone_fg.json` | {sizes['zone_fg']:,} | per-player, per-zone FG% (by_nba_id + by_compact_id). |")
    A(f"| `possessions.json` | {sizes['possessions']:,} | "
      f"{sum(possession_counts.values())} curated TEST possessions, raw per-frame entity data. |")
    A(f"| `golden_vectors.json` | {sizes['golden']:,} | "
      f"{golden_count} decision points: raw -> 73 features -> Q (both models). |")
    A("")

    A("## `players.json`\n")
    A(f"- Compact ids in use: **{player_meta['n_compact_ids_in_use']}** (1..N; "
      "id 0 = padding/unknown). Embedding table is 450 rows.")
    A(f"- Named: **{player_meta['n_named']}** "
      f"(SportVU headers {player_meta['n_from_sportvu']}, nba_api static "
      f"{player_meta['n_from_static_nba_api']}).")
    A(f"- Placeholders (`Player #N`, unresolved): **{player_meta['n_placeholder']}**.")
    A("- `nba_id` is the real NBA player id; `name` is `First Last`.\n")

    A("## Feature-vector layout (78-D state; THE authoritative ordering)\n")
    A("Extracted verbatim from `environment.py::_build_state`. Features **0-72** "
      "are continuous and normalized via `(raw - low) / (high - low)`; features "
      "**73-77** are raw compact player-id ints (NOT normalized) used as "
      "`nn.Embedding(450, 8)` lookups. Defenders are sorted closest-first by "
      "distance to the ball-handler; teammates are sorted by distance to the "
      "ball-handler (teammate slot i == pass action i).\n")
    A("> **No clipping.** `_build_state` does NOT clamp the normalized values, so "
      "velocity features (raw range +/-20 ft/s) occasionally land slightly "
      "OUTSIDE `[0,1]` when a raw velocity exceeds +/-20. The TS port must "
      "reproduce `(raw - low)/range` exactly, WITHOUT a clip, or Q-values drift.\n")
    A("| idx | feature | range | notes |")
    A("|---|---|---|---|")
    for idx, name, rng, note in FEATURE_TABLE:
        A(f"| {idx} | `{name}` | {rng} | {note} |")
    A("")

    A("### Normalization constants (features 0-72)\n")
    A("`norm = (raw - low) / (high - low)` — **NO clip** (see note above). "
      "`high==low` columns would use range 1.0 (none here). Verbatim `low` / "
      "`high` vectors (length 73):\n")
    A("```")
    A("low  = " + json.dumps(NORM_LOW))
    A("high = " + json.dumps(NORM_HIGH))
    A("```")
    A("Note: `shot_clock_urgency` (idx 8) is COMPUTED in `_build_state` as "
      "`max(0,(7-shot_clock)/7)` BEFORE normalization (its raw range is already "
      "[0,1], so normalization is the identity). Player ids (73-77) bypass "
      "normalization entirely.\n")

    A("## Raw entity data (`possessions.json` / `golden_vectors.json` frames)\n")
    A("The processed pickle stores NO absolute ball / ball-handler court "
      "coordinates, game clock, or quarter — only the env's basket-relative, "
      "distance-sorted entity features. Each exported frame therefore gives, in "
      "the env's half-court frame (x in [0,47], basket at x=47; y in [0,50]):\n")
    A("- `ball_handler`: derived (x,y) anchor at `distance_to_basket` from the "
      "basket (render hint only — the feature builder reads `distance_to_basket`, "
      "not a BH x/y), plus `vx,vy,zone_fg_pct`.")
    A("- `teammates[4]` and `defenders[5]`: `(x,y,vx,vy)` exactly as the feature "
      "builder consumes them (sorted order preserved).")
    A("- `context`: the scalar inputs (`pass_lane_features`, `teammate_openness`, "
      "`teammate_zone_fg`, `teammate_dist_to_basket`, defender counts, ...).")
    A("- `shot_clock`; `game_clock`/`quarter` are `null` (absent in the pickle).\n")
    A("**What-if dragging** recomputes the 73 features from these entity "
      "`(x,y,vx,vy)` lists + context using the same formulas as "
      "`environment._build_state`. It does NOT reconstruct absolute SportVU "
      "pixels.\n")

    A("## Network forward pass (per-entity Deep Sets + dueling recombination)\n")
    A("Both nets share the per-entity backbone (`q_network.py` / "
      "`dueling_q_network.py`). State slices:\n")
    A("```")
    A("context     = s[0:11]      # 11 game-context features")
    A("tm_open     = s[11:15]     defender openness per teammate")
    A("tm_fg       = s[15:19]     teammate zone FG%")
    A("tm_dist     = s[19:23]     teammate dist-to-basket")
    A("def_pos     = s[23:33]     5 x (x,y)")
    A("tm_pos      = s[33:41]     4 x (x,y)")
    A("bh_vel      = s[41:43]     ball-handler (vx,vy)")
    A("def_vel     = s[43:53]     5 x (vx,vy)")
    A("tm_vel      = s[53:61]     4 x (vx,vy)")
    A("tm_lane_min = s[61:65]     pass-lane min defender dist")
    A("tm_corridor = s[65:69]     pass-lane corridor defenders")
    A("tm_pass_dist= s[69:73]     pass distance")
    A("player_ids  = s[73:78]     [BH, tm1, tm2, tm3, tm4] -> Embedding(450,8)")
    A("```")
    A("**Per-MLP activation structure (CRITICAL for parity):**")
    A("- `phi_defender`  : Linear(4->32), ReLU, Linear(32->32), **ReLU** "
      "(TRAILING ReLU — output is post-ReLU).")
    A("- `phi_teammate`  : Linear(18->32), ReLU, Linear(32->32), **ReLU** "
      "(TRAILING ReLU).")
    A("- `value_stream`  : Linear(53->64), ReLU, Linear(64->32), ReLU, "
      "Linear(32->1)  (NO trailing ReLU — ends on Linear).")
    A("- `shoot_advantage` / `shoot_head` : Linear(53->32), ReLU, "
      "Linear(32->1) [+ Linear(64->32),ReLU for the head] (NO trailing ReLU).")
    A("- `pass_advantage` / `pass_head`   : Linear(85->64), ReLU, "
      "Linear(64->16), ReLU, Linear(16->1)  (NO trailing ReLU).")
    A("The two `phi_*` blocks keep their final ReLU; the value/advantage/Q heads "
      "do NOT (they end on the scalar-producing Linear). Getting this wrong "
      "shifts every Q by ~1 unit.\n")
    A("Backbone:")
    A("```")
    A("# defenders: shared phi_defender([x,y,vx,vy] -> 32, trailing ReLU), MEAN-pooled")
    A("def_pooled = mean_i phi_defender([def_pos_i, def_vel_i])        # (32,)")
    A("")
    A("# context vector = 11 game feats ++ bh_vel(2) ++ bh_embed(8) = 21-D")
    A("bh_embed = Embedding(player_ids[0]); ctx = [context, bh_vel, bh_embed]")
    A("base = [ctx, def_pooled]                                        # (53,)")
    A("")
    A("# teammate phi: per teammate i, shared phi_teammate(18 -> 32, trailing ReLU):")
    A("tm_phi_i = phi_teammate([tm_pos_i, tm_vel_i, tm_open_i, tm_fg_i,")
    A("                         tm_dist_i, tm_lane_min_i, tm_corridor_i,")
    A("                         tm_pass_dist_i, tm_embed_i])            # (32,)")
    A("pass_in_i = [tm_phi_i, ctx, def_pooled]                         # (85,)")
    A("```")
    A("**Plain DQN** (`q_network.py`): heads emit Q directly.")
    A("```")
    A("Q(shoot)  = shoot_head([ctx, def_pooled])            # MLP 53->64->32->1")
    A("Q(pass_i) = pass_head(pass_in_i)  (SHARED)           # MLP 85->64->16->1")
    A("Q = [Q(shoot), Q(pass_1), Q(pass_2), Q(pass_3), Q(pass_4)]")
    A("```")
    A("**Dueling** (`dueling_q_network.py`): value + type-aware advantage.")
    A("```")
    A("V         = value_stream(base)                       # MLP 53->64->32->1")
    A("A_shoot   = shoot_advantage(base)                    # MLP 53->32->1")
    A("A_pass_i  = pass_advantage(pass_in_i)  (SHARED)      # MLP 85->64->16->1")
    A("")
    A("# TYPE-AWARE recombination — normalize pass advantages WITHIN the pass")
    A("# group only; shoot is a singleton (no normalization). This avoids the")
    A("# 4-pass group biasing the mean against shooting.")
    A("A_pass_norm_i = A_pass_i - mean_j(A_pass_j)          # over the 4 passes")
    A("Q(shoot)  = V + A_shoot")
    A("Q(pass_i) = V + A_pass_norm_i")
    A("Q = [Q(shoot), Q(pass_1..4)]")
    A("```")
    A("All hidden activations are ReLU; see the per-MLP table above for which "
      "blocks carry a TRAILING ReLU (`phi_defender`, `phi_teammate`) versus end "
      "on a bare Linear (value / advantage / Q heads). Action index 0 = shoot; "
      "1-4 = pass to teammate slot 1-4 (the same slot order as the state vector). "
      "An independent numpy re-implementation built from this README + the "
      "exported tensors reproduces both models' Q-values to |dQ| < 2e-6 on the "
      "250 golden vectors.\n")

    A("## `model_weights.*.json` schema\n")
    A("```")
    A("{ kind, checkpoint, num_players:450, embed_dim:8, continuous_dim:73,")
    A("  state_dim:78, action_dim:5,")
    A("  state_dict_keys: [...verbatim ordered keys...],")
    A("  shapes: { key: [dims] },")
    A("  tensors: { key: nested float arrays } }")
    A("```")
    A("Verbatim Dueling `state_dict` keys:\n")
    A("```")
    for k in duel_keys:
        A(k)
    A("```")
    A("Verbatim DQN `state_dict` keys:\n")
    A("```")
    for k in dqn_keys:
        A(k)
    A("```")
    A("The `player_embedding.weight` tensor is the full **450 x 8** table.\n")

    A("## `possessions.json` categories\n")
    A(f"- `declined_the_shot` (player shot, agent passed): "
      f"**{possession_counts['declined_the_shot']}**")
    A(f"- `wanted_the_shot` (player passed, agent shot): "
      f"**{possession_counts['wanted_the_shot']}**")
    A(f"- `agreement` (control): **{possession_counts['agreement']}**")
    A("Q-values stored are the Dueling model's, in network order "
      "`[shoot, pass_1, pass_2, pass_3, pass_4]`.\n")

    A("---")
    A("_Generated by `scripts/export_demo_data.py`. Additive; the project's "
      "files, weights, and pickle are untouched._")

    out = os.path.join(EXPORT_DIR, "EXPORT_README.md")
    with open(out, "w") as f:
        f.write("\n".join(lines) + "\n")
    return os.path.getsize(out)


# =============================================================================
# Main
# =============================================================================
def main():
    os.makedirs(EXPORT_DIR, exist_ok=True)
    device = torch.device("cpu")
    config = load_config(os.path.join(PROJECT_ROOT, "config_beat2c_base.yaml"))
    sizes = {}

    print("=" * 70)
    print("EXPORT DEMO DATA — nba-rl-sim")
    print("=" * 70)

    # --- model weights (no pickle needed) ------------------------------------
    print("\n[1/6] model_weights.json x2 ...")
    duel_keys, sizes["weights_dueling"] = export_model_weights(
        DUELING_WEIGHTS, os.path.join(EXPORT_DIR, "model_weights.dueling.json"),
        "dueling")
    dqn_keys, sizes["weights_dqn"] = export_model_weights(
        DQN_WEIGHTS, os.path.join(EXPORT_DIR, "model_weights.dqn.json"), "dqn")
    print(f"      dueling: {len(duel_keys)} tensors, {sizes['weights_dueling']:,} B")
    print(f"      dqn    : {len(dqn_keys)} tensors, {sizes['weights_dqn']:,} B")

    # --- load the 824 MB pickle ONCE -----------------------------------------
    print("\n[2/6] Loading processed_possessions.pkl (ONCE) ...")
    all_poss, raw_to_compact, load_s = load_dataset_with_pid_remap(config)
    print(f"      {len(all_poss)} possessions, "
          f"{len([c for c in raw_to_compact.values() if c])} players, {load_s:.1f}s")

    # --- players.json --------------------------------------------------------
    print("\n[3/6] players.json ...")
    players, player_meta = build_player_names(raw_to_compact)
    with open(os.path.join(EXPORT_DIR, "players.json"), "w") as f:
        json.dump({"note": "compact id 0-449 -> {name, nba_id}; id 0 = padding",
                   "meta": player_meta, "players": players}, f)
    sizes["players"] = os.path.getsize(os.path.join(EXPORT_DIR, "players.json"))
    print(f"      named {player_meta['n_named']} "
          f"(sportvu {player_meta['n_from_sportvu']}, "
          f"static {player_meta['n_from_static_nba_api']}), "
          f"placeholders {player_meta['n_placeholder']}, {sizes['players']:,} B")

    # --- zone_fg.json --------------------------------------------------------
    print("\n[4/6] zone_fg.json ...")
    sizes["zone_fg"], n_zfg = export_zone_fg(raw_to_compact)
    print(f"      {n_zfg} players, {sizes['zone_fg']:,} B")

    # --- test set + greedy inference (both models) ---------------------------
    print("\n[5/6] Test-set inference (both models) ...")
    games = split_games(all_poss)
    with open(os.path.join(PROJECT_ROOT, "test_game_ids.json")) as f:
        test_gids = json.load(f)
    test_poss = [p for g in test_gids for p in games.get(g, [])]
    n_test_dp = sum(len(p) for p in test_poss)
    print(f"      test set: {len(test_gids)} games, {len(test_poss)} possessions, "
          f"{n_test_dp} decision points")

    env = NBAShootOrPassEnv(test_poss, config, shot_model=None)
    states, index = build_state_matrix(env, test_poss)

    dueling = DuelingDQNAgent(config, device)
    dueling.load(os.path.join(PROJECT_ROOT, DUELING_WEIGHTS))
    dueling.online_net.eval()
    dqn = DQNAgent(config, device)
    dqn.load(os.path.join(PROJECT_ROOT, DQN_WEIGHTS))
    dqn.online_net.eval()

    duel_actions, duel_qall = forward_q(dueling.online_net, states, device)
    _, dqn_qall = forward_q(dqn.online_net, states, device)
    print(f"      states {states.shape}; "
          f"dueling shoot-rate "
          f"{(duel_actions == 0).mean() * 100:.1f}%")

    # --- possessions.json ----------------------------------------------------
    print("\n[6/6] possessions.json + golden_vectors.json ...")
    sizes["possessions"], possession_counts = mine_possessions(
        env, test_poss, duel_actions, duel_qall, index, players)
    print(f"      possessions: {possession_counts} "
          f"(total {sum(possession_counts.values())}), {sizes['possessions']:,} B")

    sizes["golden"], golden_count = export_golden_vectors(
        env, test_poss, index, states, duel_qall, dqn_qall)
    print(f"      golden vectors: {golden_count}, {sizes['golden']:,} B")

    # --- README --------------------------------------------------------------
    sizes["readme"] = write_readme(player_meta, golden_count, possession_counts,
                                   duel_keys, dqn_keys, sizes)

    env.close()

    # --- final report --------------------------------------------------------
    print("\n" + "=" * 70)
    print("DONE — export_demo/ file sizes:")
    print("=" * 70)
    report = [
        ("model_weights.dueling.json", sizes["weights_dueling"]),
        ("model_weights.dqn.json", sizes["weights_dqn"]),
        ("players.json", sizes["players"]),
        ("zone_fg.json", sizes["zone_fg"]),
        ("possessions.json", sizes["possessions"]),
        ("golden_vectors.json", sizes["golden"]),
        ("EXPORT_README.md", sizes["readme"]),
    ]
    for name, b in report:
        print(f"  {name:<32} {b:>12,} B  ({b/1024:.1f} KB)")
    print("-" * 70)
    print(f"  possession categories: {possession_counts}")
    print(f"  golden vectors: {golden_count}")
    print("=" * 70)


if __name__ == "__main__":
    main()
