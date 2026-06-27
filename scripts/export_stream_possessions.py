"""
export_stream_possessions.py
============================
ADDITIVE companion to scripts/export_demo_data.py.

Emits export_demo/possessions_stream.json: ~160 RANDOM held-out TEST-set
possessions for the nba-rl-sim web app's "stream" mode, in the EXACT same
per-possession schema as possessions.json (raw per-frame entity (x,y,vx,vy),
ball-handler ids, entity id order, player action, agent action + Q-values,
outcome) but tagged `category="stream"` with a minimal summary (outcome only).

The 40 possessions already curated into possessions.json are EXCLUDED (their
ids are read and skipped), so stream possessions never overlap the curated set.

Determinism: the SAME pickle -> same pid remap -> same test_poss order as
export_demo_data.py, plus a seeded RNG (seed=42) for the random draw, so reruns
are byte-stable. We prefer possessions with >= 3 decision frames and clean
outcomes (made/missed shot or completed pass; no turnover), falling back to
relax those preferences only if needed to reach the target count.

------------------------------------------------------------------------------
ADDITIVE-ONLY. Lives under scripts/, writes ONLY export_demo/possessions_stream.json
(and is then copied to the web app by the caller). It reuses the loading /
serialization helpers of export_demo_data.py verbatim (imported, not copied),
modifies nothing, deletes nothing, commits nothing. The 824 MB pickle loads ONCE.
------------------------------------------------------------------------------

Usage:
    <project>/venv/bin/python scripts/export_stream_possessions.py
"""

import os
import sys
import json
import time

import numpy as np
import torch

# --- Make the project root importable regardless of cwd ----------------------
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SCRIPTS_DIR)

from environment import NBAShootOrPassEnv  # noqa: E402
from dueling_dqn_agent import DuelingDQNAgent  # noqa: E402
from utils import load_config  # noqa: E402

# Reuse the EXACT loading / serialization patterns from export_demo_data.py.
import export_demo_data as edd  # noqa: E402

EXPORT_DIR = edd.EXPORT_DIR
DUELING_WEIGHTS = edd.DUELING_WEIGHTS

# -----------------------------------------------------------------------------
# Stream-export knobs
# -----------------------------------------------------------------------------
N_STREAM_TARGET = 160        # ~160 random test possessions
MAX_BYTES = 2.5 * 1024 * 1024  # hard ceiling: 2.5 MB (reduce count to fit)
MIN_DECISION_FRAMES = 3      # prefer possessions with >= 3 decision frames
RNG = np.random.default_rng(42)  # seeded for reproducibility

OUT_PATH = os.path.join(EXPORT_DIR, "possessions_stream.json")


def is_clean_outcome(outcome):
    """A 'clean' outcome is a made/missed shot or a completed pass sequence
    (NOT a turnover). Mirrors edd.outcome_of's type vocabulary."""
    return outcome["type"] in ("shot", "pass_sequence_end")


def build_one_possession(test_poss, pi, si, row_of, duel_actions, duel_qall,
                         players):
    """Serialize a single possession into the EXACT possessions.json schema,
    reusing edd.frame_payload / edd.outcome_of, with category='stream' and a
    minimal (outcome-only) summary. `si` is the committing decision frame."""
    poss = test_poss[pi]
    dp = poss[si]
    r = row_of[(pi, si)]
    q = duel_qall[r]
    agent_a = int(duel_actions[r])
    player_a = int(dp.get("action", 1))

    frames = [edd.frame_payload(d) for d in poss]
    entity_ids = [int(dp.get("ball_handler_player_id", 0))] + \
                 [int(t) for t in dp.get("teammate_player_ids", [0, 0, 0, 0])]
    outcome = edd.outcome_of(poss)

    def name_of(compact_id):
        return players.get(str(int(compact_id)), {}).get(
            "name", f"Player #{compact_id}")

    bh_name = name_of(entity_ids[0])

    # minimal summary: outcome only (no agent-vs-player editorializing)
    if outcome["type"] == "shot":
        otxt = ("made " if outcome["made"] else "missed ") + \
               ("3PT" if outcome["is_three"] else "2PT")
    elif outcome["type"] == "turnover":
        otxt = "turnover"
    else:
        otxt = "possession continued without a shot"
    summary = f"Outcome: {otxt}."

    return {
        "id": f"{poss[0].get('game_id','?')}_{pi}_{si}",
        "category": "stream",
        "game_id": poss[0].get("game_id", "?"),
        "n_frames": len(frames),
        "decision_frame": si,
        "ball_handler_compact_id": entity_ids[0],
        "ball_handler_name": bh_name,
        "entity_ids_network_order": entity_ids,        # [BH, tm1, tm2, tm3, tm4]
        "entity_names_network_order": [name_of(e) for e in entity_ids],
        "player_action": player_a,                     # 0=shoot, 1-4=pass
        "agent_action": agent_a,
        "agent_q_values": [round(float(v), 6) for v in q.tolist()],
        "outcome": outcome,
        "summary": summary,
        "frames": frames,                              # raw per-frame entity data
    }


def main():
    os.makedirs(EXPORT_DIR, exist_ok=True)
    device = torch.device("cpu")
    config = load_config(os.path.join(PROJECT_ROOT, "config.yaml"))

    print("=" * 70)
    print("EXPORT STREAM POSSESSIONS — nba-rl-sim")
    print("=" * 70)

    # --- read ids already in possessions.json (exclude these) ----------------
    curated_path = os.path.join(EXPORT_DIR, "possessions.json")
    excluded_pi = set()
    excluded_ids = set()
    with open(curated_path) as f:
        curated = json.load(f)
    for p in curated["possessions"]:
        excluded_ids.add(p["id"])
        # id == f"{game_id}_{pi}_{si}"; game_id carries no underscore.
        excluded_pi.add(int(p["id"].rsplit("_", 2)[1]))
    print(f"\n[1/5] possessions.json: {len(curated['possessions'])} curated "
          f"possessions to EXCLUDE ({len(excluded_pi)} unique possession idxs)")

    # --- load the 824 MB pickle ONCE (same remap as export_demo_data.py) -----
    print("\n[2/5] Loading processed_possessions.pkl (ONCE) ...")
    t0 = time.time()
    all_poss, raw_to_compact, load_s = edd.load_dataset_with_pid_remap(config)
    print(f"      {len(all_poss)} possessions, "
          f"{len([c for c in raw_to_compact.values() if c])} players, "
          f"{load_s:.1f}s")

    # --- players.json names (same source priority as export_demo_data.py) ----
    print("\n[3/5] Player names ...")
    players, _ = edd.build_player_names(raw_to_compact)

    # --- rebuild the EXACT same held-out test_poss ordering ------------------
    print("\n[4/5] Test set + Dueling greedy inference ...")
    games = edd.split_games(all_poss)
    with open(os.path.join(PROJECT_ROOT, "test_game_ids.json")) as f:
        test_gids = json.load(f)
    test_poss = [p for g in test_gids for p in games.get(g, [])]
    print(f"      test set: {len(test_gids)} games, {len(test_poss)} possessions")

    env = NBAShootOrPassEnv(test_poss, config, shot_model=None)
    states, index = edd.build_state_matrix(env, test_poss)
    row_of = {key: r for r, key in enumerate(index)}

    dueling = DuelingDQNAgent(config, device)
    dueling.load(os.path.join(PROJECT_ROOT, DUELING_WEIGHTS))
    dueling.online_net.eval()
    duel_actions, duel_qall = edd.forward_q(dueling.online_net, states, device)

    # --- rank eligible possessions -------------------------------------------
    # Eligibility: not excluded, committing frame is non-turnover (has a valid Q
    # row). Preference tiers (best first):
    #   tier 0: >= MIN_DECISION_FRAMES frames AND clean outcome
    #   tier 1: clean outcome (any frame count)
    #   tier 2: >= MIN_DECISION_FRAMES frames (any outcome)
    #   tier 3: everything else
    # Within a tier the random draw decides, so the set is RANDOM but stably
    # prefers the cleaner / longer possessions.
    eligible = []  # (tier, pi, si)
    for pi, poss in enumerate(test_poss):
        if pi in excluded_pi:
            continue
        si = edd.decision_frame_index(poss)
        dp = poss[si]
        if dp.get("turnover", False):
            continue
        if (pi, si) not in row_of:
            continue
        outcome = edd.outcome_of(poss)
        clean = is_clean_outcome(outcome)
        long_enough = len(poss) >= MIN_DECISION_FRAMES
        if long_enough and clean:
            tier = 0
        elif clean:
            tier = 1
        elif long_enough:
            tier = 2
        else:
            tier = 3
        eligible.append((tier, pi, si))

    n_tier0 = sum(1 for t, _, _ in eligible if t == 0)
    print(f"      eligible possessions: {len(eligible)} "
          f"(tier0 [>= {MIN_DECISION_FRAMES} frames + clean]: {n_tier0})")

    # Random draw within tiers: shuffle each tier independently, then take in
    # tier order until we hit the target. Seeded RNG -> reproducible.
    by_tier = {0: [], 1: [], 2: [], 3: []}
    for tier, pi, si in eligible:
        by_tier[tier].append((pi, si))
    selected = []
    for tier in (0, 1, 2, 3):
        bucket = by_tier[tier]
        order = RNG.permutation(len(bucket))
        for j in order:
            if len(selected) >= N_STREAM_TARGET:
                break
            selected.append(bucket[int(j)])
        if len(selected) >= N_STREAM_TARGET:
            break

    print(f"      selected {len(selected)} possessions for the stream")

    # --- serialize, then trim to fit the byte budget if needed ---------------
    print("\n[5/5] Serializing possessions_stream.json ...")

    def serialize(sel):
        out = [build_one_possession(test_poss, pi, si, row_of, duel_actions,
                                    duel_qall, players)
               for (pi, si) in sel]
        n_clean = sum(1 for p in out if is_clean_outcome(p["outcome"]))
        n_long = sum(1 for p in out if p["n_frames"] >= MIN_DECISION_FRAMES)
        payload = {
            "note": (
                "Random held-out TEST possessions for the nba-rl-sim 'stream' "
                "mode. Same per-frame raw entity schema as possessions.json "
                "(entity (x,y,vx,vy) in the env's basket-relative half-court "
                "frame + scalar context), so the app can recompute the 73 "
                "features and replay each possession. EXCLUDES the curated "
                "possessions in possessions.json. Q-values are the Dueling "
                "model's, in network order [shoot, pass_1..4]."),
            "model": ("dueling pbrs_lr1e4 "
                      "(results_v9/pbrs_lr1e4/dueling_dqn_weights.pth)"),
            "category": "stream",
            "rng_seed": 42,
            "excluded_curated_ids": sorted(excluded_ids),
            "counts": {
                "total": len(out),
                "clean_outcome": n_clean,
                "ge_min_decision_frames": n_long,
                "min_decision_frames": MIN_DECISION_FRAMES,
            },
            "possessions": out,
        }
        return payload

    payload = serialize(selected)
    with open(OUT_PATH, "w") as f:
        json.dump(payload, f)
    size = os.path.getsize(OUT_PATH)

    # If over budget, drop possessions from the END (the least-preferred tier
    # tail) and re-serialize until we fit. Re-serializing keeps counts honest.
    while size > MAX_BYTES and len(selected) > 1:
        # estimate how many to drop from average bytes/possession, drop >= 1
        avg = size / max(len(selected), 1)
        over = size - MAX_BYTES
        drop = max(1, int(np.ceil(over / avg)) + 1)
        selected = selected[: max(1, len(selected) - drop)]
        payload = serialize(selected)
        with open(OUT_PATH, "w") as f:
            json.dump(payload, f)
        size = os.path.getsize(OUT_PATH)
        print(f"      over budget -> trimmed to {len(selected)} "
              f"({size:,} B)")

    print("\n" + "=" * 70)
    print("DONE")
    print("=" * 70)
    print(f"  possessions_stream.json : {len(payload['possessions'])} possessions")
    print(f"  counts                  : {payload['counts']}")
    print(f"  file size               : {size:,} B  ({size/1024:.1f} KB, "
          f"{size/1024/1024:.3f} MB)")
    print(f"  budget                  : {int(MAX_BYTES):,} B "
          f"({MAX_BYTES/1024/1024:.2f} MB) -> "
          f"{'OK' if size <= MAX_BYTES else 'OVER'}")
    print(f"  path                    : {OUT_PATH}")
    print("=" * 70)

    env.close()
    return len(payload["possessions"]), size


if __name__ == "__main__":
    main()
