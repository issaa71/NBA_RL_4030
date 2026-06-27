#!/usr/bin/env python3
"""rebake_parity.py — re-bake the live-game parity fixtures with the VERIFIED
results_beat2c agent, WITHOUT the raw .7z (which is gone).

The shipped `~/Documents/nba-rl-sim/public/data/games/<gid>.json` frames are the
full-precision good-frame sequence the browser already reproduces exactly. Each
`<gid>.parity.json` sample is at a fixed good-frame index `i`; the agent decision
there depends only on frame i's state + the velocity reference (frame i-12). So
we re-score the agent at every EXISTING sample index (keeping `i` identical →
guaranteed alignment with the frames + live-parity.test.ts), reusing the exact
`app.build_state` + per-frame attacking-direction logic from `app.process_game`.

Agent = results_beat2c/dueling_outcome (matches model_weights.dueling.json that
scripts/export_demo_data.py exports). Run AFTER copying the regenerated
model_weights/golden into nba-rl-sim, then `npm test` is the oracle.
"""
import os, sys, json
import numpy as np
import torch

PROJECT_DIR = os.path.expanduser("~/Documents/School/AI4030/RL Project/NBA_Shot_Selection")
os.chdir(PROJECT_DIR)
sys.path.insert(0, PROJECT_DIR)
import app                                   # noqa: E402
from utils import load_config, get_device    # noqa: E402
from dueling_dqn_agent import DuelingDQNAgent  # noqa: E402

GAMES_DIR = os.path.expanduser("~/Documents/nba-rl-sim/public/data/games")
DUELING_WEIGHTS = "results_beat2c/dueling_outcome/dueling_dqn_weights.pth"
VELOCITY_BACK = 12


def attacking_right(frame, players_team, home_id, home_right_h1):
    """Replicate app.process_game lines 672-689: offensive team = team of the
    player closest to the ball; direction locked per half."""
    ball = np.array(frame["b"])
    best_tid, best_d = None, 1e9
    for pid, x, y in frame["p"]:
        d = np.linalg.norm(np.array([x, y]) - ball)
        if d < best_d:
            best_d = d
            best_tid = players_team.get(str(pid), home_id)
    off = best_tid if best_tid is not None else home_id
    q = frame["q"]
    if off == home_id:
        return home_right_h1 if q <= 2 else (not home_right_h1)
    return (not home_right_h1) if q <= 2 else home_right_h1


def hc_positions(frame, ar):
    """{pid: half-court np.array} — matches process_game's velocity-buffer build."""
    return {pid: np.array(app.normalize_to_half_court(x, y, ar))
            for pid, x, y in frame["p"]}


def reconstruct_moment(frame, players_team, home_id):
    """Raw SportVU moment in the exact shape app.build_state parses:
    [q, ts, gc, sc, None, [ball_row, *player_rows]] with full-precision coords."""
    bx, by = frame["b"]
    ball_row = [-1, -1, float(bx), float(by), 0.0]
    player_rows = [[players_team.get(str(pid), home_id), pid, float(x), float(y), 0.0]
                   for pid, x, y in frame["p"]]
    return [frame["q"], 0, frame.get("gc"), frame.get("sc"), None,
            [ball_row, *player_rows]]


def rebake_game(gid, agent, device, pid_map):
    gpath = os.path.join(GAMES_DIR, f"{gid}.json")
    ppath = os.path.join(GAMES_DIR, f"{gid}.parity.json")
    g = json.load(open(gpath))
    frames = g["frames"]
    home_id = g["home_id"]
    home_right_h1 = g["home_attacks_right_h1"]
    players_team = {pid: info["team"] for pid, info in g["players"].items()}
    old = json.load(open(ppath))
    samples = old["samples"]

    new_samples, none_cnt = [], 0
    for s in samples:
        i = s["i"]
        fr = frames[i]
        ar = attacking_right(fr, players_team, home_id, home_right_h1)
        prev = None
        if i - VELOCITY_BACK >= 0:
            pf = frames[i - VELOCITY_BACK]
            prev = hc_positions(pf, attacking_right(pf, players_team, home_id, home_right_h1))
        moment = reconstruct_moment(fr, players_team, home_id)
        state_t, info = app.build_state(moment, prev, ar, pid_map, device)
        if state_t is None or info is None:
            # Should not happen at a frame that had a sample; keep the slot honest.
            none_cnt += 1
            new_samples.append({"i": i, "bh": s["bh"], "action": s["action"], "qv": s["qv"]})
            continue
        with torch.no_grad():
            q_vals = agent.online_net(state_t).cpu().numpy()[0]
        action = int(np.argmax(q_vals))
        new_samples.append({
            "i": i, "bh": info["bh"], "action": action,
            "qv": [round(float(q), 3) for q in q_vals],
        })
    json.dump({"game_id": old.get("game_id", gid), "samples": new_samples},
              open(ppath, "w"), separators=(",", ":"))
    print(f"  {gid}: re-baked {len(new_samples)} samples ({none_cnt} build_state-None kept)")


def main():
    config = load_config(os.path.join(PROJECT_DIR, "config_beat2c_base.yaml"))
    device = get_device()
    agent = DuelingDQNAgent(config, device)
    agent.load(os.path.join(PROJECT_DIR, DUELING_WEIGHTS))
    pid_map = app.load_pid_map()
    print(f"Loaded dueling agent from {DUELING_WEIGHTS}; pid_map={len(pid_map)}")
    gids = sorted(f[:-len(".parity.json")] for f in os.listdir(GAMES_DIR)
                  if f.endswith(".parity.json"))
    print(f"Re-baking {len(gids)} games: {gids}")
    for gid in gids:
        rebake_game(gid, agent, device, pid_map)
    print("DONE — re-baked parity fixtures with verified agent.")


if __name__ == "__main__":
    main()
