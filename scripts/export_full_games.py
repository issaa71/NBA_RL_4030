#!/usr/bin/env python3
"""Export a few FULL continuous games to static JSON for the portfolio web demo.

Reuses the original viewer's own pipeline (app.process_game) so the data AND the
baked per-frame agent decisions are identical to what the submitted app shows.
The browser will run its OWN live inference at runtime; the baked `agent` field
on eval frames is shipped ONLY as a parity fixture (`ev:1`) to prove the JS
reproduces the Python Q-values.

Output (one file per game) -> ~/Documents/nba-rl-sim/public/data/games/<gid>.json

Usage:
  python scripts/export_full_games.py 01.04.2016.CHA.at.GSW.7z [more.7z ...]
  python scripts/export_full_games.py            # uses DEFAULT_GAMES
"""
import sys, os, json, gzip, io

PROJECT_DIR = os.path.expanduser(
    "~/Documents/School/AI4030/RL Project/NBA_Shot_Selection"
)
os.chdir(PROJECT_DIR)            # so config.yaml / pbp / weights resolve
sys.path.insert(0, PROJECT_DIR)
import app                       # noqa: E402  (defines funcs; startup() NOT run on import)

DATA_DIR = os.path.expanduser(
    "~/Downloads/NBA-Player-Movements/data/2016.NBA.Raw.SportVU.Game.Logs"
)
OUT_DIR = os.path.expanduser("~/Documents/nba-rl-sim/public/data/games")
NATIVE_FPS = 25.0                # SportVU native rate (app.TIME_DELTA = 12/25)
# Ship ALL good frames (no downsample) so the browser reproduces Python's velocity
# EXACTLY: velocity at an eval frame uses the good frame 12 back (= deque[0], 0.48s).
# Bad frames (<10 players) are dropped on BOTH sides, so output index == Python's
# good-frame/deque index. `ev:1` marks the 2Hz eval frames.
PARITY_SAMPLE = 10               # keep every Nth eval frame in the parity fixture
VELOCITY_BACK = 12               # good frames back for velocity (app FRAME_BUFFER_SIZE-1)

# 6 marquee GSW-anchored 2015-16 games (Curry-heavy, recognizable opponents/stars).
DEFAULT_GAMES = [
    "12.25.2015.CLE.at.GSW.7z",   # Christmas — Finals rematch (Curry vs LeBron)
    "01.18.2016.GSW.at.CLE.7z",   # the rematch @ Cleveland
    "11.24.2015.LAL.at.GSW.7z",   # Kobe's last season
    "12.11.2015.GSW.at.BOS.7z",   # 2OT classic @ Boston
    "01.20.2016.GSW.at.CHI.7z",   # @ Chicago (Butler)
    "01.04.2016.CHA.at.GSW.7z",   # validated baseline
]


def gz_size(obj) -> int:
    buf = io.BytesIO()
    with gzip.GzipFile(fileobj=buf, mode="wb", compresslevel=9) as g:
        g.write(json.dumps(obj, separators=(",", ":")).encode())
    return buf.tell()


def export_game(filename, agent, device, pid_map):
    path = os.path.join(DATA_DIR, filename)
    if not os.path.exists(path):
        print(f"  SKIP (missing): {filename}")
        return None
    game_json = app.load_game_7z(path)
    events = game_json.get("events", [])
    if not events:
        print(f"  SKIP (no events): {filename}")
        return None
    home_id = events[0]["home"]["teamid"]
    visitor_id = events[0]["visitor"]["teamid"]

    result = app.process_game(game_json, agent, device, pid_map)
    frames = result["frames"]
    info = result["game_info"]

    # Per-half attacking direction (process_game computes internally but doesn't return it).
    seen, all_moments = set(), []
    for ev in events:
        for m in ev.get("moments", []):
            if m[1] not in seen:
                seen.add(m[1])
                all_moments.append(m)
    all_moments.sort(key=lambda m: m[1])
    home_attacks_right_h1 = bool(
        app.determine_direction_from_settled_possessions(all_moments, home_id, visitor_id)
    )

    # All good frames, no downsample. Positions/ball/shot-clock are shipped at FULL precision
    # (NOT process_game's rounded frame dict) so the browser's teammate sort + features match
    # build_state's full-precision inputs EXACTLY (rounding flips near-tie teammate order ->
    # permuted pass Q-values). `frames` (from process_game) is 1:1 with `all_moments`, so we zip
    # them: positions come from the raw moment, agent decisions/scores from `fr`.
    out_frames, parity, n_drop, j = [], [], 0, -1
    for idx, (moment, fr) in enumerate(zip(all_moments, frames)):
        if fr is None:
            n_drop += 1
            continue
        j += 1
        ball = moment[5][0]
        players_raw = moment[5][1:]
        of = {
            "q": moment[0],
            "gc": round(moment[2], 1),               # display only (not a feature)
            # Ship the RAW shot clock incl. null. build_state's FEATURE defaults a missing clock
            # to 24 (app.py:372) while the display used 0 — keep null so the browser can do both.
            "sc": moment[3],
            "b": [ball[2], ball[3]],                 # full precision
            "p": [[p[1], p[2], p[3]] for p in players_raw],   # [nbaId, x, y] full precision
            "hs": fr["hs"], "as": fr["as"],
        }
        if idx % app.AGENT_SAMPLE_RATE == 0 and fr.get("agent"):
            of["ev"] = 1
            k = idx // app.AGENT_SAMPLE_RATE          # eval-frame counter
            if k % PARITY_SAMPLE == 0:
                a = fr["agent"]
                parity.append({"i": j, "bh": a["bh"], "action": a["action"], "qv": a["qv"]})
        out_frames.append(of)

    out = {
        "game_id": game_json.get("gameid", "0"),
        "file": filename,
        "home": info["home"], "away": info["away"],
        "players": info["players"],
        "home_attacks_right_h1": home_attacks_right_h1,
        "home_id": home_id, "away_id": visitor_id,
        "fps": NATIVE_FPS,
        "velocity_back": VELOCITY_BACK,
        "n_frames": len(out_frames),
        "frames": out_frames,
    }
    parity_out = {"game_id": out["game_id"], "samples": parity}
    print(
        f"  {filename}: {len(out_frames)} frames @ {out['fps']}fps, "
        f"{len(parity)} parity samples, {n_drop} dropped(<10p) | "
        f"raw {len(json.dumps(out))/1e6:.2f}MB gz {gz_size(out)/1e6:.2f}MB | "
        f"{info['away']['abbr']}@{info['home']['abbr']} dir(home_right_h1={home_attacks_right_h1})"
    )
    return out, parity_out


def main():
    games = sys.argv[1:] or DEFAULT_GAMES
    os.makedirs(OUT_DIR, exist_ok=True)
    print("Loading agent (dueling, pbrs_lr1e4) + pid_map ...")
    agent, device = app.load_agent("dueling")
    pid_map = app.load_pid_map()
    print(f"pid_map: {len(pid_map)} players. Exporting {len(games)} game(s) to {OUT_DIR}\n")

    index = []
    for fn in games:
        res = export_game(fn, agent, device, pid_map)
        if res is None:
            continue
        out, parity_out = res
        gid = out["game_id"]
        with open(os.path.join(OUT_DIR, f"{gid}.json"), "w") as f:
            json.dump(out, f, separators=(",", ":"))
        with open(os.path.join(OUT_DIR, f"{gid}.parity.json"), "w") as f:
            json.dump(parity_out, f, separators=(",", ":"))
        index.append({
            "game_id": gid, "file": f"{gid}.json",
            "home": out["home"]["abbr"], "away": out["away"]["abbr"],
            "home_name": out["home"]["name"], "away_name": out["away"]["name"],
            "n_frames": out["n_frames"],
        })
    if index:
        with open(os.path.join(OUT_DIR, "index.json"), "w") as f:
            json.dump({"games": index}, f, indent=2)
        print(f"\nWrote {len(index)} game(s) + parity fixtures + index.json")


if __name__ == "__main__":
    main()
