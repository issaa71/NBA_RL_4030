"""
beat2_pbpjoin.py — APPROACH "PBPJOIN" (Beat 2A repair).

Keep the current segmentation, but OVERWRITE each terminal shot's
`distance_to_basket` + `is_three_point_zone` with the ACTUAL shot values parsed
from the play-by-play, keyed by (game_id, eventnum). Recompute
`ball_handler_zone_fg_pct` from the corrected distance.

Usage:
  venv/bin/python beat2_pbpjoin.py --base eval_cache/reseg_base40_pbpjoin.pkl \
      --out eval_cache/reseg_B_pbpjoin.pkl
"""
import argparse, csv, os, pickle, re
import numpy as np

REPO = "/Users/issaahmed/Documents/School/AI4030/RL Project/NBA_Shot_Selection"
PBP = os.path.join(REPO, "pbp_2015_16.csv")
DIST_RE = re.compile(r"(\d+)'")


def dist_to_zone_index(distance_ft: float) -> int:
    if distance_ft < 5:   return 0
    elif distance_ft < 10: return 1
    elif distance_ft < 15: return 2
    elif distance_ft < 20: return 3
    elif distance_ft < 25: return 4
    elif distance_ft < 30: return 5
    else:                  return 6


def build_pbp_index():
    """{(game_int, eventnum): (dist or nan, is3)} from the PBP description."""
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
            elif re.search(r"layup|dunk|tip|putback", desc, re.I):
                d = 1.0
            else:
                d = np.nan
            is3 = 1 if "3PT" in desc else 0
            idx[(g, evn)] = (d, is3)
    return idx


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="eval_cache/reseg_base40_pbpjoin.pkl")
    ap.add_argument("--out", default="eval_cache/reseg_B_pbpjoin.pkl")
    args = ap.parse_args()

    base = os.path.join(REPO, args.base) if not os.path.isabs(args.base) else args.base
    out = os.path.join(REPO, args.out) if not os.path.isabs(args.out) else args.out

    poss = pickle.load(open(base, "rb"))
    idx = build_pbp_index()
    print(f"PBP index: {len(idx)} shot events; base: {len(poss)} possessions")

    # zone FG% table for recompute
    zfg_path = os.path.join(REPO, "player_zone_fg.pkl")
    player_zone_fg, league_avg_fg = {}, {0: 0.60, 1: 0.40, 2: 0.40, 3: 0.38,
                                         4: 0.35, 5: 0.35, 6: 0.25}
    if os.path.exists(zfg_path):
        player_zone_fg = pickle.load(open(zfg_path, "rb"))
        league_avg_fg = player_zone_fg.pop("__league_avg__", league_avg_fg)

    n_term = n_matched = n_dist_over = n_is3_over = n_nodist = 0
    for p in poss:
        term = p[-1]
        if term.get("action") != 0:
            continue
        n_term += 1
        g = term.get("game_id"); ev = term.get("eventnum")
        if g is None or ev is None:
            continue
        try:
            key = (int(g), int(ev))
        except Exception:
            continue
        if key not in idx:
            continue
        n_matched += 1
        pbp_dist, pbp_is3 = idx[key]
        # overwrite is3 always (PBP "3PT" is authoritative)
        if int(term.get("is_three_point_zone", 0)) != pbp_is3:
            n_is3_over += 1
        term["is_three_point_zone"] = int(pbp_is3)
        # overwrite distance when PBP gives one; else keep segmenter value as fallback
        if not np.isnan(pbp_dist):
            if abs(float(term.get("distance_to_basket", 0)) - pbp_dist) > 0.01:
                n_dist_over += 1
            term["distance_to_basket"] = round(float(pbp_dist), 2)
        else:
            n_nodist += 1
            # PBP had no distance: if it's a 3, snap fallback to >=23.75 so it's
            # consistent with is3; otherwise leave segmenter distance.
            if pbp_is3 and float(term.get("distance_to_basket", 0)) < 23.75:
                term["distance_to_basket"] = 24.0
        # recompute zone FG% from corrected distance
        d = float(term["distance_to_basket"])
        zone = dist_to_zone_index(d)
        shooter = term.get("shooter_player_id") or term.get("shooter")
        bh_fg = player_zone_fg.get(shooter, {}) if shooter else {}
        term["ball_handler_zone_fg_pct"] = round(
            float(bh_fg.get(zone, league_avg_fg.get(zone, 0.40))), 3)

    pickle.dump(poss, open(out, "wb"))
    print(f"terminals={n_term} matched={n_matched} "
          f"dist_overwritten={n_dist_over} is3_overwritten={n_is3_over} "
          f"no_pbp_dist={n_nodist}")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
