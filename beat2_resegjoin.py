"""
beat2_resegjoin.py — RESEGJOIN approach.

Overwrite each terminal shot's distance_to_basket / is_three_point_zone using the
already-VALIDATED supervised shot table (eval_cache/reseg_shots_v3.pkl), keyed by
(game_id, eventnum). The reseg table is release-localized (track_dist == release
distance, is3 == geometric is3 at release; <5% >30ft, corr 0.82 vs PBP).

Fallback: if a terminal shot has no reseg match, parse distance/is3 from PBP
description ("NN'" + "3PT"). Reports reseg match coverage %.

Usage:
  venv/bin/python beat2_resegjoin.py --base eval_cache/reseg_base40b.pkl \
      --reseg eval_cache/reseg_shots_v3.pkl --out eval_cache/reseg_C_resegjoin.pkl
"""
import argparse, pickle, re, os
import pandas as pd

REPO = "/Users/issaahmed/Documents/School/AI4030/RL Project/NBA_Shot_Selection"


def norm_game(g):
    try:
        return str(int(g)).zfill(10)
    except Exception:
        return str(g)


def build_reseg_index(reseg_path):
    rows = pickle.load(open(reseg_path, "rb"))
    idx = {}
    for r in rows:
        g = norm_game(r["game"])
        try:
            ev = int(r["eventnum"])
        except Exception:
            continue
        td = r.get("track_dist")
        is3 = r.get("is3")
        if td is None or (isinstance(td, float) and td != td):
            continue
        idx[(g, ev)] = (float(td), int(is3))
    return idx


def build_pbp_index(pbp_path):
    pbp = pd.read_csv(
        pbp_path,
        usecols=lambda c: c.upper() in
        {"GAME_ID", "EVENTNUM", "EVENTMSGTYPE", "HOMEDESCRIPTION",
         "VISITORDESCRIPTION", "NEUTRALDESCRIPTION"})
    pbp.columns = [c.upper() for c in pbp.columns]
    idx = {}
    dist_re = re.compile(r"(\d+)'")
    for r in pbp.itertuples(index=False):
        desc = " ".join(str(getattr(r, c, "") or "") for c in
                        ("HOMEDESCRIPTION", "VISITORDESCRIPTION", "NEUTRALDESCRIPTION"))
        is3 = 1 if "3PT" in desc else 0
        m = dist_re.search(desc)
        if m:
            dist = float(m.group(1))
        else:
            # layup/dunk with no distance token -> rim
            dist = 1.0 if any(k in desc for k in ("Layup", "Dunk", "Tip", "Alley")) else None
        g = norm_game(r.GAME_ID)
        idx[(g, int(r.EVENTNUM))] = (dist, is3)
    return idx


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="eval_cache/reseg_base40b.pkl")
    ap.add_argument("--reseg", default="eval_cache/reseg_shots_v3.pkl")
    ap.add_argument("--pbp", default="pbp_2015_16.csv")
    ap.add_argument("--out", default="eval_cache/reseg_C_resegjoin.pkl")
    args = ap.parse_args()

    base = os.path.join(REPO, args.base) if not os.path.isabs(args.base) else args.base
    reseg = os.path.join(REPO, args.reseg) if not os.path.isabs(args.reseg) else args.reseg
    pbp = os.path.join(REPO, args.pbp) if not os.path.isabs(args.pbp) else args.pbp
    out = os.path.join(REPO, args.out) if not os.path.isabs(args.out) else args.out

    poss = pickle.load(open(base, "rb"))
    ridx = build_reseg_index(reseg)
    pidx = build_pbp_index(pbp)
    print(f"reseg index: {len(ridx)} rows | pbp index: {len(pidx)} rows | possessions: {len(poss)}")

    n_term = n_reseg = n_pbp = n_none = 0
    for p in poss:
        t = p[-1]
        if t.get("action") != 0:
            continue
        n_term += 1
        g = norm_game(t.get("game_id"))
        ev = t.get("eventnum")
        if ev is None:
            n_none += 1
            continue
        try:
            ev = int(ev)
        except Exception:
            n_none += 1
            continue
        key = (g, ev)
        if key in ridx:
            td, is3 = ridx[key]
            t["distance_to_basket"] = round(td, 2)
            t["is_three_point_zone"] = int(is3)
            t["dist_source"] = "reseg"
            n_reseg += 1
        elif key in pidx and pidx[key][0] is not None:
            dist, is3 = pidx[key]
            t["distance_to_basket"] = round(dist, 2)
            t["is_three_point_zone"] = int(is3)
            t["dist_source"] = "pbp"
            n_pbp += 1
        else:
            t["dist_source"] = "orig"
            n_none += 1

    pickle.dump(poss, open(out, "wb"))
    cov = (n_reseg / n_term) if n_term else 0.0
    cov_any = ((n_reseg + n_pbp) / n_term) if n_term else 0.0
    print(f"terminal shots: {n_term}")
    print(f"  reseg-matched: {n_reseg} ({cov:.1%})")
    print(f"  pbp-fallback : {n_pbp} ({n_pbp/max(n_term,1):.1%})")
    print(f"  unmatched    : {n_none} ({n_none/max(n_term,1):.1%})")
    print(f"  any-coverage : {cov_any:.1%}")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
