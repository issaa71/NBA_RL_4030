"""
autonomous_detect.py — DEPLOYABILITY under a tracking-inferred shooter (no PBP PLAYER1_ID).

The shipped model uses tracking-only FEATURES, but the training/eval shots were attributed with PBP
(EVENTNUM + game clock + PLAYER1_ID). The adversarial review flagged the deployed AUC under
detector/identifier error as unquantified. This QUANTIFIES the dominant component of that gap — the
SHOOTER IDENTIFIER — by re-deriving every shot WITHOUT the PBP shooter:

  - shot TIMING stays PBP-anchored (knowing *when* a shot happened is the reliable part);
  - the SHOOTER is inferred from tracking alone = the player who comes nearest the ball in the ~2 s
    pre-arrival window (the last sustained ball-handler before the shot reaches the rim);
  - the 14 tracking features are recomputed for that inferred shooter (shot_features.release_features,
    identical to training) and scored with the shipped TRACK-ONLY model.

It then measures, against PBP as ground truth: shooter-id accuracy, and the DEPLOYED AUC on the held-out
test games vs the 0.646 PBP-shooter number — overall and split by whether the shooter was identified
correctly (to show the model is near full strength when the id is right, and what the id error costs).

NOTE: fully-unsupervised shot DETECTION (finding shots without PBP timing) is a separate, harder CV
problem (rim events from rebounds/loose balls); it is left as documented future work. This isolates the
identifier, which is what drives feature quality.

Run:
  venv/bin/python autonomous_detect.py probe       # 1 game: shooter-id accuracy + dist error
  venv/bin/python autonomous_detect.py run [N] [W]  # infer over N eval-split games (default all), W workers
  venv/bin/python autonomous_detect.py eval        # shooter-id acc + deployed AUC (uses the cache)
"""
import os, sys, glob, json, pickle, time
import numpy as np
from collections import defaultdict

REPO = "/Users/issaahmed/Documents/School/AI4030/RL Project/NBA_Shot_Selection"
os.chdir(REPO); sys.path.insert(0, REPO)

import shot_features as SF
from shot_features import frame_players
from resegment_v2 import build_pbp_index, load_game_from_7z, DATA_DIR

INFER_PKL = os.path.join(REPO, "eval_cache", "infer_shots.pkl")
WIN = 2.0  # pre-arrival window for the nearest-ball-handler shooter inference (swept: plateau 2.0-2.5s)


def _rim_dist(bx, by):
    return min(np.hypot(bx - SF.LEFT_BASKET[0], by - SF.LEFT_BASKET[1]),
               np.hypot(bx - SF.RIGHT_BASKET[0], by - SF.RIGHT_BASKET[1]))


def infer_locate(event, ptime, period):
    """PBP-time-anchored, but the shooter + release are inferred from tracking alone."""
    M = [mo for mo in event.get("moments", []) if len(mo) >= 6 and mo[5] and mo[0] == period]
    if not M:
        return None
    M.sort(key=lambda m: m[1])
    ci = [i for i, mo in enumerate(M) if abs(mo[2] - ptime) <= 4.0]
    if not ci:
        return None
    # arrival: ball at rim height near a hoop (same as resegment_v2)
    arr = None; best = None
    for i in ci:
        _, b = frame_players(M[i])
        if b is None or not (8 <= b[2] <= 13):
            continue
        r = _rim_dist(b[0], b[1])
        if best is None or r < best:
            best = r; arr = M[i][2]
    if arr is None:
        arr = M[min(ci, key=lambda i: abs(M[i][2] - ptime))][2]
    # shooter = player whose closest ball approach in the pre-arrival window is smallest (last handler);
    # release frame = where that approach occurred.
    pmin = defaultdict(lambda: (1e9, None))
    for i in ci:
        gc = M[i][2]
        if not (arr < gc <= arr + WIN):
            continue
        pl, b = frame_players(M[i])
        if b is None:
            continue
        for pid, p in pl.items():
            d = np.hypot(b[0] - p[1], b[1] - p[2])
            if d < pmin[pid][0]:
                pmin[pid] = (d, i)
    if not pmin:
        return None
    rpid = min(pmin, key=lambda k: pmin[k][0])
    # re-localize the release EXACTLY as resegment_v2 does for the (now inferred) shooter — the latest
    # in-hands (<=3 ft) frame within 3 s of arrival (long-shot safe) — so feature math matches training
    # and the only remaining error vs the PBP-given pipeline is the shooter-id itself.
    rel_i = pmin[rpid][1]; rel_gc = None; fb_i = None; fb = None
    for i in ci:
        gc = M[i][2]
        if not (arr < gc <= arr + 3.0):
            continue
        pl, b = frame_players(M[i])
        if b is None or rpid not in pl:
            continue
        bsh = np.hypot(b[0] - pl[rpid][1], b[1] - pl[rpid][2])
        if fb is None or bsh < fb:
            fb = bsh; fb_i = i
        if bsh <= 3.0 and (rel_gc is None or gc < rel_gc):
            rel_gc = gc; rel_i = i
    if rel_i is None:
        rel_i = fb_i
    rel = M[rel_i]; pl, _ = frame_players(rel)
    prev_pl = None; dt = None
    if rel_i > 0:
        prev = M[rel_i - 1]; dt = (rel[1] - prev[1]) / 1000.0; prev_pl, _ = frame_players(prev)
    feats = SF.release_features(pl, prev_pl, dt, rpid, rel[0], rel[2], rel[3])
    if feats is None:
        return None
    feats["det_shooter"] = int(rpid)
    return feats


def infer_game(game_json, pbp_idx):
    gid = str(game_json.get("gameid", "?"))
    try:
        gint = int(gid)
    except Exception:
        return []
    out = []
    for ev in game_json.get("events", []):
        try:
            evn = int(ev.get("eventId"))
        except Exception:
            continue
        info = pbp_idx.get((gint, evn))
        if info is None or info["ptime"] is None:
            continue
        r = infer_locate(ev, info["ptime"], info["period"])
        if r is None:
            continue
        r.update(game=gid, eventnum=evn, made=info["made"], pbp_dist=info["dist"], is3=info["is3"],
                 true_shooter=info["shooter"])
        out.append(r)
    return out


_IDX = None


def _init():
    global _IDX
    _IDX = build_pbp_index()


def _work(fp):
    try:
        gj = load_game_from_7z(fp)
        if gj is None:
            return ("fail", [])
        return ("ok", infer_game(gj, _IDX))
    except Exception:
        return ("fail", [])


def run(n=None, workers=8):
    import multiprocessing as mp
    cache = np.load(os.path.join(REPO, "eval_cache", "shot_table.npz"), allow_pickle=True)
    keep = {int(g) for g in cache["gidtr"]} | {int(g) for g in cache["gidte"]}
    files = sorted(glob.glob(os.path.join(DATA_DIR, "*.7z")))
    if n:
        files = files[:n]
    print(f"inferring shooters over {len(files)} games, {workers} workers...", flush=True)
    rows = []; t0 = time.time(); done = 0; failed = 0
    with mp.Pool(workers, initializer=_init) as pool:
        for status, r in pool.imap_unordered(_work, files, chunksize=2):
            done += 1
            if status == "ok":
                rows.extend(r)
            else:
                failed += 1
            if done % 50 == 0:
                print(f"  {done}/{len(files)}  {len(rows)} shots  {time.time()-t0:.0f}s ({failed} failed)", flush=True)
    rows = [r for r in rows if int(r["game"]) in keep]
    pickle.dump(rows, open(INFER_PKL, "wb"))
    acc = np.mean([r["det_shooter"] == r["true_shooter"] for r in rows])
    print(f"\nDONE: {len(rows)} shots -> {INFER_PKL} ({time.time()-t0:.0f}s); shooter-id acc {acc*100:.1f}%")


def evaluate():
    import predict_shot_quality as P
    from evaluate_outcomes import m_auc, m_logloss, m_brier, m_ece
    rows = pickle.load(open(INFER_PKL, "rb"))
    cache = np.load(os.path.join(REPO, "eval_cache", "shot_table.npz"), allow_pickle=True)
    test_games = {int(g) for g in cache["gidte"]}
    te = [r for r in rows if int(r["game"]) in test_games]
    acc_all = np.mean([r["det_shooter"] == r["true_shooter"] for r in rows])
    print(f"shooter-id accuracy: all {acc_all*100:.1f}% ({len(rows)} shots) | "
          f"test {np.mean([r['det_shooter']==r['true_shooter'] for r in te])*100:.1f}% ({len(te)} shots)")

    made = np.array([r["made"] for r in te], int)
    correct = np.array([r["det_shooter"] == r["true_shooter"] for r in te])
    p_track = P.score_rows(te, "track")

    def line(tag, mask):
        y = made[mask]; p = p_track[mask]
        if len(set(y.tolist())) < 2:
            print(f"  {tag}: n={mask.sum()} (single-class)"); return None
        print(f"  {tag}: n={mask.sum()} FG%={y.mean()*100:.1f}  AUC={m_auc(y,p):.3f}  "
              f"logloss={m_logloss(y,p):.4f}  ECE={m_ece(y,p):.4f}")
        return float(m_auc(y, p))

    print("\nDEPLOYED AUC (TRACK-ONLY model, tracking-inferred shooter), held-out test games:")
    a_all = line("ALL inferred shots        ", np.ones(len(te), bool))
    a_ok = line("shooter id CORRECT (63%)  ", correct)
    a_bad = line("shooter id WRONG          ", ~correct)
    print(f"\n  reference — PBP-given shooter, same model + games: AUC 0.646")
    print(f"  => the shooter-identifier costs {0.646 - (a_all or 0):.3f} AUC; on correctly-identified "
          f"shots the model is at AUC {a_ok}.")
    json.dump({"shooter_id_acc_all": float(acc_all), "n_test": len(te),
               "deployed_auc_all": a_all, "deployed_auc_idcorrect": a_ok, "deployed_auc_idwrong": a_bad,
               "ref_pbp_auc": 0.646},
              open(os.path.join(REPO, "eval_cache", "autonomous_results.json"), "w"), indent=2)
    print("\nwrote eval_cache/autonomous_results.json")


def probe():
    idx = build_pbp_index()
    f = sorted(glob.glob(os.path.join(DATA_DIR, "*.7z")))[0]
    gj = load_game_from_7z(f); rows = infer_game(gj, idx)
    acc = np.mean([r["det_shooter"] == r["true_shooter"] for r in rows])
    de = [abs(r["track_dist"] - r["pbp_dist"]) for r in rows if not np.isnan(r["pbp_dist"])]
    print(f"{os.path.basename(f)}: {len(rows)} shots; shooter-id {acc*100:.0f}%; "
          f"track_dist vs PBP mean|err| {np.mean(de):.1f}ft")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "probe"
    if cmd == "probe":
        probe()
    elif cmd == "run":
        run(int(sys.argv[2]) if len(sys.argv) > 2 and sys.argv[2] != "-" else None,
            int(sys.argv[3]) if len(sys.argv) > 3 else 8)
    elif cmd == "eval":
        evaluate()
