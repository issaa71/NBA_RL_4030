"""
predict_shot_quality.py — inference for the repaired NBA shot-quality model.

Loads the persisted artifact (eval_cache/shot_quality_model.pkl, written by `shot_quality.py --save`)
and scores P(make) for shots. Uses the SAME canonical featurizer as training (shot_quality.featurize_row),
so there is no train/serve skew.

Two entry points:
  - score_rows(rows, which="track")  -> np.ndarray P(make)
      `rows` are re-segmented shot dicts (resegment_v2.py schema). which="track" uses the deployable
      tracking-only model (no PBP text); which="best" additionally consumes pbp_dist / is3.
  - score_one(**features)            -> float
      Convenience for a single shot from raw fields (see RAW_FIELDS).

CLI smoke test:
  venv/bin/python predict_shot_quality.py            # scores 5 held-out shots both ways
"""
import os, sys, pickle
import numpy as np

REPO = "/Users/issaahmed/Documents/School/AI4030/RL Project/NBA_Shot_Selection"
os.chdir(REPO); sys.path.insert(0, REPO)

import shot_quality as SQ

ARTIFACT = os.path.join(REPO, "eval_cache", "shot_quality_model.pkl")
_ART = None


def load_artifact(path=ARTIFACT):
    global _ART
    if _ART is None:
        with open(path, "rb") as f:
            _ART = pickle.load(f)
    return _ART


def score_rows(rows, which="track"):
    """rows: list of re-segmented shot dicts. Returns P(make) array."""
    art = load_artifact()
    if which == "track":
        model, feats = art["track_model"], art["track_features"]
    elif which == "best":
        model, feats = art["best_model"], art["best_features"]
    else:
        raise ValueError("which must be 'track' or 'best'")
    X = SQ.matrix(rows, feats, skill_fn=None)
    return model.predict_proba(X)[:, 1]


# raw single-shot interface: provide what the tracking model needs (rel_x, rel_y give angle + is3_geom)
RAW_FIELDS = ["track_dist", "rel_x", "rel_y", "angle_deg", "contest", "ndef_within4", "ndef_within6",
              "contest_angle", "lane_dist", "shooter_speed", "speed_to_basket", "closing_speed",
              "shot_clock", "game_clock", "period"]


def score_one(which="track", **features):
    row = {k: features.get(k, np.nan) for k in RAW_FIELDS}
    row.setdefault("made", 0)
    return float(score_rows([row], which=which)[0])


def _smoke():
    art = load_artifact()
    print("artifact metrics (held-out test):")
    print(f"  TRACK-ONLY: AUC {art['test_metrics_track']['auc']:.3f}  "
          f"logloss {art['test_metrics_track']['logloss']:.4f}  ECE {art['test_metrics_track']['ece']:.4f}  "
          f"(calib {art['calibration']['track']})")
    print(f"  BEST:       AUC {art['test_metrics_best']['auc']:.3f}  "
          f"logloss {art['test_metrics_best']['logloss']:.4f}  ECE {art['test_metrics_best']['ece']:.4f}  "
          f"(calib {art['calibration']['best']})")
    # score a few held-out shots
    _, te = SQ.load_split()
    sample = te[:5]
    pt = score_rows(sample, "track"); pb = score_rows(sample, "best")
    print("\n  example held-out shots:")
    for r, a, b in zip(sample, pt, pb):
        print(f"    dist~{r.get('pbp_dist')}ft is3={r.get('is3')} contest={r.get('contest'):.1f} "
              f"made={r['made']}  P_track={a:.3f}  P_best={b:.3f}")


if __name__ == "__main__":
    _smoke()
