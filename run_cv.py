"""
run_cv.py — K-fold cross-validated RETRAINING of the 5 non-degenerate Beat-2C
configs, to test whether the skill-vs-trivial edge is robust to the train/test
BOUNDARY (not just test-set sampling). The cheap "eval on K random splits" is
statistically invalid here because the agents are trained on a fixed split, so
this retrains one agent per (config, fold).

For each fold k of CV_K (a seeded game shuffle inside load_and_preprocess_dataset):
  1. Refit a fold-LOCAL shot model on fold-k TRAIN games only, so the
     counterfactual-shoot reward (hybrid/model modes both use the model) is
     leak-free per fold — the same fix B2 applied to the single split.
  2. Train each of the 5 configs to CV_NUM_EP episodes on fold-k TRAIN games.
Evaluation (skill on each fold's held-out TEST games) is done by eval_cv.py.

Resumable: a (config, fold) whose training_history already has >= CV_NUM_EP
episodes is skipped. Trainings run in waves of CV_BATCH.

Env knobs (for smoke-testing a tiny run before the full ~12h job):
  CV_NUM_EP   (default 100000)   episodes per training
  CV_FOLDS    (default 0,1,2,3,4)
  CV_CONFIGS  (default all 5 names, comma-sep)
  CV_BATCH    (default 3)

Launch DETACHED so it survives the harness:
  venv/bin/python -c "import subprocess; subprocess.Popen(
      ['venv/bin/python','run_cv.py'], stdout=open('results_cv/cv.log','w'),
      stderr=subprocess.STDOUT, start_new_session=True)"
"""
import os, copy, json, subprocess, pickle
import numpy as np
import yaml
from sklearn.ensemble import GradientBoostingClassifier

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
os.chdir(BASE_DIR)

CV_K = 5
CV_SEED = 0
OUT = "results_cv"
NUM_EP = int(os.environ.get("CV_NUM_EP", "100000"))
BATCH = int(os.environ.get("CV_BATCH", "3"))
FOLDS = [int(x) for x in os.environ.get("CV_FOLDS", "0,1,2,3,4").split(",")]

with open("config_beat2c_base.yaml") as f:
    BASE = yaml.safe_load(f)

FORCE_ENV = {"processed_data_path": "processed_possessions_v2.pkl"}
FORCE_REW = {"shoot_reward_mode": "hybrid", "shoot_baseline_ppp": 1.0,
             "pass": 0.0, "turnover": 0.0}

# The 5 non-degenerate Beat-2C configs (bcq excluded — it collapsed to always-shoot).
ALL_CONFIGS = [
    ("dueling_sb110",   "dueling", {"rewards": {"shoot_baseline_ppp": 1.1}}),
    ("dqn_outcome",     "dqn",     {"rewards": {"shoot_reward_mode": "hybrid", "shoot_baseline_ppp": 1.0}}),
    ("dueling_outcome", "dueling", {"rewards": {"shoot_reward_mode": "hybrid", "shoot_baseline_ppp": 1.0}}),
    ("dueling_model",   "dueling", {"rewards": {"shoot_reward_mode": "model"}}),
    ("dueling_sb090",   "dueling", {"rewards": {"shoot_baseline_ppp": 0.9}}),
]
_only = os.environ.get("CV_CONFIGS")
CONFIGS = [c for c in ALL_CONFIGS if (not _only or c[0] in _only.split(","))]


def fold_shot_model(k):
    """Refit the 4-feature GBC on fold-k TRAIN games only -> path (leak-free reward)."""
    from environment import load_and_preprocess_dataset
    from utils import load_config
    c = load_config("config_beat2c_base.yaml")
    c["environment"].update({"cv_k": CV_K, "cv_fold": k, "cv_seed": CV_SEED})
    train_poss, _ = load_and_preprocess_dataset(c)
    X, y = [], []
    for p in train_poss:
        t = p[-1]
        if t["action"] != 0:
            continue
        X.append([t["distance_to_basket"], t["closest_defender_dist"],
                  t["is_three_point_zone"], t["ball_handler_zone_fg_pct"]])
        y.append(1 if t["shot_made"] else 0)
    X = np.array(X, np.float32); y = np.array(y, np.int32)
    m = GradientBoostingClassifier(n_estimators=100, max_depth=3, learning_rate=0.1,
                                   random_state=42, subsample=0.8).fit(X, y)
    path = f"{OUT}/shot_model_cv{CV_SEED}k{CV_K}_f{k}.pkl"
    pickle.dump(m, open(path, "wb"))
    print(f"[fold {k}] fold shot model on {len(y)} train shots -> {path}", flush=True)
    return path


def make_config(name, agent, changes, k, model_path):
    cfg = copy.deepcopy(BASE)
    cfg.setdefault("environment", {}).update(FORCE_ENV)
    cfg["environment"].update({"cv_k": CV_K, "cv_fold": k, "cv_seed": CV_SEED,
                               "shot_model_path": model_path})
    cfg.setdefault("rewards", {}).update(FORCE_REW)
    for sec, val in changes.items():
        cfg.setdefault(sec, {}).update(val)
    cfg["training"]["num_episodes"] = NUM_EP
    rdir = f"{OUT}/{name}_f{k}"
    os.makedirs(f"{rdir}/plots", exist_ok=True)
    if agent == "dueling":
        cfg["dueling"].update({"results_dir": rdir,
                               "model_save": f"{rdir}/dueling_dqn_weights.pth",
                               "training_history": f"{rdir}/training_history.json",
                               "plots_dir": f"{rdir}/plots"})
    else:
        cfg["training"]["results_dir"] = rdir
        cfg["paths"].update({"model_save": f"{rdir}/dqn_weights.pth",
                             "training_history": f"{rdir}/training_history.json",
                             "plots_dir": f"{rdir}/plots"})
    cpath = f"config_beat2c_cv_{name}_f{k}.yaml"
    yaml.dump(cfg, open(cpath, "w"))
    return cpath, rdir


def already_done(rdir):
    h = f"{rdir}/training_history.json"
    if not os.path.exists(h):
        return False
    try:
        d = json.load(open(h))
        return len(d.get("episode_rewards", [])) >= NUM_EP
    except Exception:
        return False


def main():
    os.makedirs(OUT, exist_ok=True)
    print(f"CV_K={CV_K} folds={FOLDS} configs={[c[0] for c in CONFIGS]} "
          f"NUM_EP={NUM_EP} BATCH={BATCH}", flush=True)

    # 1) per-fold leak-free shot models (only for folds we will run)
    model_paths = {k: fold_shot_model(k) for k in FOLDS}

    # 2) build the job list (skip already-converged ones for resumability)
    jobs, skipped = [], []
    for k in FOLDS:
        for name, agent, changes in CONFIGS:
            cpath, rdir = make_config(name, agent, changes, k, model_paths[k])
            if already_done(rdir):
                skipped.append(f"{name}_f{k}")
                continue
            jobs.append((f"{name}_f{k}", agent, cpath, rdir))
    print(f"jobs to run: {len(jobs)} | already done (skipped): {len(skipped)} {skipped}", flush=True)

    # 3) run in waves of BATCH
    for i in range(0, len(jobs), BATCH):
        batch = jobs[i:i + BATCH]
        procs = []
        for jobname, agent, cpath, rdir in batch:
            cmd = f"venv/bin/python training_script.py --agent {agent} --config {cpath}"
            log = open(f"{rdir}/stdout.log", "w")
            print(f"  wave {i // BATCH + 1}: launching {jobname}", flush=True)
            procs.append((jobname, subprocess.Popen(cmd, shell=True, stdout=log,
                                                    stderr=subprocess.STDOUT)))
        for jobname, p in procs:
            p.wait()
            print(f"  done {jobname} rc={p.returncode}", flush=True)
    print("ALL CV TRAININGS COMPLETE", flush=True)


if __name__ == "__main__":
    main()
