"""
run_beat2c.py
====================
Generates configs and runs the BEAT 2C experiment matrix: RL agents retrained
on the corrected v2 dataset with an outcome-grounded reward.

Clones run_v9_experiments.py (make_config + subprocess batch runner, batch_size=2).
Differences vs run_v9_experiments.py:
  (a) base config        = config_beat2c_base.yaml
  (b) make_config also FORCES environment.processed_data_path / shot_model_path
      and the outcome-grounded rewards keys (shoot_reward_mode, shoot_baseline_ppp,
      pass, turnover) before applying per-experiment changes
  (c) results dir        = results_beat2c/{name}
  (d) experiment matrix  = the 6 Beat 2C configs below (all 100000 episodes)

Results are saved in results_beat2c/{experiment_name}/ directories.

Usage:
    python run_beat2c.py
"""

import os
import yaml
import copy
import subprocess
import time
import json

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Load Beat 2C base config
with open(os.path.join(BASE_DIR, "config_beat2c_base.yaml")) as f:
    BASE_CONFIG = yaml.safe_load(f)

# Forced (non-negotiable) Beat 2C settings — applied in make_config BEFORE
# per-experiment changes so individual experiments can still override the
# reward mode / selectivity bar (e.g. the model ablation and sb090/sb110).
FORCE_ENVIRONMENT = {
    "processed_data_path": "processed_possessions_v2.pkl",
    "shot_model_path": "shot_probability_model_v2.pkl",
}
FORCE_REWARDS = {
    "shoot_reward_mode": "hybrid",
    "shoot_baseline_ppp": 1.0,
    "pass": 0.0,
    "turnover": 0.0,
}

# All experiments to run (all 100000 episodes)
EXPERIMENTS = [
    # --- Outcome-grounded retrains (hybrid reward, NBA-PPP bar = 1.0) ---
    {
        "name": "dueling_outcome",
        "agent": "dueling",
        "changes": {
            "rewards": {"shoot_reward_mode": "hybrid", "shoot_baseline_ppp": 1.0},
            "training": {"num_episodes": 100000},
        },
    },
    {
        "name": "dqn_outcome",
        "agent": "dqn",
        "changes": {
            "rewards": {"shoot_reward_mode": "hybrid", "shoot_baseline_ppp": 1.0},
            "training": {"num_episodes": 100000},
        },
    },
    {
        "name": "bcq_outcome",
        "agent": "bcq",
        "changes": {
            "cql": {"alpha": 0.1},
            "bcq": {"threshold": 0.3},
            "rewards": {"shoot_reward_mode": "hybrid", "shoot_baseline_ppp": 1.0},
            "training": {"num_episodes": 100000},
        },
    },
    # --- Reward-mode ablation ---
    {
        "name": "dueling_model",
        "agent": "dueling",
        "changes": {
            "rewards": {"shoot_reward_mode": "model"},
            "training": {"num_episodes": 100000},
        },
    },
    # --- Selectivity-bar ablation ---
    {
        "name": "dueling_sb090",
        "agent": "dueling",
        "changes": {
            "rewards": {"shoot_baseline_ppp": 0.9},
            "training": {"num_episodes": 100000},
        },
    },
    {
        "name": "dueling_sb110",
        "agent": "dueling",
        "changes": {
            "rewards": {"shoot_baseline_ppp": 1.1},
            "training": {"num_episodes": 100000},
        },
    },
]


def make_config(experiment):
    """Create experiment-specific config."""
    cfg = copy.deepcopy(BASE_CONFIG)

    # Force Beat 2C environment + reward settings BEFORE per-experiment changes
    cfg.setdefault("environment", {}).update(FORCE_ENVIRONMENT)
    cfg.setdefault("rewards", {}).update(FORCE_REWARDS)

    # Apply changes (these may override the forced reward mode / bar)
    for section, values in experiment["changes"].items():
        if section not in cfg:
            cfg[section] = {}
        cfg[section].update(values)

    # Set results directory
    rdir = f"results_beat2c/{experiment['name']}"
    agent = experiment["agent"]

    if agent == "dueling":
        cfg["dueling"]["results_dir"] = rdir
        cfg["dueling"]["model_save"] = f"{rdir}/dueling_dqn_weights.pth"
        cfg["dueling"]["training_history"] = f"{rdir}/training_history.json"
        cfg["dueling"]["plots_dir"] = f"{rdir}/plots"
    elif agent == "bcq":
        if "bcq" not in cfg:
            cfg["bcq"] = {}
        cfg["bcq"]["results_dir"] = rdir
        cfg["bcq"]["model_save"] = f"{rdir}/bcq_weights.pth"
        cfg["bcq"]["training_history"] = f"{rdir}/training_history.json"
        cfg["bcq"]["plots_dir"] = f"{rdir}/plots"
    else:
        cfg["training"]["results_dir"] = rdir
        cfg["paths"]["model_save"] = f"{rdir}/dqn_weights.pth"
        cfg["paths"]["training_history"] = f"{rdir}/training_history.json"
        cfg["paths"]["plots_dir"] = f"{rdir}/plots"

    os.makedirs(rdir, exist_ok=True)
    os.makedirs(f"{rdir}/plots", exist_ok=True)

    config_path = f"config_beat2c_{experiment['name']}.yaml"
    with open(config_path, "w") as f:
        yaml.dump(cfg, f)

    return config_path


def run_batch(batch):
    """Run a batch of experiments in parallel, wait for all to finish."""
    processes = []
    for exp in batch:
        config_path = make_config(exp)
        cmd = f"venv/bin/python training_script.py --agent {exp['agent']} --config {config_path}"
        rdir = f"results_beat2c/{exp['name']}"
        log_path = f"{rdir}/stdout.log"

        print(f"  Launching: {exp['name']} ({exp['agent']})")
        p = subprocess.Popen(
            cmd, shell=True,
            stdout=open(log_path, "w"),
            stderr=subprocess.STDOUT,
        )
        processes.append((exp["name"], p, rdir))

    # Wait for all to finish
    for name, p, rdir in processes:
        p.wait()
        # Extract best EPSA from log
        best_epsa = "N/A"
        log_path = f"{rdir}/stdout.log"
        if os.path.exists(log_path):
            with open(log_path) as f:
                for line in f:
                    if "Best eval EPSA" in line:
                        best_epsa = line.strip().split(": ")[-1]
        print(f"  Done: {name} | Best EPSA: {best_epsa}")

    return processes


def main():
    print("=" * 60)
    print("BEAT 2C Experiment Matrix")
    print("=" * 60)
    print(f"Total experiments: {len(EXPERIMENTS)}")
    print()

    # Run in batches of 2 (to not overload the Mac)
    batch_size = 2
    results = {}

    for i in range(0, len(EXPERIMENTS), batch_size):
        batch = EXPERIMENTS[i:i + batch_size]
        batch_names = [e["name"] for e in batch]
        print(f"\nBatch {i // batch_size + 1}: {batch_names}")
        run_batch(batch)
        print()

    # Final summary
    print("\n" + "=" * 60)
    print("FINAL RESULTS")
    print("=" * 60)
    print(f"{'Name':<25} {'Agent':<10} {'Key Change':<25} {'Best EPSA':<12}")
    print("-" * 75)

    for exp in EXPERIMENTS:
        rdir = f"results_beat2c/{exp['name']}"
        log_path = f"{rdir}/stdout.log"
        best_epsa = "N/A"
        if os.path.exists(log_path):
            with open(log_path) as f:
                for line in f:
                    if "Best eval EPSA" in line:
                        best_epsa = line.strip().split(": ")[-1]
        change = str(list(exp["changes"].values())[0]) if exp["changes"] else "baseline"
        print(f"{exp['name']:<25} {exp['agent']:<10} {change:<25} {best_epsa:<12}")


if __name__ == "__main__":
    main()
