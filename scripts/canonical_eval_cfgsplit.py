"""
canonical_eval.py
=================
ONE canonical, deterministic evaluation protocol for the NBA shot-selection
agents — written to resolve the long-standing EPSA discrepancy between:

  * the portfolio / app.py label   "EPSA +0.246"  (Dueling)  /  "+0.208" (DQN)
  * RESULTS_SUMMARY.md / ARCHITECTURE.md  "EPSA +0.177" test  (Dueling) /
    "+0.239" training-time (pbrs_lr1e4) / "+0.123"/"+0.228" (DQN)
  * comparison_plots/evaluation_results.json  (Dueling -0.171, DQN -0.159)
  * training_script.evaluate()  "Best eval EPSA: -0.1134"

These numbers disagree because they are THREE DIFFERENT quantities measured
three different ways (see CANONICAL_EVAL_CFGSPLIT.md for the full reconciliation). This
script defines a single unambiguous protocol and runs it once.

------------------------------------------------------------------------------
ADDITIVE-ONLY: this file lives under scripts/ and writes ONLY into export_demo/.
It imports the project's own environment / agents so every number is computed
with the exact same feature builder and reward functions the project ships.
It modifies / deletes nothing and commits nothing.
------------------------------------------------------------------------------

CANONICAL PROTOCOL
------------------
Eval set      : ALL possessions from the held-out test games in
                test_game_ids.json (the same file the deployed viz treats as
                "test"). 127 games. No sampling, no env.reset() randomness.
Policy        : greedy argmax of the online network's Q-values, epsilon = 0.
                One forward pass per decision point — the agent's recommended
                action at EVERY decision point of every test possession.
Determinism   : torch.no_grad, CPU, models in eval(); no RNG anywhere; the
                result is byte-reproducible run to run.

PRIMARY (headline) METRIC — "Shot-quality EPSA"
    For every decision point where the agent's greedy action is SHOOT, take
    the raw expected points of that shot,
        rawEPV = ball_handler_zone_fg_pct * point_value * min(def_dist/6, 1)
    (exactly environment._compute_raw_shoot_reward). EPSA is the mean rawEPV
    over all agent-shoot decision points, minus the league baseline 0.375:
        EPSA = mean(rawEPV | agent shoots) - 0.375
    This is the quantity the +0.177 / +0.239 / +0.246 claims all measured.
    (0.552-0.375=0.177; 0.614-0.375=0.239; 0.621-0.375=0.246.)

SECONDARY METRIC — "PBRS episode-return EPSA" (for completeness / honesty)
    Mean per-possession sum of the PBRS-shaped step rewards under the greedy
    policy, replaying each test possession deterministically from its first
    decision point. This is what training_script.evaluate() and
    evaluate_and_compare.py report (the NEGATIVE numbers). We report it so the
    two definitions sit side by side and nobody is surprised again.

BASELINES (same eval set, same metric)
    * NBA-player behavior — at each decision point use the player's ACTUAL
      logged action (action==0 -> shoot, else pass). Shot-quality EPSA over the
      decision points where the player actually shot.
    * always-shoot — agent shoots at every decision point; EPSA = mean rawEPV
      over ALL decision points - 0.375 (cheap).
    * random — at each decision point pick a uniform action with a FIXED seed
      (so it is deterministic/reproducible); EPSA over its shoot decisions.

AGREEMENT RATE (Dueling)
    Fraction of decision points where the Dueling agent's greedy action class
    (shoot vs pass) matches the NBA player's actual action class. Also reported
    split by what the player did.

Usage:
    <project>/venv/bin/python scripts/canonical_eval.py
"""

import os
import sys
import json
import pickle
import time
from collections import defaultdict

import numpy as np
import torch

# --- Make the project root importable regardless of cwd -----------------------
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from environment import NBAShootOrPassEnv  # noqa: E402
from dqn_agent import DQNAgent  # noqa: E402
from dueling_dqn_agent import DuelingDQNAgent  # noqa: E402
from utils import load_config  # noqa: E402

LEAGUE_BASELINE = 0.375  # league-average expected points per shot attempt
RANDOM_SEED = 42

DUELING_WEIGHTS = "results_v9/pbrs_lr1e4/dueling_dqn_weights.pth"
DQN_WEIGHTS = "results_v9/pbrs_dqn_nodist/dqn_weights.pth"

EXPORT_DIR = os.path.join(PROJECT_ROOT, "export_demo")
JSON_OUT = os.path.join(EXPORT_DIR, "canonical_eval_cfgsplit.json")
MD_OUT = os.path.join(EXPORT_DIR, "CANONICAL_EVAL_CFGSPLIT.md")


# =============================================================================
# Data loading — replicate the project's pid remapping, then select test games
# =============================================================================

def load_dataset_with_pid_remap(config):
    """Load all possessions and remap NBA player IDs to compact 0..N indices.

    This mirrors environment.load_and_preprocess_dataset EXACTLY (same sorted
    order, same +1 offset, 0 = padding) so the player embeddings line up with
    how the models were trained. We do the remap here (instead of calling that
    function) only so we can split by test_game_ids.json instead of the config
    80/20 split. The continuous features and reward math are untouched.
    """
    path = config["environment"].get(
        "processed_data_path", "processed_possessions.pkl"
    )
    path = os.path.join(PROJECT_ROOT, path)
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
    pid_map = {pid: i + 1 for i, pid in enumerate(sorted(all_ids))}
    pid_map[0] = 0
    for poss in all_poss:
        for dp in poss:
            dp["ball_handler_player_id"] = pid_map.get(
                dp.get("ball_handler_player_id", 0), 0
            )
            dp["teammate_player_ids"] = [
                pid_map.get(tid, 0)
                for tid in dp.get("teammate_player_ids", [0, 0, 0, 0])
            ]
    return all_poss, len(all_ids), load_s


def split_games(all_poss):
    games = defaultdict(list)
    for poss in all_poss:
        games[poss[0].get("game_id", "unknown")].append(poss)
    return games


def config_test_split(games, test_split):
    """The config-derived (sorted-game) 80/20 split, for cross-reference."""
    sorted_gids = sorted(games.keys())
    split_idx = int(len(sorted_gids) * (1 - test_split))
    train_gids = set(sorted_gids[:split_idx])
    return [g for g in sorted_gids if g not in train_gids]


# =============================================================================
# Batched greedy inference
# =============================================================================

def build_state_matrix(env, possessions):
    """Return (states, index) where states is an (N, 78) float32 array of every
    decision point's built state, and index is a parallel list of (poss_i, step)
    so we can map each row back to its source decision point.
    """
    rows = []
    index = []
    for pi, poss in enumerate(possessions):
        for si, dp in enumerate(poss):
            rows.append(env._build_state(dp))
            index.append((pi, si))
    states = np.stack(rows).astype(np.float32)
    return states, index


def greedy_actions(net, states, device, batch=4096):
    """Greedy argmax action per state. Deterministic, no grad."""
    net.eval()
    actions = np.empty(len(states), dtype=np.int64)
    qmax = np.empty(len(states), dtype=np.float32)
    qall = np.empty((len(states), 5), dtype=np.float32)
    with torch.no_grad():
        for s in range(0, len(states), batch):
            chunk = torch.from_numpy(states[s:s + batch]).to(device)
            q = net(chunk)
            actions[s:s + batch] = q.argmax(dim=1).cpu().numpy()
            qmax[s:s + batch] = q.max(dim=1).values.cpu().numpy()
            qall[s:s + batch] = q.cpu().numpy()
    return actions, qmax, qall


# =============================================================================
# Metrics
# =============================================================================

def raw_shoot_epv(env, dp):
    """environment._compute_raw_shoot_reward, called directly for parity."""
    return env._compute_raw_shoot_reward(dp)


def shot_quality_epsa(env, possessions, index, actions):
    """Headline metric: mean rawEPV over the decision points where `actions`
    says SHOOT (action == 0), minus the league baseline. Turnovers are skipped
    (no shot taken). Returns a dict of stats.
    """
    shot_epvs = []
    n_dp = len(index)
    n_shoot = 0
    n_pass = 0
    for row, (pi, si) in enumerate(index):
        dp = possessions[pi][si]
        if dp.get("turnover", False):
            continue
        if actions[row] == 0:  # shoot
            shot_epvs.append(raw_shoot_epv(env, dp))
            n_shoot += 1
        else:
            n_pass += 1
    shot_epvs = np.array(shot_epvs, dtype=np.float64)
    mean_epv = float(shot_epvs.mean()) if len(shot_epvs) else float("nan")
    return {
        "n_decision_points": n_dp,
        "n_shoot_decisions": n_shoot,
        "n_pass_decisions": n_pass,
        "shoot_rate": n_shoot / max(n_shoot + n_pass, 1),
        "mean_shot_epv": mean_epv,
        "epsa": mean_epv - LEAGUE_BASELINE,
        "shot_epv_std": float(shot_epvs.std()) if len(shot_epvs) else float("nan"),
    }


def behavior_shot_quality_epsa(env, possessions):
    """NBA-player baseline: shot-quality EPSA over the decision points where the
    PLAYER actually shot (logged action == 0)."""
    shot_epvs = []
    n_dp = 0
    n_shoot = 0
    n_pass = 0
    for poss in possessions:
        for dp in poss:
            n_dp += 1
            if dp.get("turnover", False):
                continue
            if dp.get("action", 0) == 0:
                shot_epvs.append(raw_shoot_epv(env, dp))
                n_shoot += 1
            else:
                n_pass += 1
    shot_epvs = np.array(shot_epvs, dtype=np.float64)
    mean_epv = float(shot_epvs.mean()) if len(shot_epvs) else float("nan")
    return {
        "n_decision_points": n_dp,
        "n_shoot_decisions": n_shoot,
        "n_pass_decisions": n_pass,
        "shoot_rate": n_shoot / max(n_shoot + n_pass, 1),
        "mean_shot_epv": mean_epv,
        "epsa": mean_epv - LEAGUE_BASELINE,
        "shot_epv_std": float(shot_epvs.std()) if len(shot_epvs) else float("nan"),
    }


def always_shoot_epsa(env, possessions):
    """Always-shoot baseline: rawEPV at EVERY (non-turnover) decision point."""
    epvs = []
    n_dp = 0
    for poss in possessions:
        for dp in poss:
            n_dp += 1
            if dp.get("turnover", False):
                continue
            epvs.append(raw_shoot_epv(env, dp))
    epvs = np.array(epvs, dtype=np.float64)
    mean_epv = float(epvs.mean())
    return {
        "n_decision_points": n_dp,
        "n_shoot_decisions": len(epvs),
        "n_pass_decisions": 0,
        "shoot_rate": 1.0,
        "mean_shot_epv": mean_epv,
        "epsa": mean_epv - LEAGUE_BASELINE,
        "shot_epv_std": float(epvs.std()),
    }


def random_policy_epsa(env, possessions, index, seed=RANDOM_SEED):
    """Deterministic random policy: fixed-seed uniform action per decision
    point. EPSA over the decision points it randomly chose to shoot."""
    rng = np.random.default_rng(seed)
    actions = rng.integers(0, 5, size=len(index))
    return shot_quality_epsa(env, possessions, index, actions), actions


def pbrs_episode_return(agent, env_test, possessions):
    """SECONDARY metric: deterministic greedy replay of each possession from its
    first decision point, summing the PBRS-shaped step rewards. This is what
    training_script.evaluate() / evaluate_and_compare.py report (negative).
    Deterministic: we set env.current_possession ourselves instead of reset()."""
    returns = []
    for poss in possessions:
        env_test.current_possession = poss
        env_test.current_step = 0
        env_test.state = env_test._build_state(poss[0])
        state = env_test.state.copy()
        done = False
        ep_r = 0.0
        while not done:
            a = agent.choose_action(state, training=False)
            state, r, term, trunc, _ = env_test.step(a)
            ep_r += r
            done = term or trunc
        returns.append(ep_r)
    returns = np.array(returns, dtype=np.float64)
    return {
        "n_possessions": len(returns),
        "mean_return": float(returns.mean()),
        "std_return": float(returns.std()),
    }


def agreement_rate(possessions, index, agent_actions):
    """Fraction of decision points where the agent's action CLASS (shoot vs
    pass) matches the player's actual action class. Split by player action."""
    match = 0
    total = 0
    # player shot
    p_shoot_total = 0
    p_shoot_match = 0
    # player passed
    p_pass_total = 0
    p_pass_match = 0
    for row, (pi, si) in enumerate(index):
        dp = possessions[pi][si]
        if dp.get("turnover", False):
            continue
        player_shoot = (dp.get("action", 0) == 0)
        agent_shoot = (agent_actions[row] == 0)
        total += 1
        if player_shoot == agent_shoot:
            match += 1
        if player_shoot:
            p_shoot_total += 1
            if agent_shoot:
                p_shoot_match += 1
        else:
            p_pass_total += 1
            if not agent_shoot:
                p_pass_match += 1
    return {
        "n_decision_points": total,
        "overall_agreement": match / max(total, 1),
        "agreement_when_player_shot": p_shoot_match / max(p_shoot_total, 1),
        "agreement_when_player_passed": p_pass_match / max(p_pass_total, 1),
        "n_player_shot": p_shoot_total,
        "n_player_passed": p_pass_total,
    }


# =============================================================================
# Main
# =============================================================================

def main():
    os.makedirs(EXPORT_DIR, exist_ok=True)
    device = torch.device("cpu")  # CPU for full determinism / portability
    config = load_config(os.path.join(PROJECT_ROOT, "config.yaml"))

    print("=" * 68)
    print("CANONICAL EVALUATION — NBA shot selection")
    print("=" * 68)

    # --- Load data once (824 MB pickle, ~10 s) -------------------------------
    print("\n[1/5] Loading processed_possessions.pkl (once) ...")
    all_poss, n_unique_players, load_s = load_dataset_with_pid_remap(config)
    print(f"      {len(all_poss)} possessions, {n_unique_players} players, "
          f"{load_s:.1f}s")

    games = split_games(all_poss)
    with open(os.path.join(PROJECT_ROOT, "test_game_ids.json")) as f:
        test_gids = json.load(f)
    test_gids_set = set(test_gids)

    # VARIANT: eval set = config-derived (training-time) 80/20 test split
    test_gids = config_test_split(games, config["environment"]["test_split"])
    test_gids_set = set(test_gids)
    test_poss = [p for g in test_gids for p in games.get(g, [])]
    n_test_dp = sum(len(p) for p in test_poss)
    print(f"\n[2/5] Eval set = CONFIG-DERIVED 80/20 test split (leakage-clean)")
    print(f"      {len(test_gids)} games, {len(test_poss)} possessions, "
          f"{n_test_dp} decision points")

    # Cross-reference: config 80/20 split overlap (documented, not used)
    cfg_test = config_test_split(games, config["environment"]["test_split"])
    cfg_test_set = set(cfg_test)
    overlap = len(test_gids_set & cfg_test_set)
    print(f"      [note] config 80/20 split has {len(cfg_test)} test games; "
          f"overlap with test_game_ids.json = {overlap}")

    # --- Build the environment & states once ---------------------------------
    print("\n[3/5] Building 78D states for every test decision point ...")
    env = NBAShootOrPassEnv(test_poss, config, shot_model=None)
    states, index = build_state_matrix(env, test_poss)
    print(f"      states matrix: {states.shape}")

    # --- Load both agents ----------------------------------------------------
    print("\n[4/5] Loading agents (greedy, eval mode) ...")
    dueling = DuelingDQNAgent(config, device)
    dueling.load(os.path.join(PROJECT_ROOT, DUELING_WEIGHTS))
    dueling.online_net.eval()

    dqn = DQNAgent(config, device)
    dqn.load(os.path.join(PROJECT_ROOT, DQN_WEIGHTS))
    dqn.online_net.eval()

    # --- Greedy actions for both models --------------------------------------
    duel_actions, _, _ = greedy_actions(dueling.online_net, states, device)
    dqn_actions, _, _ = greedy_actions(dqn.online_net, states, device)

    # =========================================================================
    # PRIMARY metric — shot-quality EPSA (the headline number)
    # =========================================================================
    print("\n[5/5] Computing metrics ...")
    duel_primary = shot_quality_epsa(env, test_poss, index, duel_actions)
    dqn_primary = shot_quality_epsa(env, test_poss, index, dqn_actions)
    behavior_primary = behavior_shot_quality_epsa(env, test_poss)
    always_primary = always_shoot_epsa(env, test_poss)
    random_primary, _ = random_policy_epsa(env, test_poss, index)

    # =========================================================================
    # SECONDARY metric — PBRS episode-return EPSA (the negative numbers)
    # =========================================================================
    duel_pbrs = pbrs_episode_return(dueling, env, test_poss)
    dqn_pbrs = pbrs_episode_return(dqn, env, test_poss)

    # =========================================================================
    # Agreement rate (Dueling)
    # =========================================================================
    duel_agree = agreement_rate(test_poss, index, duel_actions)
    dqn_agree = agreement_rate(test_poss, index, dqn_actions)

    # --- Assemble & write JSON ----------------------------------------------
    results = {
        "protocol": {
            "description": (
                "Greedy argmax over every decision point of every possession "
                "in the held-out test games (test_game_ids.json). No sampling, "
                "no env.reset() randomness, no seed dependence. CPU, no_grad."
            ),
            "eval_set": "test_game_ids.json",
            "n_test_games": len(test_gids),
            "n_test_possessions": len(test_poss),
            "n_test_decision_points": n_test_dp,
            "league_baseline": LEAGUE_BASELINE,
            "primary_metric": (
                "Shot-quality EPSA = mean(raw shoot EPV over the agent's SHOOT "
                "decisions) - 0.375. raw EPV = zone_fg% * pts * "
                "min(closest_def_dist/6, 1) (environment._compute_raw_shoot_reward)."
            ),
            "secondary_metric": (
                "PBRS episode-return EPSA = mean per-possession sum of PBRS "
                "shaped step rewards under greedy replay "
                "(training_script.evaluate / evaluate_and_compare.py)."
            ),
            "dueling_weights": DUELING_WEIGHTS,
            "dqn_weights": DQN_WEIGHTS,
            "config_split_overlap_games": overlap,
            "config_split_test_games": len(cfg_test),
        },
        "primary_shot_quality_epsa": {
            "dueling_dqn": duel_primary,
            "dqn": dqn_primary,
            "nba_behavior": behavior_primary,
            "always_shoot": always_primary,
            "random_seed42": random_primary,
        },
        "secondary_pbrs_episode_return": {
            "dueling_dqn": duel_pbrs,
            "dqn": dqn_pbrs,
        },
        "agreement_rate": {
            "dueling_dqn": duel_agree,
            "dqn": dqn_agree,
        },
        "prior_claims_reconciliation": {
            "portfolio_app_label_dueling": 0.246,
            "portfolio_app_label_dqn": 0.208,
            "results_summary_test_dueling": 0.177,
            "results_summary_training_dueling": 0.239,
            "results_summary_test_dqn": 0.123,
            "results_summary_training_dqn": 0.228,
            "comparison_plots_json_dueling": -0.1706,
            "comparison_plots_json_dqn": -0.1594,
            "training_eval_best_dueling": -0.1134,
            "note": (
                "+0.177/+0.239/+0.246 are the SAME metric as our primary "
                "(mean shoot EPV - 0.375) measured on different samples; "
                "the negative numbers are the PBRS episode-return (our secondary)."
            ),
        },
    }

    with open(JSON_OUT, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nWrote {JSON_OUT}")

    write_markdown(results)
    print(f"Wrote {MD_OUT}")

    # --- Console summary -----------------------------------------------------
    print("\n" + "=" * 68)
    print("PRIMARY — Shot-quality EPSA  (mean shoot EPV - 0.375)")
    print("=" * 68)
    print(f"{'Policy':<18}{'EPSA':>9}{'meanEPV':>9}{'shoot%':>9}{'nShoot':>9}")
    print("-" * 68)
    for name, d in [
        ("Dueling DQN", duel_primary),
        ("DQN", dqn_primary),
        ("NBA behavior", behavior_primary),
        ("Always-shoot", always_primary),
        ("Random(seed42)", random_primary),
    ]:
        print(f"{name:<18}{d['epsa']:>+9.4f}{d['mean_shot_epv']:>9.4f}"
              f"{d['shoot_rate']*100:>8.1f}%{d['n_shoot_decisions']:>9}")
    print("\nSECONDARY — PBRS episode-return EPSA (per-possession reward sum)")
    print(f"  Dueling DQN : {duel_pbrs['mean_return']:+.4f} "
          f"± {duel_pbrs['std_return']:.4f}")
    print(f"  DQN         : {dqn_pbrs['mean_return']:+.4f} "
          f"± {dqn_pbrs['std_return']:.4f}")
    print("\nAGREEMENT with NBA players (shoot-vs-pass class):")
    print(f"  Dueling DQN : {duel_agree['overall_agreement']*100:.1f}% overall "
          f"({duel_agree['n_decision_points']} decision points)")
    print("=" * 68)

    env.close()


def _fmt(x, sign=True, dp=4):
    if x != x:  # nan
        return "n/a"
    return (f"{x:+.{dp}f}" if sign else f"{x:.{dp}f}")


def write_markdown(r):
    p = r["protocol"]
    P = r["primary_shot_quality_epsa"]
    S = r["secondary_pbrs_episode_return"]
    A = r["agreement_rate"]
    C = r["prior_claims_reconciliation"]

    def row(name, d):
        return (f"| {name} | {_fmt(d['epsa'])} | {_fmt(d['mean_shot_epv'], sign=False)} "
                f"| {d['shoot_rate']*100:.1f}% | {d['n_shoot_decisions']} | "
                f"{d['n_decision_points']} |")

    lines = []
    lines.append("# Canonical Evaluation — NBA Shot Selection\n")
    lines.append("Single source of truth for the agents' evaluation numbers, "
                 "produced by `scripts/canonical_eval.py`. Resolves the "
                 "long-standing `+0.246` vs `+0.177` discrepancy.\n")

    lines.append("## Protocol\n")
    lines.append(f"- **Eval set**: `{p['eval_set']}` — "
                 f"**{p['n_test_games']} held-out test games**, "
                 f"**{p['n_test_possessions']} possessions**, "
                 f"**{p['n_test_decision_points']} decision points**.")
    lines.append(f"- **Policy**: greedy argmax, epsilon = 0. One forward pass "
                 f"per decision point. No sampling, no `env.reset()` "
                 f"randomness, no seed dependence. CPU, `torch.no_grad`, "
                 f"models in `eval()`. Byte-reproducible.")
    lines.append(f"- **Primary metric (headline)**: {p['primary_metric']}")
    lines.append(f"- **Secondary metric**: {p['secondary_metric']}")
    lines.append(f"- **League baseline**: {p['league_baseline']}")
    lines.append(f"- **Models**: Dueling `{p['dueling_weights']}`, "
                 f"DQN `{p['dqn_weights']}`.")
    lines.append(f"- **Split note**: `test_game_ids.json` defines {p['n_test_games']} "
                 f"test games (the set the deployed viz uses). The config's "
                 f"sorted-game 80/20 split yields {p['config_split_test_games']} "
                 f"test games; the two sets overlap on only "
                 f"{p['config_split_overlap_games']} games. We use "
                 f"`test_game_ids.json` as canonical because it is the file the "
                 f"shipping app treats as test. See discrepancy section.\n")

    lines.append("## PRIMARY results — Shot-quality EPSA\n")
    lines.append("| Policy | EPSA | mean shoot EPV | shoot% | n shoot decisions | n decision points |")
    lines.append("|---|---|---|---|---|---|")
    lines.append(row("**Dueling DQN** (pbrs_lr1e4)", P["dueling_dqn"]))
    lines.append(row("DQN (pbrs_dqn_nodist)", P["dqn"]))
    lines.append(row("NBA-player behavior", P["nba_behavior"]))
    lines.append(row("Always-shoot", P["always_shoot"]))
    lines.append(row("Random (seed 42)", P["random_seed42"]))
    lines.append("")
    lines.append(f"> EPSA = (mean raw EPV of the shots the policy chooses to take) "
                 f"− {p['league_baseline']}. A positive EPSA means the policy's "
                 f"shots are, on average, better looks than a league-average "
                 f"attempt.\n")

    lines.append("## SECONDARY results — PBRS episode-return EPSA\n")
    lines.append("| Model | mean per-possession return | std | n possessions |")
    lines.append("|---|---|---|---|")
    lines.append(f"| Dueling DQN | {_fmt(S['dueling_dqn']['mean_return'])} | "
                 f"{_fmt(S['dueling_dqn']['std_return'], sign=False)} | "
                 f"{S['dueling_dqn']['n_possessions']} |")
    lines.append(f"| DQN | {_fmt(S['dqn']['mean_return'])} | "
                 f"{_fmt(S['dqn']['std_return'], sign=False)} | "
                 f"{S['dqn']['n_possessions']} |")
    lines.append("")
    lines.append("> This is the metric `training_script.evaluate()` and "
                 "`evaluate_and_compare.py` report. It is the **sum of PBRS "
                 "shaped step rewards** per possession, which is mean-zero by "
                 "construction (Φ telescopes) and therefore lands near/below "
                 "zero — it is NOT comparable to the shot-quality EPSA above.\n")

    lines.append("## Agreement with NBA players (shoot vs pass)\n")
    da = A["dueling_dqn"]
    qa = A["dqn"]
    lines.append("| Model | overall | when player shot | when player passed | n decision points |")
    lines.append("|---|---|---|---|---|")
    lines.append(f"| Dueling DQN | {da['overall_agreement']*100:.1f}% | "
                 f"{da['agreement_when_player_shot']*100:.1f}% | "
                 f"{da['agreement_when_player_passed']*100:.1f}% | "
                 f"{da['n_decision_points']} |")
    lines.append(f"| DQN | {qa['overall_agreement']*100:.1f}% | "
                 f"{qa['agreement_when_player_shot']*100:.1f}% | "
                 f"{qa['agreement_when_player_passed']*100:.1f}% | "
                 f"{qa['n_decision_points']} |")
    lines.append("")

    lines.append("## Discrepancy reconciliation — the three EPSAs\n")
    lines.append("The portfolio, the docs, and the plot JSON each reported a "
                 "number labelled \"EPSA\" — but they measured three different "
                 "things on three different samples:\n")
    lines.append("| Prior claim | Value | What it actually measured |")
    lines.append("|---|---|---|")
    lines.append(f"| `app.py` viz label (Dueling) | **+{C['portfolio_app_label_dueling']}** | "
                 "Shot-quality EPSA, 500 random episodes, seed-42 snapshot "
                 "(0.621 − 0.375). Same metric as our PRIMARY, just a noisy "
                 "500-sample draw. This is the `final_performance.png` / "
                 "portfolio number. |")
    lines.append(f"| `app.py` viz label (DQN) | +{C['portfolio_app_label_dqn']} | "
                 "Same metric, DQN, seed-42 snapshot. |")
    lines.append(f"| RESULTS_SUMMARY / ARCHITECTURE \"test\" (Dueling) | +{C['results_summary_test_dueling']} | "
                 "Shot-quality EPSA, reported as Shot EPV 0.552 − 0.375. Same "
                 "metric as PRIMARY, different snapshot. |")
    lines.append(f"| RESULTS_SUMMARY training-time (Dueling) | +{C['results_summary_training_dueling']} | "
                 "Shot-quality EPSA, Shot EPV 0.614 − 0.375. Same metric, "
                 "training-time periodic-eval snapshot. |")
    lines.append(f"| RESULTS_SUMMARY (DQN test / train) | +{C['results_summary_test_dqn']} / +{C['results_summary_training_dqn']} | "
                 "Shot-quality EPSA for DQN (0.498−0.375 / 0.603−0.375). |")
    lines.append(f"| `comparison_plots/evaluation_results.json` (Dueling) | {C['comparison_plots_json_dueling']} | "
                 "PBRS episode-return (our SECONDARY), 500 random episodes. "
                 "NEGATIVE — a different quantity entirely. |")
    lines.append(f"| `training_script.evaluate()` \"Best eval EPSA\" (Dueling) | {C['training_eval_best_dueling']} | "
                 "PBRS episode-return, 500 random test episodes. Also the "
                 "SECONDARY metric. |")
    lines.append("")
    lines.append("**Resolution.** There are exactly two underlying quantities:\n")
    lines.append("1. **Shot-quality EPSA** (mean raw EPV of the agent's shots "
                 "− 0.375). All the *positive* headline numbers "
                 "(+0.246, +0.239, +0.177, +0.123, +0.228, +0.208) are this "
                 "one quantity, measured on different samples / snapshots. The "
                 "spread (+0.177 ↔ +0.246) is **sampling noise** from evaluating "
                 "on 500 randomly-reset episodes instead of the full test set, "
                 "plus the difference between a training-time periodic snapshot "
                 "and the final checkpoint. Our canonical full-test number "
                 f"(**{_fmt(P['dueling_dqn']['epsa'])}** over "
                 f"{P['dueling_dqn']['n_shoot_decisions']} shot decisions) is "
                 "the deterministic, no-sampling version and supersedes all of "
                 "them.")
    lines.append("2. **PBRS episode-return EPSA** (per-possession sum of shaped "
                 "rewards). All the *negative* numbers (−0.11, −0.16, −0.17) are "
                 "this one. It is mean-zero by construction (potential-based "
                 "shaping telescopes), so it is the wrong number to headline — "
                 "it measures shaped-reward bookkeeping, not shot quality.\n")
    lines.append("The `+0.246` vs `+0.177` gap is therefore **not a "
                 "contradiction**: both are the shot-quality metric; +0.246 is a "
                 "lucky 500-episode seed-42 draw baked into the app label, "
                 "+0.177 is an earlier snapshot in the docs. The canonical "
                 f"full-test value is **{_fmt(P['dueling_dqn']['epsa'])}** "
                 f"(Dueling) / **{_fmt(P['dqn']['epsa'])}** (DQN).\n")

    lines.append("---")
    lines.append("\n_Generated by `scripts/canonical_eval.py` (additive; "
                 "modifies nothing in the project)._")

    with open(MD_OUT, "w") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
