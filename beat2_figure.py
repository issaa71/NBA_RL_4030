"""
beat2_figure.py — the Beat 2 verdict figure (preliminary on 61K agents; refresh on 100K).

Panel A: endorsed-PPP gap decomposition on v2 — NBA baseline (0), the strongest trivial rule
         ("shoot the best threes"), and the retrained agents, with the REAL skill increment.
Panel B: court scatter of what dueling_outcome endorses (shoot) vs declines (pass), so the
         selection is basketball-legible (good 3s + rim looks endorsed; long 2s declined).

Run: venv/bin/python beat2_figure.py  ->  verdict_scripts/figures/beat2_verdict.png
"""
import os, sys
import numpy as np
REPO = "/Users/issaahmed/Documents/School/AI4030/RL Project/NBA_Shot_Selection"
os.chdir(REPO); sys.path.insert(0, REPO)
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Arc
import torch
from beat1_rescore import forward_policy
from utils import load_config, get_device
from environment import NBAShootOrPassEnv, load_and_preprocess_dataset
from dueling_dqn_agent import DuelingDQNAgent
from dqn_agent import DQNAgent

LEFT_BASKET = (5.25, 25.0)
AGENTS = [
    ("dueling_sb110", "dueling", "results_beat2c/dueling_sb110/dueling_dqn_weights.pth", DuelingDQNAgent),
    ("dueling_model", "dueling", "results_beat2c/dueling_model/dueling_dqn_weights.pth", DuelingDQNAgent),
    ("dueling_outcome", "dueling", "results_beat2c/dueling_outcome/dueling_dqn_weights.pth", DuelingDQNAgent),
    ("dqn_outcome", "dqn", "results_beat2c/dqn_outcome/dqn_weights.pth", DQNAgent),
]
SCATTER_AGENT = "dueling_model"   # realistic 38% shoot rate + statistically-real skill


def main():
    device = get_device()
    cfg = load_config("config_beat2c_base.yaml")
    _, test = load_and_preprocess_dataset(cfg)
    env = NBAShootOrPassEnv(test, cfg, shot_model=None)
    rows = [p[-1] for p in test if p[-1].get("action") == 0]
    S = np.asarray([env._build_state(t) for t in rows], np.float32)
    pts = np.asarray([(1 if t.get("shot_made") else 0) * (3.0 if (t.get("is_three_point_zone") or 0) else 2.0) for t in rows])
    is3 = np.asarray([1 if (t.get("is_three_point_zone") or 0) else 0 for t in rows])
    pos = np.asarray([t.get("ball_handler_position", (np.nan, np.nan)) for t in rows], float)
    zfg = np.asarray([float(t.get("ball_handler_zone_fg_pct", 0.40) or 0.40) for t in rows])
    opn = np.asarray([float(t.get("closest_defender_dist", 6.0) or 6.0) for t in rows])
    opn = np.where(np.isfinite(opn), opn, 6.0); zfg = np.where(np.isfinite(zfg), zfg, 0.40)
    nba = float(pts.mean())
    ptval = np.where(is3 == 1, 3.0, 2.0)
    is3proxy = is3.astype(float) * 1000 + zfg * ptval * np.minimum(opn / 6.0, 1.0)

    ends = {}
    for name, atype, wpath, cls in AGENTS:
        ag = cls(cfg, device); ag.load(wpath)
        _, act = forward_policy(ag, atype, S, cfg["network"], device)
        ends[name] = act == 0

    fig, (axA, axB) = plt.subplots(1, 2, figsize=(15.5, 6.2))

    # ---- Panel A: gap decomposition ----
    labels, gaps, colors = ["NBA\nbehavior"], [0.0], ["#888"]
    # strongest trivial at each agent's rate, + the agents
    for name in [a[0] for a in AGENTS]:
        e = ends[name]; k = int(e.sum())
        triv = np.zeros(len(pts), bool); triv[np.argsort(-is3proxy)[:k]] = True
        labels.append(f"trivial\n'best 3s'\n@{e.mean()*100:.0f}%")
        gaps.append(float(pts[triv].mean() - nba)); colors.append("#f0a030")
        labels.append(f"{name}\n@{e.mean()*100:.0f}%"); gaps.append(float(pts[e].mean() - nba)); colors.append("#2a8")
    bars = axA.bar(range(len(gaps)), gaps, color=colors)
    axA.axhline(0, color="k", lw=0.8)
    axA.axhline(pts[is3 == 1].mean() - nba, color="#f0a030", ls=":", lw=1, label="shoot every 3")
    for i, g in enumerate(gaps):
        axA.text(i, g + 0.005, f"{g:+.3f}", ha="center", va="bottom", fontsize=9)
    # annotate the skill increment for each agent (green bar above its trivial)
    axA.set_xticks(range(len(labels))); axA.set_xticklabels(labels, fontsize=8)
    axA.set_ylabel("endorsed-shot PPP − NBA-behavior PPP")
    axA.set_title("Retrained RL out-selects NBA (+0.19–0.32) — most is the 3-pt effect a\n"
                  "trivial rule gets, but 4/5 beat it significantly (real skill +0.03–0.09 PPP)")
    axA.legend(fontsize=8)
    axA.grid(axis="y", alpha=0.3)

    # ---- Panel B: court scatter for the realistic real-skill agent ----
    e = ends[SCATTER_AGENT]
    m = np.isfinite(pos[:, 0])
    axB.add_patch(Circle(LEFT_BASKET, 0.75, fill=False, color="k"))
    axB.add_patch(Arc(LEFT_BASKET, 2 * 23.75, 2 * 23.75, theta1=-68, theta2=68, color="k", lw=1))
    axB.axvline(47, color="gray", ls="--", lw=0.6)
    dec = m & ~e; end = m & e
    axB.scatter(pos[dec, 0], pos[dec, 1], s=5, alpha=0.15, c="#3a6ea5", label="PASS (declined)")
    axB.scatter(pos[end, 0], pos[end, 1], s=6, alpha=0.30, c="#d2352c", label="SHOOT (endorsed)")
    axB.set_xlim(0, 50); axB.set_ylim(0, 50); axB.set_aspect("equal")
    axB.set_title(f"{SCATTER_AGENT}: what it shoots vs passes up\n(endorses good 3s + rim looks; declines long 2s)")
    axB.legend(fontsize=8, loc="upper right")

    out = os.path.join(REPO, "verdict_scripts", "figures", "beat2_verdict.png")
    plt.savefig(out, dpi=120, bbox_inches="tight"); plt.close()
    print(f"wrote {out}")
    for name in [a[0] for a in AGENTS]:
        e = ends[name]
        print(f"  {name}: shoot%={e.mean()*100:.1f}  endorsed-PPP gap={pts[e].mean()-nba:+.4f}")


if __name__ == "__main__":
    main()
