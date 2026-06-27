"""
Direct head-to-head with pbrs_lr1e4. Question: does the TRAINED model's value head know a good shot
from a bad one, measured on REAL outcomes? For every test SHOT (terminal action==0), build the state,
run the network, take the shoot logit Q[0] and the shoot-vs-best-pass margin, and compute AUC vs shot_made.
AUC ~0.50 => the trained RL model is uncorrelated with whether shots actually go in.
"""
import os, sys, numpy as np
REPO = "/Users/issaahmed/Documents/School/AI4030/RL Project/NBA_Shot_Selection"
os.chdir(REPO); sys.path.insert(0, REPO)
import torch
from sklearn.metrics import roc_auc_score
from environment import NBAShootOrPassEnv, load_and_preprocess_dataset
from dueling_dqn_agent import DuelingDQNAgent
from utils import load_config, get_device

config = load_config("config_v9_pbrs_lr1e4.yaml")
device = get_device()
_, test = load_and_preprocess_dataset(config)
env = NBAShootOrPassEnv(test, config, shot_model=None)
agent = DuelingDQNAgent(config, device)
agent.load("results_v9/pbrs_lr1e4/dueling_dqn_weights.pth")

q_shoot, q_margin, made, dist, proxy = [], [], [], [], []
net = agent.online_net
for poss in test:
    t = poss[-1]
    if t.get('action') != 0:
        continue
    state = env._build_state(t)
    st = torch.tensor(state, dtype=torch.float32).unsqueeze(0).to(device)
    with torch.no_grad():
        q = net(st).cpu().numpy().ravel()
    q_shoot.append(float(q[0]))
    q_margin.append(float(q[0] - np.max(q[1:])))   # shoot vs best pass
    made.append(1 if t.get('shot_made') else 0)
    dist.append(t.get('distance_to_basket', np.nan))
    zfg = t.get('ball_handler_zone_fg_pct', 0.40); cd = t.get('closest_defender_dist', 6.0)
    proxy.append(zfg * min(cd/6.0, 1.0))

q_shoot=np.array(q_shoot); q_margin=np.array(q_margin); made=np.array(made)
dist=np.array(dist); proxy=np.array(proxy)
print(f"test shots scored: {len(made)}  realized FG%={made.mean()*100:.1f}")
print(f"\n--- Does the trained pbrs_lr1e4 value head predict REAL makes? ---")
print(f"  AUC( Q[shoot]            vs shot_made ) = {roc_auc_score(made, q_shoot):.4f}")
print(f"  AUC( Q[shoot]-bestpass   vs shot_made ) = {roc_auc_score(made, q_margin):.4f}")
print(f"  AUC( reward proxy        vs shot_made ) = {roc_auc_score(made, proxy):.4f}")
print(f"\n  Q[shoot]: mean={q_shoot.mean():.3f} std={q_shoot.std():.3f} "
      f"min={q_shoot.min():.3f} max={q_shoot.max():.3f}")
print(f"  shoot-margin>0 (model would SHOOT): {np.mean(q_margin>0)*100:.1f}% of logged shots")
# Does Q[shoot] just track the proxy it was trained on (internal consistency, not outcome)?
print(f"\n  corr(Q[shoot], reward_proxy) = {np.corrcoef(q_shoot, proxy)[0,1]:.3f}  "
      f"(high => model faithfully regressed the proxy, which is itself AUC~0.5 vs outcomes)")
# FG% for shots the model 'liked' vs 'disliked'
hi = q_margin > np.median(q_margin)
print(f"\n  FG% on shots model liked most (top half margin): {made[hi].mean()*100:.1f}%")
print(f"  FG% on shots model liked least (bottom half)   : {made[~hi].mean()*100:.1f}%")
print("DONE")
