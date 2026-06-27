"""v3: does the MODEL behave sensibly? (a) shoot when more open vs pass when pressured;
(b) does anyone pass to the most-open teammate (model vs actual players vs chance)."""
import os, sys, numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
REPO="/Users/issaahmed/Documents/School/AI4030/RL Project/NBA_Shot_Selection"
OUT="/private/tmp/claude-501/-Users-issaahmed-Documents-portfolio/e5acc432-c95e-454e-8155-8f2235f63aa0/scratchpad"
os.chdir(REPO); sys.path.insert(0,REPO)
import torch
from environment import NBAShootOrPassEnv, load_and_preprocess_dataset
from dueling_dqn_agent import DuelingDQNAgent
from utils import load_config, get_device
cfg=load_config("config_v9_pbrs_lr1e4.yaml"); dev=get_device()
_,test=load_and_preprocess_dataset(cfg)
env=NBAShootOrPassEnv(test,cfg,shot_model=None)
agent=DuelingDQNAgent(cfg,dev); agent.load("results_v9/pbrs_lr1e4/dueling_dqn_weights.pth"); net=agent.online_net

pts=[dp for p in test for dp in p if not dp.get('turnover')]
idx=np.linspace(0,len(pts)-1,30000).astype(int); samp=[pts[i] for i in idx]
states=np.stack([env._build_state(dp) for dp in samp])
with torch.no_grad(): q=net(torch.tensor(states,dtype=torch.float32).to(dev)).cpu().numpy()
arg=q.argmax(1); shoot=arg==0
cdef=np.array([dp.get('closest_defender_dist',6.0) for dp in samp])

# actual players: receiver = most-open?
match_a=0; tot_a=0
for p in test:
    for i in range(len(p)-1):
        dp=p[i]
        if dp.get('action')!=1: continue
        ids=list(dp.get('teammate_player_ids',[])); op=list(dp.get('teammate_openness',[0]*4))
        recv=p[i+1].get('ball_handler_player_id')
        if recv not in ids: continue
        tot_a+=1
        if np.argmax(op[:len(ids)])==ids.index(recv): match_a+=1
# model: argmax pass slot = most-open?
match_m=0; tot_m=0
for r in np.where(~shoot)[0]:
    op=np.array(samp[r].get('teammate_openness',[0]*4))[:4]
    if len(op)<2: continue
    tot_m+=1
    if q[r,1:1+len(op)].argmax()==op.argmax(): match_m+=1

fig,(axL,axR)=plt.subplots(1,2,figsize=(15,6))
b=np.arange(0,16,1)
axL.hist(np.clip(cdef[shoot],0,15),bins=b,density=True,alpha=.6,color='#2a2',label=f'model says SHOOT (mean {cdef[shoot].mean():.1f}ft)')
axL.hist(np.clip(cdef[~shoot],0,15),bins=b,density=True,alpha=.6,color='#d33',label=f'model says PASS (mean {cdef[~shoot].mean():.1f}ft)')
axL.axvline(2,color='k',ls=':'); axL.text(2.1,axL.get_ylim()[1]*.85,'"fully contested" (<2ft)',fontsize=8)
axL.set_xlabel("closest defender distance to ball-handler (ft)"); axL.set_ylabel("density")
axL.set_title("Does the model shoot when open?\nYES it shoots when more open — but this is the reward's\n"
              "hard-coded contest term, NOT learned from outcomes (def-dist AUC 0.50 vs makes)",fontsize=10)
axL.legend()
labels=['random\n(1 of 4)','ACTUAL\nplayers','MODEL\npass head']; vals=[25.0,match_a/tot_a*100,match_m/tot_m*100]
bars=axR.bar(labels,vals,color=['#999','#37a','#e84'],edgecolor='k')
axR.axhline(25,color='k',ls=':');
for bar,v in zip(bars,vals): axR.text(bar.get_x()+bar.get_width()/2,v+0.4,f"{v:.1f}%",ha='center',fontsize=11)
axR.set_ylabel("% of passes that go to the MOST-OPEN of 4 teammates")
axR.set_title("Does anyone pass to the open guy?\nNeither the model NOR the logged players beat chance —\n"
              "the 'openness' feature carries no real passing signal",fontsize=10)
axR.set_ylim(0,40)
plt.tight_layout(); plt.savefig(f"{OUT}/v3_model_behavior.png",dpi=120); plt.close()
print(f"model shoot {shoot.mean()*100:.0f}% | shoot mean def {cdef[shoot].mean():.1f} pass mean def {cdef[~shoot].mean():.1f}")
print(f"pass-to-most-open: actual {match_a/tot_a*100:.1f}%  model {match_m/tot_m*100:.1f}%  random 25%")
print("saved v3_model_behavior.png\nDONE")
