"""
VISUAL / COMMON-SENSE verification. Does the data + the model actually make sense when you LOOK at it?
Checks: (1) where are shots taken from (half-court?), (2) does a reflected possession look broken
(players collapsed to the half-court line by the clip), (3) do ACTUAL players pass to the open guy,
(4) does the MODEL shoot when contested / pass to the open guy. Renders court figures.
"""
import os, sys, pickle, numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Arc, Rectangle
REPO = "/Users/issaahmed/Documents/School/AI4030/RL Project/NBA_Shot_Selection"
OUT = "/private/tmp/claude-501/-Users-issaahmed-Documents-portfolio/e5acc432-c95e-454e-8155-8f2235f63aa0/scratchpad"
os.chdir(REPO); sys.path.insert(0, REPO)
import torch
from environment import NBAShootOrPassEnv, load_and_preprocess_dataset
from dueling_dqn_agent import DuelingDQNAgent
from utils import load_config, get_device

BASKET = np.array([5.25, 25.0])
def shooter_xy(dp):
    z = int(dp['grid_zone']); col = z % 10; row = z // 10
    return np.array([(col+0.5)*4.7, (row+0.5)*10.0])
def as_xy(lst):
    out=[]
    for p in lst:
        try: out.append((float(p[0]), float(p[1])))
        except Exception: pass
    return out

print("loading possessions + model...", flush=True)
cfg = load_config("config_v9_pbrs_lr1e4.yaml"); dev = get_device()
_, test = load_and_preprocess_dataset(cfg)
env = NBAShootOrPassEnv(test, cfg, shot_model=None)
agent = DuelingDQNAgent(cfg, dev); agent.load("results_v9/pbrs_lr1e4/dueling_dqn_weights.pth")
net = agent.online_net

# ---------- (1) shot-location scatter on half court ----------
shots=[]
for p in test:
    t=p[-1]
    if t.get('action')==0:
        shots.append(t)
sx = np.array([shooter_xy(t) for t in shots])
sdist = np.array([t.get('distance_to_basket',np.nan) for t in shots])
smade = np.array([1 if t.get('shot_made') else 0 for t in shots])
print(f"test shots: {len(shots)}  | >30ft {np.mean(sdist>30)*100:.1f}%  >38ft {np.mean(sdist>38)*100:.1f}%")

def draw_court(ax):
    ax.add_patch(Rectangle((0,0),47,50,fill=False,lw=1.5,color='k'))
    ax.add_patch(Circle(BASKET,0.75,color='orange',zorder=5))            # rim
    ax.add_patch(Arc(BASKET,2*22,2*22,theta1=-70,theta2=70,color='k',lw=1,ls='--'))  # ~3pt arc
    ax.axvline(47,color='red',lw=2,ls=':')                               # half-court line
    ax.text(46,48,'half-court line',color='red',ha='right',fontsize=8)
    ax.set_xlim(-1,49); ax.set_ylim(-1,51); ax.set_aspect('equal'); ax.set_xticks([]); ax.set_yticks([])

fig,ax=plt.subplots(figsize=(9,9))
draw_court(ax)
ax.scatter(sx[smade==0,0], sx[smade==0,1], s=6, c='#d33', alpha=.18, label='missed')
ax.scatter(sx[smade==1,0], sx[smade==1,1], s=6, c='#2a2', alpha=.18, label='made')
ax.set_title(f"WHERE SHOTS ARE TAKEN (processed data, n={len(shots)})\n"
             f"basket=orange. {np.mean(sdist>38)*100:.0f}% of shots sit on the half-court line "
             f"(reflection bug)", fontsize=11)
ax.legend(loc='lower right'); plt.tight_layout(); plt.savefig(f"{OUT}/v1_shot_locations.png",dpi=120); plt.close()
print("saved v1_shot_locations.png")

# ---------- (2) example possessions: reflected(broken) vs sane ----------
def scene(dp):
    return shooter_xy(dp), as_xy(dp.get('teammate_positions',[])), as_xy(dp.get('defender_positions',[]))
def pick(cond, n):
    out=[]
    for p in test:
        t=p[-1]
        if t.get('action')==0 and cond(t):
            tm=as_xy(t.get('teammate_positions',[])); df=as_xy(t.get('defender_positions',[]))
            if len(tm)>=3 and len(df)>=4: out.append(t)
        if len(out)>=n: break
    return out
reflected = pick(lambda t: t.get('distance_to_basket',0)>40, 3)
sane      = pick(lambda t: 4<t.get('distance_to_basket',99)<14, 3)

fig,axes=plt.subplots(2,3,figsize=(15,10))
for j,(grp,lab) in enumerate([(reflected,'REFLECTED (>40ft)'),(sane,'NEAR-BASKET (4-14ft)')]):
    for i,t in enumerate(grp):
        ax=axes[j,i]; draw_court(ax)
        s,tm,df = scene(t)
        ax.scatter(*s,marker='*',s=420,c='gold',edgecolor='k',zorder=6,label='shooter')
        op = t.get('teammate_openness',[0]*4)
        for k,(tx,ty) in enumerate(tm):
            o = op[k] if k<len(op) else 0
            ax.scatter(tx,ty,s=160,c=('#2a2' if o>6 else '#e84'),edgecolor='k',zorder=4)
            ax.text(tx+0.6,ty+0.6,f"{o:.0f}ft",fontsize=7)
        for dx,dy in df:
            ax.scatter(dx,dy,marker='x',s=90,c='#33c',zorder=3)
        made = 'MADE' if t.get('shot_made') else 'miss'
        ax.set_title(f"{lab}\nshot {t.get('distance_to_basket',0):.0f}ft, {made}, "
                     f"def {t.get('closest_defender_dist',0):.0f}ft", fontsize=9)
axes[0,0].scatter([],[],marker='*',s=200,c='gold',edgecolor='k',label='shooter (ball)')
axes[0,0].scatter([],[],s=120,c='#2a2',edgecolor='k',label='teammate OPEN')
axes[0,0].scatter([],[],s=120,c='#e84',edgecolor='k',label='teammate covered')
axes[0,0].scatter([],[],marker='x',s=90,c='#33c',label='defender')
axes[0,0].legend(loc='upper left',fontsize=7)
plt.suptitle("WATCH THE POSSESSIONS: reflected shots collapse onto the half-court line "
             "(clip in normalize_to_half_court); near-basket shots look spatially sane",fontsize=12)
plt.tight_layout(); plt.savefig(f"{OUT}/v2_possessions.png",dpi=110); plt.close()
print("saved v2_possessions.png")

# ---------- (3) do ACTUAL players pass to the open guy? ----------
# receiver slot (next BH among 4 sorted teammates) vs the most-open teammate slot.
match_open=0; tot_pass=0; recv_open_rank=[]
for p in test:
    for i in range(len(p)-1):
        dp=p[i]
        if dp.get('action')!=1: continue
        tmids=list(dp.get('teammate_player_ids',[])); op=list(dp.get('teammate_openness',[0]*4))
        recv=p[i+1].get('ball_handler_player_id')
        if recv not in tmids: continue
        ridx=tmids.index(recv); tot_pass+=1
        order=np.argsort(-np.array(op[:len(tmids)]))           # 0=most open
        rank=list(order).index(ridx); recv_open_rank.append(rank)
        if rank==0: match_open+=1
recv_open_rank=np.array(recv_open_rank)
print(f"\n(3) ACTUAL passes: receiver is the MOST-open teammate {match_open/tot_pass*100:.1f}% "
      f"(random=~25%). mean openness-rank of receiver={recv_open_rank.mean():.2f} (0=most open of 4)")

# ---------- (4) MODEL behavior: contested shots? pass to open? ----------
import random
pts=[]
for p in test:
    for dp in p:
        if not dp.get('turnover'): pts.append(dp)
idx=np.linspace(0,len(pts)-1,min(30000,len(pts))).astype(int)
samp=[pts[i] for i in idx]
acts=[];
states=np.stack([env._build_state(dp) for dp in samp])
with torch.no_grad():
    q=net(torch.tensor(states,dtype=torch.float32).to(dev)).cpu().numpy()
arg=q.argmax(1)
shoot_mask=arg==0
cdef=np.array([dp.get('closest_defender_dist',6.0) for dp in samp])
sdist_m=np.array([dp.get('distance_to_basket',np.nan) for dp in samp])
print(f"\n(4) MODEL on {len(samp)} states: shoot {np.mean(shoot_mask)*100:.1f}% | pass {np.mean(~shoot_mask)*100:.1f}%")
print(f"    model-SHOOT shots: median dist={np.median(sdist_m[shoot_mask]):.0f}ft, "
      f">30ft={np.mean(sdist_m[shoot_mask]>30)*100:.0f}% ; "
      f"FULLY CONTESTED (def<2ft)={np.mean(cdef[shoot_mask]<2)*100:.1f}% (all shots <2ft={np.mean(cdef<2)*100:.1f}%)")
print(f"    model-SHOOT mean def dist={cdef[shoot_mask].mean():.1f}ft vs model-PASS mean def dist={cdef[~shoot_mask].mean():.1f}ft "
      f"(sensible if shoot>pass)")
# model pass-to-open: among pass decisions, is argmax pass slot the most-open teammate?
passrows=np.where(~shoot_mask)[0]
mp_match=0; mp_tot=0
for r in passrows:
    dp=samp[r]; op=np.array(dp.get('teammate_openness',[0]*4))[:4]
    qp=q[r,1:1+len(op)]
    if len(op)<2: continue
    mp_tot+=1
    if qp.argmax()==op.argmax(): mp_match+=1
print(f"    model-PASS picks the MOST-open teammate {mp_match/mp_tot*100:.1f}% (random~25%) "
      f"-> tests whether the pass head learned WHO (expect ~chance per F6)")
print("DONE", flush=True)
