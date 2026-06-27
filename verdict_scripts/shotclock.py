"""
Critique check: is the lone surviving signal (shot_clock) REAL or a segmentation artifact?
(1) FG% by shot_clock bucket — real ball: early-clock transition shots make MORE; is it inverted here?
(2) Ablation: logistic with vs without shot_clock (does anything else carry out-of-sample signal?).
(3) The 24.0 'missing-clock conflated with fresh' issue.
"""
import pickle, numpy as np
from collections import defaultdict
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, log_loss

P = "/Users/issaahmed/Documents/School/AI4030/RL Project/NBA_Shot_Selection/processed_possessions.pkl"
with open(P, "rb") as f:
    poss = pickle.load(f)
games = defaultdict(list)
for p in poss: games[p[0].get('game_id','unknown')].append(p)
gids = sorted(games.keys()); split=int(len(gids)*0.8); train=set(gids[:split])

INV = ['closest_defender_dist','num_defenders_within_6ft','help_defender_dist',
       'best_teammate_openness','ball_handler_zone_fg_pct']  # reflection-invariant, NO shot_clock
def collect(gs):
    Xi,sc,y=[],[],[]
    for gid in gs:
        for p in games[gid]:
            t=p[-1]
            if t.get('action')!=0: continue
            Xi.append([float(t.get(f,0.0) or 0.0) for f in INV])
            sc.append(float(t.get('shot_clock',24.0)))
            y.append(1 if t.get('shot_made') else 0)
    return np.array(Xi),np.array(sc),np.array(y)
Xtr,sctr,ytr=collect(train); Xte,scte,yte=collect([g for g in gids if g not in train])
base=ytr.mean()

print("(1) FG% by shot_clock bucket (test shots):")
for lo,hi in [(0,4),(4,7),(7,12),(12,18),(18,23.9),(23.9,24.1)]:
    m=(scte>=lo)&(scte<hi)
    if m.sum()>50: print(f"  sc[{lo},{hi}) n={m.sum():6d} FG%={yte[m].mean()*100:.1f}")
print(f"  shot_clock==24.0 exactly: {np.mean(scte==24.0)*100:.1f}% of shots (missing conflated w/ fresh)")
print(f"  AUC(shot_clock vs made)={roc_auc_score(yte,-scte):.4f}  corr={np.corrcoef(scte,yte)[0,1]:.4f}")

print("\n(2) Ablation — out-of-sample AUC/logloss:")
def fit(Xtr_,Xte_,tag):
    lr=LogisticRegression(max_iter=1000).fit(Xtr_,ytr)
    p=np.clip(lr.predict_proba(Xte_)[:,1],1e-6,1-1e-6)
    print(f"  {tag:<34s} AUC={roc_auc_score(yte,p):.4f} logloss={log_loss(yte,p):.4f}")
print(f"  {'constant base-rate':<34s} AUC=0.5000 logloss={log_loss(yte,np.full_like(yte,base,dtype=float)):.4f}")
fit(sctr.reshape(-1,1),scte.reshape(-1,1),"shot_clock ALONE")
fit(Xtr,Xte,"INV features, NO shot_clock")
fit(np.c_[Xtr,sctr],np.c_[Xte,scte],"INV + shot_clock")

print("\n(3) shot_clock distribution made vs missed (entanglement check):")
print(f"  made:   mean sc={scte[yte==1].mean():.2f}  missed: mean sc={scte[yte==0].mean():.2f}")
print("DONE")
