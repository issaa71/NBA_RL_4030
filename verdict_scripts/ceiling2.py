"""
Confirmatory: is the corruption ONLY the offensive-direction reflection (fixable by R10), or ALSO
shot-moment/shooter attribution (needs full re-segmentation)?
Test: restrict to near-basket shots (<=30ft, the NON-reflected subset). If spatial features STILL
carry no outcome signal there, the direction-fix alone is insufficient.
Also: per-game far-shot fraction (does reflection cluster by game/group => bimodal?).
"""
import pickle, numpy as np
from collections import defaultdict
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import roc_auc_score

P = "/Users/issaahmed/Documents/School/AI4030/RL Project/NBA_Shot_Selection/processed_possessions.pkl"
with open(P, "rb") as f:
    poss = pickle.load(f)

games = defaultdict(list)
for p in poss:
    games[p[0].get('game_id','unknown')].append(p)
gids = sorted(games.keys()); split = int(len(gids)*0.8)
train_gids = set(gids[:split])

FEATS = ['distance_to_basket','closest_defender_dist','ball_handler_zone_fg_pct',
         'num_defenders_within_6ft','best_teammate_openness','shot_clock']

def collect(gset, dmax):
    X,y,d = [],[],[]
    for gid in gset:
        for p in games[gid]:
            t=p[-1]
            if t.get('action')!=0: continue
            dist=t.get('distance_to_basket',np.nan)
            if not (dist<=dmax): continue
            X.append([float(t.get(f,0.0) or 0.0) for f in FEATS])
            y.append(1 if t.get('shot_made') else 0); d.append(dist)
    return np.array(X,dtype=np.float32),np.array(y),np.array(d)

for dmax in (30.0, 24.0, 15.0):
    Xtr,ytr,_=collect(train_gids,dmax)
    Xte,yte,dte=collect([g for g in gids if g not in train_gids],dmax)
    gbm=GradientBoostingClassifier(n_estimators=100,max_depth=3,random_state=42,subsample=0.8).fit(Xtr,ytr)
    auc=roc_auc_score(yte,gbm.predict_proba(Xte)[:,1])
    dauc=roc_auc_score(yte,dte)
    print(f"<= {dmax:4.0f}ft  train_n={len(ytr):5d} test_n={len(yte):5d} testFG%={yte.mean()*100:.1f}  "
          f"GBM_AUC={auc:.4f}  distance_alone_AUC={dauc:.4f}")

# per-game far-shot fraction => is reflection a per-game/group phenomenon?
print("\nper-game fraction of shots >35ft (reflection signature):")
fracs=[]
for gid in gids:
    sd=[p[-1].get('distance_to_basket',0) for p in games[gid] if p[-1].get('action')==0]
    if len(sd)>=20:
        fracs.append(np.mean(np.array(sd)>35))
fracs=np.array(fracs)
hist,edges=np.histogram(fracs,bins=[0,.1,.2,.3,.4,.5,.6,.7,.8,.9,1.0])
for i,h in enumerate(hist):
    print(f"  [{edges[i]:.1f},{edges[i+1]:.1f}) far-frac: {h} games")
print(f"  mean far-frac per game={fracs.mean():.2f}  median={np.median(fracs):.2f}")
print("DONE")
