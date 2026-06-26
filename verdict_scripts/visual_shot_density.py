"""v1 redo: shot-location DENSITY heatmap (per grid zone) + processed-vs-real distance distribution."""
import pickle, csv, re, numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Arc
csv.field_size_limit(10**7)
OUT="/private/tmp/claude-501/-Users-issaahmed-Documents-portfolio/e5acc432-c95e-454e-8155-8f2235f63aa0/scratchpad"
REPO="/Users/issaahmed/Documents/School/AI4030/RL Project/NBA_Shot_Selection"

with open(f"{REPO}/processed_possessions.pkl","rb") as f: poss=pickle.load(f)
zone=[]; pdist=[]
for p in poss:
    t=p[-1]
    if t.get('action')==0:
        zone.append(int(t['grid_zone'])); pdist.append(t.get('distance_to_basket',np.nan))
zone=np.array(zone); pdist=np.array(pdist)
counts=np.zeros((5,10))
for z in zone: counts[z//10, z%10]+=1

# real PBP distances
dre=re.compile(r"(\d+)'"); rdist=[]
with open(f"{REPO}/pbp_2015_16.csv",newline='') as f:
    for row in csv.DictReader(f):
        if row.get('EVENTMSGTYPE') not in ('1','2'): continue
        m=dre.search((row.get('HOMEDESCRIPTION') or '')+' '+(row.get('VISITORDESCRIPTION') or ''))
        if m:
            d=int(m.group(1))
            if d<=50: rdist.append(d)
rdist=np.array(rdist)

fig,(axL,axR)=plt.subplots(1,2,figsize=(17,7.5))
# LEFT: density heatmap on court (col 0 = near basket, col 9 = half court)
im=axL.imshow(counts,origin='lower',extent=[0,47,0,50],aspect='equal',cmap='hot_r')
axL.add_patch(Circle((5.25,25),0.9,color='deepskyblue',zorder=5))
axL.add_patch(Arc((5.25,25),44,44,theta1=-70,theta2=70,color='cyan',lw=1.5,ls='--'))
axL.axvline(47,color='lime',lw=2,ls=':'); axL.text(46,47,'half-court line',color='lime',ha='right',fontsize=9)
axL.text(5.25,3,'basket',color='deepskyblue',ha='center',fontsize=9)
for r in range(5):
    for c in range(10):
        if counts[r,c]>0:
            axL.text(c*4.7+2.35,r*10+5,f"{int(counts[r,c])}",ha='center',va='center',
                     color=('white' if counts[r,c]>counts.max()*0.5 else 'black'),fontsize=7)
axL.set_title(f"SHOT COUNT per zone (processed data, n={len(zone)})\n"
              f"the far column (half-court line) holds the most shots — the reflection pile",fontsize=11)
axL.set_xticks([]); axL.set_yticks([]); fig.colorbar(im,ax=axL,shrink=.7,label='# shots')

# RIGHT: distance distributions
bins=np.arange(0,51,2)
axR.hist(pdist,bins=bins,density=True,alpha=.55,color='#d33',label=f'PROCESSED data (n={len(pdist)})')
axR.hist(rdist,bins=bins,density=True,alpha=.55,color='#2a2',label=f'REAL play-by-play (n={len(rdist)})')
axR.axvspan(38,50,color='red',alpha=.08); axR.text(43,axR.get_ylim()[1]*.9,'reflection\nspike',color='red',ha='center',fontsize=9)
axR.set_xlabel('shot distance to basket (ft)'); axR.set_ylabel('density')
axR.set_title("PROCESSED vs REAL shot-distance distribution\n"
              "real ball: smooth, ~0.5% beyond 30ft. processed: 41% piled at 38-50ft",fontsize=11)
axR.legend()
plt.tight_layout(); plt.savefig(f"{OUT}/v1_shot_density.png",dpi=120); plt.close()
print("saved v1_shot_density.png")
print(f"far-column (col9, half-court) shots: {int(counts[:,9].sum())} ({counts[:,9].sum()/len(zone)*100:.0f}%) "
      f"vs near-basket col0: {int(counts[:,0].sum())} ({counts[:,0].sum()/len(zone)*100:.0f}%)")
print("DONE")
