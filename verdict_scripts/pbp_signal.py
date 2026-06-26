"""
Constructive proof: does REAL play-by-play shot distance predict makes? If yes, the shot-quality signal
EXISTS in reality and the segmentation pipeline destroyed it (it is not a basketball ceiling).
EVENTMSGTYPE: 1=made FG, 2=missed FG. Distance parsed from description text as NN'.
"""
import csv, re, numpy as np
from sklearn.metrics import roc_auc_score
csv.field_size_limit(10**7)

P = "/Users/issaahmed/Documents/School/AI4030/RL Project/NBA_Shot_Selection/pbp_2015_16.csv"
dist_re = re.compile(r"(\d+)'")
made, dist, is3 = [], [], []
with open(P, newline='') as f:
    r = csv.DictReader(f)
    for row in r:
        et = row.get('EVENTMSGTYPE')
        if et not in ('1', '2'):
            continue
        desc = (row.get('HOMEDESCRIPTION') or '') + ' ' + (row.get('VISITORDESCRIPTION') or '')
        m = dist_re.search(desc)
        if not m:
            continue  # shots without explicit distance (e.g. many layups/dunks say no number)
        d = int(m.group(1))
        if d > 50:
            continue
        made.append(1 if et == '1' else 0)
        dist.append(d)
        is3.append(1 if '3PT' in desc else 0)

made = np.array(made); dist = np.array(dist); is3 = np.array(is3)
print(f"parsed real shots with explicit distance: {len(made)}  FG%={made.mean()*100:.1f}")
print(f"\n--- REAL PBP: AUC(distance vs made) = {roc_auc_score(made, -dist):.4f} ---")
print(f"    (using -dist since closer should make more; AUC>0.5 => real signal)")
print(f"    AUC(is_3pt vs made) = {roc_auc_score(made, -is3):.4f}")
print(f"\nREAL FG% by distance bucket (the curve the processed data LACKS):")
for lo, hi in [(0,3),(3,6),(6,10),(10,16),(16,22),(22,24),(24,30),(30,50)]:
    mm = (dist>=lo)&(dist<hi)
    if mm.sum()>50:
        print(f"  [{lo:2d},{hi:2d})ft  n={mm.sum():6d}  FG%={made[mm].mean()*100:.1f}")
# distance histogram from real PBP (should NOT have a 38-50ft spike)
print(f"\nREAL distance distribution (should be unimodal, no far-half spike):")
h,e = np.histogram(dist, bins=[0,4,8,15,22,24,30,38,50])
for i,c in enumerate(h):
    print(f"  [{e[i]:.0f},{e[i+1]:.0f}): {c} ({c/len(dist)*100:.1f}%)")
print("DONE")
