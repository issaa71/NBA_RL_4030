"""Firsthand verification of MODEL_HANDOFF data claims against processed_possessions.pkl."""
import pickle, numpy as np
from collections import Counter

P = "/Users/issaahmed/Documents/School/AI4030/RL Project/NBA_Shot_Selection/processed_possessions.pkl"
print("loading...", flush=True)
with open(P, "rb") as f:
    poss = pickle.load(f)
print(f"num possessions: {len(poss)}", flush=True)

lengths = [len(p) for p in poss]
print(f"possession length: mean={np.mean(lengths):.2f} median={np.median(lengths):.0f} "
      f"max={np.max(lengths)} >1step={np.mean([l>1 for l in lengths])*100:.1f}%")

# all decision points
n_dp = sum(lengths)
print(f"total decision points: {n_dp}")

# action distribution across ALL decision points
actions = Counter()
turnovers = 0
for p in poss:
    for dp in p:
        actions[dp.get('action')] += 1
        if dp.get('turnover'): turnovers += 1
print(f"action dist (all dp): {dict(actions)}")
print(f"turnover dp: {turnovers} ({turnovers/n_dp*100:.1f}%)")

# terminal action distribution
term_actions = Counter(p[-1].get('action') for p in poss)
print(f"terminal action dist: {dict(term_actions)}")

# --- SHOTS: distance + is_three + made ---
shot_dist, shot_is3, shot_made, shot_zone_fg = [], [], [], []
for p in poss:
    t = p[-1]
    if t.get('action') == 0:
        shot_dist.append(t.get('distance_to_basket', np.nan))
        shot_is3.append(t.get('is_three_point_zone', 0))
        shot_made.append(1 if t.get('shot_made') else 0)
        shot_zone_fg.append(t.get('ball_handler_zone_fg_pct', np.nan))
shot_dist = np.array(shot_dist); shot_is3 = np.array(shot_is3)
shot_made = np.array(shot_made); shot_zone_fg = np.array(shot_zone_fg)
print(f"\n=== SHOTS (terminal action==0): n={len(shot_dist)} ===")
print(f"distance_to_basket: mean={np.nanmean(shot_dist):.1f} median={np.nanmedian(shot_dist):.1f} "
      f"max={np.nanmax(shot_dist):.1f}")
for thr in (22, 23.75, 30, 38, 47):
    print(f"  shots > {thr}ft: {np.mean(shot_dist>thr)*100:.1f}%")
print(f"is_three_point_zone among shots: {np.mean(shot_is3)*100:.1f}%")
print(f"overall realized FG% (shot_made): {np.mean(shot_made)*100:.1f}%")
print(f"ball_handler_zone_fg_pct: mean={np.nanmean(shot_zone_fg):.3f} "
      f"min={np.nanmin(shot_zone_fg):.3f} max={np.nanmax(shot_zone_fg):.3f}")

# --- distance histogram ---
print("\ndistance histogram (all shots):")
hist, edges = np.histogram(shot_dist[~np.isnan(shot_dist)], bins=[0,4,8,15,22,24,30,38,50,100])
for i,h in enumerate(hist):
    print(f"  [{edges[i]:.0f},{edges[i+1]:.0f}): {h} ({h/len(shot_dist)*100:.1f}%)")

# --- is_three vs distance consistency (does is_three match distance>~22)? ---
mism = np.sum((shot_is3==1) & (shot_dist < 22))
print(f"\nshots flagged is_three but distance<22ft: {mism} ({mism/len(shot_dist)*100:.1f}%)")
mism2 = np.sum((shot_is3==0) & (shot_dist > 24))
print(f"shots flagged NOT three but distance>24ft: {mism2} ({mism2/len(shot_dist)*100:.1f}%)")

# --- 3pt zone fraction across ALL decision points (not just shots) ---
all_is3 = []
all_dist = []
for p in poss:
    for dp in p:
        all_is3.append(dp.get('is_three_point_zone', 0))
        all_dist.append(dp.get('distance_to_basket', np.nan))
all_is3 = np.array(all_is3); all_dist = np.array(all_dist)
print(f"\nis_three_point_zone across ALL decision points: {np.mean(all_is3)*100:.1f}%")
print(f"all-dp distance_to_basket: mean={np.nanmean(all_dist):.1f} "
      f">30ft={np.mean(all_dist>30)*100:.1f}% >38ft={np.mean(all_dist>38)*100:.1f}%")

# --- made FG% by distance bucket (calibration sanity) ---
print("\nrealized FG% by shot distance bucket:")
for lo,hi in [(0,4),(4,8),(8,15),(15,22),(22,24),(24,30),(30,100)]:
    m = (shot_dist>=lo)&(shot_dist<hi)
    if m.sum()>0:
        print(f"  [{lo},{hi}): n={m.sum():5d} FG%={shot_made[m].mean()*100:.1f}")

# sample one possession's keys
print("\nsample decision-point keys:", sorted(poss[0][0].keys()))
print("DONE", flush=True)
