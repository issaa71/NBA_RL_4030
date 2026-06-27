"""F6 precision check: is the pass RECEIVER recoverable from the sequence?
For each non-terminal pass step, is the NEXT decision point's ball_handler among the current 4 sorted
teammate_player_ids? If yes ~always, a DESCRIPTIVE pass-target label exists (who DID receive), even though
the logged 'action' is binary and there is no reward/transition difference among the 4 pass actions."""
import pickle, numpy as np
from collections import Counter
P = "/Users/issaahmed/Documents/School/AI4030/RL Project/NBA_Shot_Selection/processed_possessions.pkl"
with open(P,"rb") as f: poss = pickle.load(f)
tot=0; among=0; slot=Counter()
for p in poss:
    for i in range(len(p)-1):
        dp=p[i]
        if dp.get('action')!=1:  # only pass steps (non-terminal continue)
            continue
        nxt=p[i+1]
        recv=nxt.get('ball_handler_player_id')
        tm=list(dp.get('teammate_player_ids',[]))
        tot+=1
        if recv in tm:
            among+=1
            slot[tm.index(recv)]+=1
print(f"pass steps examined: {tot}")
print(f"next ball-handler is among current 4 sorted teammates: {among} ({among/tot*100:.2f}%)")
print(f"receiver slot distribution (0=nearest..3): {dict(slot)}")
tot_slot=sum(slot.values())
for k in range(4):
    print(f"  slot {k}: {slot.get(k,0)/tot_slot*100:.1f}%")
print("DONE")
