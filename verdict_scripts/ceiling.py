"""
Outcome-grounded ceiling test. Question: with a HONEST game-level split and REAL shot_made labels,
how much signal exists for predicting shot make-probability? This tests the F4 implication that the
corrupted geometry has decorrelated the features from outcomes — i.e., the data ceiling.
"""
import pickle, numpy as np
from collections import defaultdict
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, log_loss, brier_score_loss

P = "/Users/issaahmed/Documents/School/AI4030/RL Project/NBA_Shot_Selection/processed_possessions.pkl"
print("loading...", flush=True)
with open(P, "rb") as f:
    poss = pickle.load(f)

# --- Replicate environment.load_and_preprocess_dataset game-level split (test_split=0.2) ---
games = defaultdict(list)
for p in poss:
    games[p[0].get('game_id', 'unknown')].append(p)
gids = sorted(games.keys())
split_idx = int(len(gids) * 0.8)
train_gids = set(gids[:split_idx])
print(f"games: {len(gids)}  train_games: {len(train_gids)}  test_games: {len(gids)-len(train_gids)}")

FEATS = ['distance_to_basket', 'closest_defender_dist', 'is_three_point_zone',
         'ball_handler_zone_fg_pct', 'num_defenders_within_6ft', 'help_defender_dist',
         'best_teammate_openness', 'num_open_teammates', 'shot_clock']

def collect(gid_set):
    X, y, dist = [], [], []
    proxy = []  # current reward proxy implied make-prob = zone_fg_pct * contest
    for gid in gid_set:
        for p in games[gid]:
            t = p[-1]
            if t.get('action') != 0:
                continue
            X.append([float(t.get(f, 0.0) or 0.0) for f in FEATS])
            y.append(1 if t.get('shot_made') else 0)
            dist.append(t.get('distance_to_basket', np.nan))
            zfg = t.get('ball_handler_zone_fg_pct', 0.40)
            cd = t.get('closest_defender_dist', 6.0)
            proxy.append(zfg * min(cd/6.0, 1.0))
    return (np.array(X, dtype=np.float32), np.array(y, dtype=np.int32),
            np.array(dist), np.array(proxy))

Xtr, ytr, dtr, ptr = collect(train_gids)
Xte, yte, dte, pte = collect([g for g in gids if g not in train_gids])
print(f"train shots: {len(ytr)} (FG% {ytr.mean()*100:.1f})   test shots: {len(yte)} (FG% {yte.mean()*100:.1f})")
base = yte.mean()
print(f"\n--- BASELINE: always predict base rate {base:.3f} ---")
print(f"  Brier (base rate)   : {brier_score_loss(yte, np.full_like(yte, base, dtype=float)):.4f}")
print(f"  LogLoss (base rate) : {log_loss(yte, np.full_like(yte, base, dtype=float)):.4f}")

def report(name, prob):
    prob = np.clip(prob, 1e-6, 1-1e-6)
    try: auc = roc_auc_score(yte, prob)
    except Exception: auc = float('nan')
    print(f"  {name:<34s} AUC={auc:.4f}  LogLoss={log_loss(yte, prob):.4f}  Brier={brier_score_loss(yte, prob):.4f}")

print(f"\n--- MODELS (game-level split, graded on REAL shot_made) ---")
gbm = GradientBoostingClassifier(n_estimators=100, max_depth=3, learning_rate=0.1,
                                 random_state=42, subsample=0.8).fit(Xtr, ytr)
report("GBM (9 feats)", gbm.predict_proba(Xte)[:,1])
lr = LogisticRegression(max_iter=1000).fit(Xtr, ytr)
report("Logistic (9 feats)", lr.predict_proba(Xte)[:,1])
report("Current reward proxy (zfg*contest)", pte)

print(f"\n--- SINGLE-FEATURE AUC (which features carry ANY outcome signal?) ---")
for i, f in enumerate(FEATS):
    col = Xte[:, i]
    # AUC of feature predicting make; flip sign handled by roc_auc symmetry around 0.5
    try:
        a = roc_auc_score(yte, col)
        print(f"  {f:<28s} AUC={a:.4f}  (|dev|={abs(a-0.5):.4f})")
    except Exception as e:
        print(f"  {f:<28s} ERR {e}")

print(f"\n--- FG% by distance, NEAR-BASKET ONLY (<=30ft, the less-corrupted subset) ---")
mtr = dte <= 30
for lo, hi in [(0,2),(2,4),(4,6),(6,10),(10,15),(15,19),(19,22),(22,24),(24,30)]:
    m = (dte>=lo)&(dte<hi)
    if m.sum()>20:
        print(f"  [{lo:2d},{hi:2d})ft  n={m.sum():5d}  FG%={yte[m].mean()*100:.1f}")

print(f"\n--- GBM feature importances ---")
for f, imp in sorted(zip(FEATS, gbm.feature_importances_), key=lambda x:-x[1]):
    print(f"  {f:<28s} {imp:.4f}")

# zone_fg_pct sanity: it's player's historical FG% by zone — should it predict make?
print(f"\n--- ball_handler_zone_fg_pct vs realized make (is the player-ability feature real?) ---")
zfg = Xte[:, FEATS.index('ball_handler_zone_fg_pct')]
for lo,hi in [(0,0.2),(0.2,0.3),(0.3,0.4),(0.4,0.5),(0.5,0.7)]:
    m=(zfg>=lo)&(zfg<hi)
    if m.sum()>20:
        print(f"  zone_fg in [{lo},{hi})  n={m.sum():5d}  realized FG%={yte[m].mean()*100:.1f}")
print("DONE", flush=True)
