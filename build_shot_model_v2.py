"""
build_shot_model_v2.py
======================
Trains a gradient-boosted shot probability model from the processed
possessions. This model is what turns the project from supervised learning
into real RL: the environment samples shot outcomes stochastically from
P(made | features) rather than replaying fixed historical outcomes.

Uses 4 features:
    - distance_to_basket (most predictive)
    - closest_defender_dist (defender-aware)
    - is_three_point_zone
    - ball_handler_zone_fg_pct (player ability by distance zone)

Run after 02_segment_possessions.py.
Estimated time: < 1 minute.

AISE 4030 - Group 11
"""

import pickle
import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, roc_auc_score, classification_report
import json

print("=" * 60)
print("Step 3: Building Shot Probability Model")
print("=" * 60)

# --- Load possessions via the SAME sorted-tail game split the decision layer
#     uses, so the model's TRAIN games are DISJOINT from the decision-layer TEST
#     games. This kills the random-split selection-mask leak documented in
#     DECISION_LAYER_FINDINGS.md (the old random split let the model see ~80% of
#     the decision-layer test shots). Train/test partition is now byte-identical
#     to decision_layer.py / decision_ope.py (config_beat2c_base.yaml). ---
from environment import load_and_preprocess_dataset
from utils import load_config

CONFIG = "config_beat2c_base.yaml"   # identical split contract to the decision layer
config = load_config(CONFIG)
train_poss, test_poss = load_and_preprocess_dataset(config)
print(f"Loaded {len(train_poss)} train + {len(test_poss)} test possessions "
      f"(sorted-tail game split, test_split={config['environment']['test_split']})")


def _extract_shots(possessions):
    """The exact 4-feature contract of shot_probability_model_v2 (unchanged)."""
    feats, outs = [], []
    for possession in possessions:
        terminal = possession[-1]
        if terminal['action'] != 0:  # not a shot
            continue
        feats.append([
            terminal['distance_to_basket'],
            terminal['closest_defender_dist'],
            terminal['is_three_point_zone'],
            terminal['ball_handler_zone_fg_pct'],
        ])
        outs.append(1 if terminal['shot_made'] else 0)
    return np.array(feats, dtype=np.float32), np.array(outs, dtype=np.int32)


X_train, y_train = _extract_shots(train_poss)
X_test,  y_test  = _extract_shots(test_poss)

print(f"Total shot attempts: {len(y_train) + len(y_test)} "
      f"(train {len(y_train)}, test {len(y_test)})")
print(f"Train made: {y_train.sum()} ({y_train.mean()*100:.1f}%)  |  "
      f"Test made: {y_test.sum()} ({y_test.mean()*100:.1f}%)")

# --- Reference only: the OLD leaky random-split test AUC, for an honest
#     before/after. This throwaway model is NOT saved. ---
_Xall = np.concatenate([X_train, X_test])
_yall = np.concatenate([y_train, y_test])
_Xtr, _Xte, _ytr, _yte = train_test_split(_Xall, _yall, test_size=0.2, random_state=42)
_ref = GradientBoostingClassifier(
    n_estimators=100, max_depth=3, learning_rate=0.1, random_state=42, subsample=0.8
).fit(_Xtr, _ytr)
print(f"[reference] OLD random-split test AUC (leaky, not saved): "
      f"{roc_auc_score(_yte, _ref.predict_proba(_Xte)[:, 1]):.4f}")

# --- Train gradient boosting classifier ---
model = GradientBoostingClassifier(
    n_estimators=100,
    max_depth=3,
    learning_rate=0.1,
    random_state=42,
    subsample=0.8,
)
model.fit(X_train, y_train)

# --- Evaluate ---
y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]

print(f"\n{'=' * 60}")
print("Model Evaluation (test set)")
print(f"{'=' * 60}")
print(f"Accuracy: {accuracy_score(y_test, y_pred):.3f}")
print(f"ROC AUC:  {roc_auc_score(y_test, y_prob):.3f}")
print(f"\n{classification_report(y_test, y_pred, target_names=['Missed', 'Made'])}")

# --- Print feature importances ---
feature_names = [
    'distance_to_basket', 'closest_defender_dist',
    'is_three_point_zone', 'ball_handler_zone_fg_pct'
]
print(f"\n{'=' * 60}")
print("Feature Importances")
print(f"{'=' * 60}")
print(f"{'Feature':<25s} {'Importance':>12s}")
print("-" * 40)
for name, imp in zip(feature_names, model.feature_importances_):
    print(f"{name:<25s} {imp:>12.4f}")

# Partial dependence check (does distance reduce make probability?)
print(f"\nSanity check via predictions:")
print(f"  Close shot (5ft, open, avg shooter):  P(made) = "
      f"{model.predict_proba(np.array([[5.0, 10.0, 0, 0.60]]))[0][1]:.1%}")
print(f"  Mid-range (15ft, open, avg shooter):  P(made) = "
      f"{model.predict_proba(np.array([[15.0, 10.0, 0, 0.40]]))[0][1]:.1%}")
print(f"  Deep 3 (28ft, contested, poor shooter): P(made) = "
      f"{model.predict_proba(np.array([[28.0, 2.0, 1, 0.30]]))[0][1]:.1%}")

# --- Test with example scenarios ---
print(f"\n{'=' * 60}")
print("Example Predictions")
print(f"{'=' * 60}")

scenarios = [
    ("Layup, wide open, avg",      [3.0,  10.0, 0, 0.60]),
    ("Layup, contested, avg",      [3.0,  2.0,  0, 0.60]),
    ("Mid-range, open, avg",       [15.0, 8.0,  0, 0.40]),
    ("Mid-range, contested, avg",  [15.0, 2.5,  0, 0.40]),
    ("Corner 3, wide open, good",  [22.5, 12.0, 1, 0.40]),
    ("Corner 3, contested, avg",   [22.5, 3.0,  1, 0.35]),
    ("Deep 3, contested, poor",    [28.0, 2.0,  1, 0.30]),
    ("Steph Curry open 3",         [24.0, 10.0, 1, 0.44]),
]

for desc, features in scenarios:
    prob = model.predict_proba(np.array([features]))[0][1]
    print(f"  {desc:<30s}: P(made) = {prob:.1%}")

# --- Save model ---
model_data = {
    'feature_importances': model.feature_importances_.tolist(),
    'feature_names': feature_names,
    'feature_means': X_train.mean(axis=0).tolist(),
    'feature_stds': X_train.std(axis=0).tolist(),
}

with open("shot_probability_model_v2.json", "w") as f:
    json.dump(model_data, f, indent=2)
print(f"\nModel saved to shot_probability_model_v2.json")

# Also save as pickle for direct sklearn use
with open("shot_probability_model_v2.pkl", "wb") as f:
    pickle.dump(model, f)
print(f"Sklearn model saved to shot_probability_model_v2.pkl")

print(f"\nDone! Next step: Update environment.py to use this model.")
print(f"In environment.py, replace _compute_reward() to sample from:")
print(f"  P(made) = model.predict_proba(state_features)")
print(f"  outcome = np.random.random() < P(made)")
print(f"This makes the environment stochastic = real RL.")
