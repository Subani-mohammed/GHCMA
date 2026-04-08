#!/usr/bin/env python3
"""
GHCMA – COMPLETE RESULT VISUALIZATION PIPELINE
=============================================
Generates all figures required for thesis / paper
from REAL AFFEC test predictions.

Model: Gated Hierarchical Cross-Modal Attention (GHCMA)
Task: Continuous Emotion Recognition (Valence–Arousal)
"""

import json
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from datetime import datetime
from sklearn.metrics import confusion_matrix

# ===============================
# PATH CONFIGURATION
# ===============================
RESULTS_DIR = Path("results")
FIG_DIR = RESULTS_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

SUMMARY_JSON = RESULTS_DIR / "summary_20251229_134919.json"
LABELS_PATH = RESULTS_DIR / "test_labels.npy"
PREDS_PATH = RESULTS_DIR / "test_predictions.npy"

# ===============================
# LOAD DATA
# ===============================
labels = np.load(LABELS_PATH)      # (N, 2)
preds = np.load(PREDS_PATH)        # (N, 2)

val_true, aro_true = labels[:, 0], labels[:, 1]
val_pred, aro_pred = preds[:, 0], preds[:, 1]

# ===============================
# SAVE METRICS & PREDICTIONS
# ===============================
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

metrics = {
    "valence_mae": float(np.mean(np.abs(val_true - val_pred))),
    "arousal_mae": float(np.mean(np.abs(aro_true - aro_pred))),
    "valence_rmse": float(np.sqrt(np.mean((val_true - val_pred) ** 2))),
    "arousal_rmse": float(np.sqrt(np.mean((aro_true - aro_pred) ** 2))),
}

with open(FIG_DIR / "metrics.json", "w") as f:
    json.dump(metrics, f, indent=2)

np.savez(
    FIG_DIR / f"predictions_{timestamp}.npz",
    valence_true=val_true,
    arousal_true=aro_true,
    valence_pred=val_pred,
    arousal_pred=aro_pred,
)

# ===============================
# 1. RUSSELL EMOTION SCALE
# ===============================
plt.figure(figsize=(6, 6))
plt.axhline(0, color="black")
plt.axvline(0, color="black")
plt.xlim(-1, 1)
plt.ylim(-1, 1)

emotion_map = {
    "Happy": (0.6, 0.6),
    "Excited": (0.6, 0.9),
    "Relaxed": (0.6, -0.4),
    "Calm": (0.2, -0.6),
    "Sad": (-0.6, -0.5),
    "Angry": (-0.7, 0.6),
}

for name, (v, a) in emotion_map.items():
    plt.scatter(v, a, s=60)
    plt.text(v + 0.03, a + 0.03, name)

plt.xlabel("Valence")
plt.ylabel("Arousal")
plt.title("Russell’s Emotion Circumplex")
plt.grid(True)
plt.tight_layout()
plt.savefig(FIG_DIR / "russell_emotion_scale.png", dpi=300)
plt.close()

# ===============================
# 2. TRAINING CURVES
# ===============================
with open(SUMMARY_JSON) as f:
    summary = json.load(f)

hist = summary["histories"]["GHCMA"]

plt.figure()
plt.plot(hist["train_loss"], label="Train")
plt.plot(hist["val_loss"], label="Validation")
plt.xlabel("Epoch")
plt.ylabel("MSE Loss")
plt.title("Training Loss Curve")
plt.legend()
plt.tight_layout()
plt.savefig(FIG_DIR / "training_loss.png", dpi=300)
plt.close()

plt.figure()
plt.plot(hist["val_r2"])
plt.xlabel("Epoch")
plt.ylabel("R² Score")
plt.title("Validation R² Curve")
plt.tight_layout()
plt.savefig(FIG_DIR / "training_r2.png", dpi=300)
plt.close()

# ===============================
# 3. LABEL DISTRIBUTIONS
# ===============================
plt.figure()
plt.hist(val_true, bins=40)
plt.xlabel("Valence")
plt.ylabel("Count")
plt.title("Valence Distribution")
plt.tight_layout()
plt.savefig(FIG_DIR / "valence_distribution.png", dpi=300)
plt.close()

plt.figure()
plt.hist(aro_true, bins=40)
plt.xlabel("Arousal")
plt.ylabel("Count")
plt.title("Arousal Distribution")
plt.tight_layout()
plt.savefig(FIG_DIR / "arousal_distribution.png", dpi=300)
plt.close()

# ===============================
# 4. SCATTER PLOTS
# ===============================
plt.figure()
plt.scatter(val_true, val_pred, alpha=0.4)
plt.plot([-1, 1], [-1, 1], "r--")
plt.xlabel("True Valence")
plt.ylabel("Predicted Valence")
plt.title("Valence Prediction Scatter")
plt.tight_layout()
plt.savefig(FIG_DIR / "valence_scatter.png", dpi=300)
plt.close()

plt.figure()
plt.scatter(aro_true, aro_pred, alpha=0.4)
plt.plot([-1, 1], [-1, 1], "r--")
plt.xlabel("True Arousal")
plt.ylabel("Predicted Arousal")
plt.title("Arousal Prediction Scatter")
plt.tight_layout()
plt.savefig(FIG_DIR / "arousal_scatter.png", dpi=300)
plt.close()

# ===============================
# 5. EMOTION CIRCUMPLEX (PREDICTIONS)
# ===============================
plt.figure(figsize=(6, 6))
plt.scatter(val_pred, aro_pred, alpha=0.3)
plt.axhline(0, color="black")
plt.axvline(0, color="black")
plt.xlabel("Valence")
plt.ylabel("Arousal")
plt.title("Predicted Emotions in Valence–Arousal Space")
plt.grid(True)
plt.tight_layout()
plt.savefig(FIG_DIR / "emotion_circumplex.png", dpi=300)
plt.close()

# ===============================
# 6. INDIVIDUAL CONFUSION MATRICES
# ===============================
def discretize(x):
    return np.digitize(x, [-0.5, 0.0, 0.5])

val_cm = confusion_matrix(discretize(val_true), discretize(val_pred))
aro_cm = confusion_matrix(discretize(aro_true), discretize(aro_pred))

plt.figure()
sns.heatmap(val_cm, annot=True, fmt="d", cmap="Blues")
plt.xlabel("Predicted")
plt.ylabel("True")
plt.title("Valence Confusion Matrix (Discretized)")
plt.tight_layout()
plt.savefig(FIG_DIR / "valence_confusion_matrix.png", dpi=300)
plt.close()

plt.figure()
sns.heatmap(aro_cm, annot=True, fmt="d", cmap="Greens")
plt.xlabel("Predicted")
plt.ylabel("True")
plt.title("Arousal Confusion Matrix (Discretized)")
plt.tight_layout()
plt.savefig(FIG_DIR / "arousal_confusion_matrix.png", dpi=300)
plt.close()

# ===============================
# 7. JOINT VALENCE–AROUSAL CONFUSION MATRIX
# ===============================
def va_quadrant(v, a):
    if v < 0 and a < 0:
        return 0
    elif v < 0 and a >= 0:
        return 1
    elif v >= 0 and a < 0:
        return 2
    else:
        return 3

true_va = [va_quadrant(v, a) for v, a in zip(val_true, aro_true)]
pred_va = [va_quadrant(v, a) for v, a in zip(val_pred, aro_pred)]

va_cm = confusion_matrix(true_va, pred_va)

plt.figure(figsize=(6, 5))
sns.heatmap(
    va_cm,
    annot=True,
    fmt="d",
    cmap="Purples",
    xticklabels=["LV-LA", "LV-HA", "HV-LA", "HV-HA"],
    yticklabels=["LV-LA", "LV-HA", "HV-LA", "HV-HA"],
)
plt.xlabel("Predicted Emotion Quadrant")
plt.ylabel("True Emotion Quadrant")
plt.title("Valence–Arousal Joint Confusion Matrix")
plt.tight_layout()
plt.savefig(FIG_DIR / "valence_arousal_confusion_matrix.png", dpi=300)
plt.close()

print(f"✅ ALL FIGURES GENERATED SUCCESSFULLY → {FIG_DIR}")
