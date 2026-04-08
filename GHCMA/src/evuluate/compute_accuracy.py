import numpy as np
from sklearn.metrics import accuracy_score

# Load data
labels = np.load("results/test_labels.npy")
preds = np.load("results/test_predictions.npy")

val_true, aro_true = labels[:, 0], labels[:, 1]
val_pred, aro_pred = preds[:, 0], preds[:, 1]

# -----------------------------
# Discretization
# -----------------------------
def discretize(x):
    return np.digitize(x, [-0.5, 0.0, 0.5])

val_true_cls = discretize(val_true)
val_pred_cls = discretize(val_pred)

aro_true_cls = discretize(aro_true)
aro_pred_cls = discretize(aro_pred)

# -----------------------------
# Individual accuracies
# -----------------------------
valence_accuracy = accuracy_score(val_true_cls, val_pred_cls)
arousal_accuracy = accuracy_score(aro_true_cls, aro_pred_cls)

# -----------------------------
# Joint VA accuracy (quadrants)
# -----------------------------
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

va_accuracy = accuracy_score(true_va, pred_va)

# -----------------------------
# Print results
# -----------------------------
print(f"Valence Accuracy: {valence_accuracy * 100:.2f}%")
print(f"Arousal Accuracy: {arousal_accuracy * 100:.2f}%")
print(f"Valence–Arousal Joint Accuracy: {va_accuracy * 100:.2f}%")
