import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import r2_score, mean_absolute_error, accuracy_score
from pathlib import Path  # <--- Added missing import

# 1. Setup Directories
output_dir = Path("./results_2")
output_dir.mkdir(parents=True, exist_ok=True)

# 2. Load test results
# Ensure these files exist in your ./results/ folder
preds_file = Path("./results/test_predictions.npy")
labels_file = Path("./results/test_labels.npy")

if not preds_file.exists():
    print(f"Error: {preds_file} not found. Did you run the training first?")
else:
    preds = np.load(preds_file)   # Shape (651, 2)
    labels = np.load(labels_file) # Shape (651, 2)

    valence_true, arousal_true = labels[:, 0], labels[:, 1]
    valence_pred, arousal_pred = preds[:, 0], preds[:, 1]

    # --- CALCULATE CLASSIFICATION ACCURACY ---
    # Convert continuous [-1, 1] to binary (0: Negative/Low, 1: Positive/High)
    v_true_bin = (valence_true > 0).astype(int)
    v_pred_bin = (valence_pred > 0).astype(int)
    a_true_bin = (arousal_true > 0).astype(int)
    a_pred_bin = (arousal_pred > 0).astype(int)

    v_acc = accuracy_score(v_true_bin, v_pred_bin)
    a_acc = accuracy_score(a_true_bin, a_pred_bin)
    
    # Quadrant accuracy: Both Valence and Arousal signs must match
    quad_match = (v_true_bin == v_pred_bin) & (a_true_bin == a_pred_bin)
    quadrant_acc = np.mean(quad_match)

    print(f"\n" + "="*40)
    print(f"📊 GHCMA ACCURACY REPORT")
    print(f"="*40)
    print(f"Valence Accuracy:    {v_acc*100:.2f}% (Positive vs Negative)")
    print(f"Arousal Accuracy:    {a_acc*100:.2f}% (High vs Low)")
    print(f"Quadrant Accuracy:   {quadrant_acc*100:.2f}% (Correct Emotion Zone)")
    print(f"Mean Absolute Error: {mean_absolute_error(labels, preds):.4f}")
    print(f"="*40 + "\n")

    # 3. Setup Figure
    plt.style.use('seaborn-v0_8-whitegrid')
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # --- PLOT 1: VALENCE REGRESSION ---
    sns.regplot(x=valence_true, y=valence_pred, ax=axes[0], scatter_kws={'alpha':0.4}, line_kws={'color':'red'})
    axes[0].set_title(f'Valence: Actual vs Predicted\n(R²: {r2_score(valence_true, valence_pred):.3f})')
    axes[0].set_xlabel('Ground Truth')
    axes[0].set_ylabel('GHCMA Prediction')

    # --- PLOT 2: AROUSAL REGRESSION ---
    sns.regplot(x=arousal_true, y=arousal_pred, ax=axes[1], scatter_kws={'alpha':0.4}, line_kws={'color':'blue'})
    axes[1].set_title(f'Arousal: Actual vs Predicted\n(R²: {r2_score(arousal_true, arousal_pred):.3f})')
    axes[1].set_xlabel('Ground Truth')
    axes[1].set_ylabel('GHCMA Prediction')

    # --- PLOT 3: AFFECTIVE CIRCUMPLEX MAP ---
    axes[2].scatter(valence_true, arousal_true, alpha=0.3, label='Ground Truth', color='gray')
    axes[2].scatter(valence_pred, arousal_pred, alpha=0.5, label='GHCMA Prediction', color='green', marker='x')
    axes[2].axhline(0, color='black', lw=1)
    axes[2].axvline(0, color='black', lw=1)
    axes[2].set_xlim(-1.1, 1.1)
    axes[2].set_ylim(-1.1, 1.1)
    axes[2].set_title('Affective Circumplex Projection')
    axes[2].set_xlabel('Valence (Unpleasant -> Pleasant)')
    axes[2].set_ylabel('Arousal (Calm -> Excited)')
    axes[2].legend()

    plt.tight_layout()
    # Save using the path object
    save_path = output_dir / "final_evaluation_plots.png"
    plt.savefig(save_path, dpi=300)
    print(f"✓ Visualization saved to {save_path}")
    plt.show()