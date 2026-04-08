import torch
import numpy as np
import sys
from pathlib import Path # <--- CRITICAL FIX: This was missing or not loaded
from train_ghcma_full import MultimodalModel, Config

def run_inference(trial_id, model_path="./models/best_ghcma.pt"):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 1. Initialize same architecture used in training
    modalities = {
        'eeg_features': (63, 1024),
        'facial_features': (160, 714),
        'pupil_features': (596, 21),
        'cursor_features': (248, 4),
        'gsr_features': (200, 40),
    }
    model = MultimodalModel(modalities, Config).to(device)
    
    # 2. Load the best saved weights
    if not Path(model_path).exists():
        print(f"❌ Error: Model file {model_path} not found.")
        return

    checkpoint = torch.load(model_path, map_location=device)
    model.load_state_dict(checkpoint['model_state'])
    model.eval() 
    print(f"✓ Loaded model from epoch {checkpoint['epoch']} (Val R²: {checkpoint['val_r2']:.4f})")

    # 3. Load sample data
    data_dir = Path("./data/processed")
    trial_data = {}
    
    try:
        for mod, shape in modalities.items():
            suffix = mod.split('_')[0]
            # Find the specific file for this trial
            search_pattern = f"{mod}/*_trial-{trial_id:04d}_{suffix}.npy"
            found_files = list(data_dir.glob(search_pattern))
            
            if not found_files:
                raise FileNotFoundError(f"Missing data for {mod} (Trial {trial_id})")
                
            path = found_files[0]
            feat = torch.from_numpy(np.load(path)).unsqueeze(0).to(device)
            trial_data[mod] = feat

        # 4. Predict
        with torch.no_grad():
            prediction = model(trial_data)
            valence, arousal = prediction[0].cpu().numpy()

        print(f"\n--- Prediction for Trial {trial_id} ---")
        print(f"Predicted Valence: {valence:+.4f}")
        print(f"Predicted Arousal: {arousal:+.4f}")
        
        v_type = "Positive" if valence > 0 else "Negative"
        a_type = "High" if arousal > 0 else "Low"
        print(f"Mood Category: {v_type} Valence, {a_type} Arousal")

    except Exception as e:
        print(f"❌ Inference failed: {e}")

if __name__ == "__main__":
    # Test with trial 12
    run_inference(trial_id=12)