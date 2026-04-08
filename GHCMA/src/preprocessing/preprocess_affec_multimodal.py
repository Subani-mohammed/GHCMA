#!/usr/bin/env python3
"""
AFFEC MULTIMODAL PREPROCESSOR - FINAL VERSION (MODALITY-SPECIFIC PHYSIO)
=========================================================================

Updated to read from actual physio modality roots:
✓ gaze, pupil, cursor, gsr, videostream (sub-*/beh/*_recording-<mod>_physio.tsv.gz)
✓ EEG from eeg/sub-*/eeg/*.edf
✓ Events & labels from core/sub-*/sub-*_events.tsv
✓ Fast CPU resampling via SciPy
✓ Robust error handling and logging

Dataset structure (after full extraction):
  data/raw/Affec_Dataset/
    core/
      sub-*/
        sub-*_task-fer_run-*_events.tsv
        beh/
          sub-*_task-fer_run-*_beh.tsv (labels only)
    gaze/
      sub-*/
        beh/
          sub-*_task-fer_run-*_recording-gaze_physio.tsv.gz
    pupil/
      sub-*/
        beh/
          sub-*_task-fer_run-*_recording-pupil_physio.tsv.gz
    cursor/
      sub-*/
        beh/
          sub-*_task-fer_run-*_recording-cursor_physio.tsv.gz
    gsr/
      sub-*/
        beh/
          sub-*_task-fer_run-*_recording-gsr_physio.tsv.gz
    videostream/
      sub-*/
        beh/
          sub-*_task-fer_run-*_recording-videostream_physio.tsv.gz
    eeg/
      sub-*/
        eeg/
          sub-*_task-fer_run-*_eeg.edf

Usage:
  python -m src.preprocessing.preprocess_affec_multimodal --subject sub-acl --run 0 --verbose
  python -m src.preprocessing.preprocess_affec_multimodal --all > preprocess.log 2>&1

Output:
  data/processed/
    eeg_features/        (63, 1024) per trial
    facial_features/     (160, 714) per trial
    pupil_features/      (596, 21) per trial
    cursor_features/     (248, 4) per trial
    gsr_features/        (200, 40) per trial
    labels/              continuous [valence, arousal] in [-1, 1]
    manifests/           JSON + CSV per run

Author: GHCMA Project
Version: 4.0.0 (Modality-Specific Physio)
Date: 2025-12-04
"""

from pathlib import Path
import argparse
import json
import logging
import sys
import gc
import math
from typing import Optional, List, Dict, Tuple, Any
from datetime import datetime

import numpy as np
import pandas as pd
from scipy.signal import resample as scipy_resample, resample_poly as scipy_resample_poly
import warnings

warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", category=UserWarning)

# Optional MNE for EEG
try:
    import mne
    MNE_AVAILABLE = True
except Exception:
    mne = None
    MNE_AVAILABLE = False

# ============================================================================
# LOGGER
# ============================================================================
logger = logging.getLogger("affec_preprocess")
logger.setLevel(logging.DEBUG)
ch = logging.StreamHandler(sys.stdout)
ch.setLevel(logging.INFO)
ch.setFormatter(logging.Formatter("%(asctime)s - %(levelname)s - %(message)s"))
logger.addHandler(ch)

# ============================================================================
# CONFIGURATION
# ============================================================================

# Paths (modality-specific roots)
DATA_ROOT = Path("/home/xxxxx/PROJECT/GHCMA/data/raw/Affec_Dataset")
CORE_ROOT = DATA_ROOT / "core"
EEG_ROOT = DATA_ROOT / "eeg"
GAZE_ROOT = DATA_ROOT / "gaze"
PUPIL_ROOT = DATA_ROOT / "pupil"
CURSOR_ROOT = DATA_ROOT / "cursor"
GSR_ROOT = DATA_ROOT / "gsr"
FACIAL_ROOT = DATA_ROOT / "videostream"
OUT_ROOT = Path("/home/xxxxx/PROJECT/GHCMA/data/processed")

LOG_ROOT = Path("/home/xxxxx/PROJECT/GHCMA/logs/preprocessed_log")
LOG_ROOT.mkdir(parents=True, exist_ok=True)

# Output directories
MODALITY_OUT = {
    "eeg": OUT_ROOT / "eeg_features",
    "facial": OUT_ROOT / "facial_features",
    "pupil": OUT_ROOT / "pupil_features",
    "cursor": OUT_ROOT / "cursor_features",
    "gsr": OUT_ROOT / "gsr_features",
    "gaze": OUT_ROOT / "gaze_features",
    "labels": OUT_ROOT / "labels",
    "manifests": OUT_ROOT / "manifests",
}

# Sampling rates
FS_RATES = {
    "eeg": 256.0,
    "facial": 40.0,
    "pupil": 149.0,
    "cursor": 62.0,
    "gsr": 50.0,
    "gaze": 62.0,

}

# Window parameters
FIXED_DURATION_SEC = 3.0
WINDOW_OFFSET_PRE = 1.0
SEGMENT_LEN = FIXED_DURATION_SEC + WINDOW_OFFSET_PRE

# Target dimensions
TARGET_DIMS = {
    "eeg": (63, int(FS_RATES["eeg"] * SEGMENT_LEN)),
    "facial": (int(FS_RATES["facial"] * SEGMENT_LEN), 714),
    "pupil": (int(FS_RATES["pupil"] * SEGMENT_LEN), 21),
    "cursor": (int(FS_RATES["cursor"] * SEGMENT_LEN), 4),
    "gsr": (int(FS_RATES["gsr"] * SEGMENT_LEN), 40),
    "gaze": (int(FS_RATES["gaze"] * SEGMENT_LEN), 16),  # ← gaze channels
}

# Padding modes
PAD_MODES = {
    "eeg": "edge",
    "facial": "reflect",
    "pupil": "reflect",
    "cursor": "edge",
    "gsr": "reflect",
    "gaze": "reflect",
}

# EEG channels (10-20 placement)
CANONICAL_EEG_CHANNELS = [
    "Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8", "FC5", "FC1", "FC2", "FC6",
    "T7", "C3", "Cz", "C4", "T8", "TP9", "CP5", "CP1", "CP2", "CP6", "TP10",
    "P7", "P3", "Pz", "P4", "P8", "O1", "Oz", "O2", "AF7", "AF3", "AF4", "AF8",
    "F5", "F1", "F2", "F6", "FC3", "FCz", "FC4", "C5", "C1", "C2", "C6",
    "CP3", "CPz", "CP4", "TP7", "TP8", "P5", "P1", "P2", "P6", "PO7", "PO3",
    "PO4", "PO8",
][:63]

# ============================================================================
# UTILITY
# ============================================================================

def ensure_dirs() -> None:
    """Create output directories."""
    for out_dir in MODALITY_OUT.values():
        out_dir.mkdir(parents=True, exist_ok=True)
    logger.info("Output directories ready: %s", OUT_ROOT.resolve())


def _find_time_column(df: pd.DataFrame) -> Optional[str]:
    """Find time/onset column in DataFrame."""
    if df is None or df.empty or len(df) < 3:
        return None
    cols = list(df.columns)
    lower = [c.lower() for c in cols]
    for cand in ("onset", "time", "timestamp", "t", "time_sec", "seconds", "ms", "system_time"):
        if cand in lower:
            return cols[lower.index(cand)]
    numeric = df.select_dtypes(include=[np.number])
    for c in numeric.columns:
        try:
            arr = pd.to_numeric(numeric[c], errors="coerce").dropna().to_numpy()
            if len(arr) > 2 and np.all(np.diff(arr) >= 0):
                return c
        except Exception:
            continue
    return None


# ============================================================================
# LOAD PHYSIO FROM MODALITY-SPECIFIC ROOTS
# ============================================================================

def load_physio_tsv_gz(
    root: Path,
    subject: str,
    run: int,
    mod_tag: str
) -> Optional[pd.DataFrame]:
    """
    Load physiological data from modality-specific root.
    
    Path pattern: {root}/sub-{subject}/beh/sub-{subject}_task-fer_run-{run}_recording-{mod_tag}_physio.tsv.gz
    
    Handles gzip compression automatically.
    """
    path = root / subject / "beh" / f"{subject}_task-fer_run-{run}_recording-{mod_tag}_physio.tsv.gz"
    
    if not path.exists():
        logger.debug("Physio file not found: %s", path)
        return None
    
    try:
        # Read gzip-compressed TSV
        df = pd.read_csv(path, sep="\t", compression="gzip")
        
        # Coerce numeric
        time_col = _find_time_column(df)
        for col in df.columns:
            if col != time_col:
                try:
                    df[col] = pd.to_numeric(df[col], errors="coerce")
                except Exception:
                    pass
        
        df = df.fillna(0)
        
        logger.debug("Loaded physio %s from %s (shape %s)", mod_tag, path.name, df.shape)
        return df
        
    except Exception as e:
        logger.debug("Failed to load physio %s: %s", path, e)
        return None

def load_all_physio(subject: str, run: int) -> Dict[str, Optional[pd.DataFrame]]:
    """Load all modality-specific physio for subject+run."""
    return {
        "facial": load_physio_tsv_gz(FACIAL_ROOT, subject, run, "videostream"),
        "pupil": load_physio_tsv_gz(PUPIL_ROOT, subject, run, "pupil"),
        "cursor": load_physio_tsv_gz(CURSOR_ROOT, subject, run, "cursor"),
        "gsr": load_physio_tsv_gz(GSR_ROOT, subject, run, "gsr"),
        "gaze": load_physio_tsv_gz(GAZE_ROOT, subject, run, "gaze"),
    }


# ============================================================================
# RESAMPLING
# ============================================================================

def _fast_resample(vals: np.ndarray, target_time: int) -> np.ndarray:
    """Resample along time axis."""
    if vals is None or vals.size == 0:
        return np.zeros((target_time, 0), dtype=np.float32)
    
    T_in = vals.shape[0]
    if T_in == target_time:
        return vals

    try:
        common = math.gcd(T_in, target_time)
        up = target_time // common
        down = T_in // common
        return scipy_resample_poly(vals, up, down, axis=0).astype(np.float32)
    except Exception:
        return scipy_resample(vals, target_time, axis=0).astype(np.float32)


# ============================================================================
# FEATURE EXTRACTION
# ============================================================================

def extract_physio_poly(
    df: Optional[pd.DataFrame],
    onset: float,
    modality: str
) -> np.ndarray:
    """Extract fixed-duration physiological window."""
    target_time, target_feat = TARGET_DIMS[modality]
    
    if df is None or df.empty or df.select_dtypes(include=[np.number]).empty:
        return np.zeros((target_time, target_feat), dtype=np.float32)

    time_col = _find_time_column(df)
    seg = pd.DataFrame()

    # Time-based slicing
    if time_col:
        times = pd.to_numeric(df[time_col], errors="coerce").to_numpy(dtype=np.float64)
        
        # Convert ms to seconds if needed
        if len(times) > 1:
            valid_times = times[~np.isnan(times)]
            if len(valid_times) > 1:
                median_dt = float(np.median(np.diff(valid_times)))
                if median_dt > 1.0:
                    times = times / 1000.0
        
        # Extract window
        t_start = onset - WINDOW_OFFSET_PRE
        t_end = t_start + FIXED_DURATION_SEC
        mask = (times >= t_start) & (times < t_end)
        seg = df.loc[mask].copy()
        
        # Fallback: index-based
        if seg.empty:
            valid_times = times[~np.isnan(times)]
            if len(valid_times) > 3:
                est_fs = 1.0 / float(np.median(np.diff(valid_times)))
            else:
                est_fs = FS_RATES.get(modality, 50.0)
            start_idx = max(0, int(round((onset - WINDOW_OFFSET_PRE) * est_fs)))
            est_len = int(round(FIXED_DURATION_SEC * est_fs))
            seg = df.iloc[start_idx:start_idx + est_len].copy()
    else:
        # Index-based slicing
        fs = FS_RATES.get(modality, 50.0)
        start_idx = max(0, int(round((onset - WINDOW_OFFSET_PRE) * fs)))
        est_len = int(round(FIXED_DURATION_SEC * fs))
        seg = df.iloc[start_idx:start_idx + est_len].copy()

    if seg.empty:
        return np.zeros((target_time, target_feat), dtype=np.float32)

    numeric = seg.select_dtypes(include=[np.number])
    if time_col and time_col in numeric.columns:
        numeric = numeric.drop(columns=[time_col], errors="ignore")
    
    if numeric.empty:
        return np.zeros((target_time, target_feat), dtype=np.float32)

    vals = numeric.to_numpy(dtype=np.float32)
    vals = np.nan_to_num(vals, nan=0.0, posinf=0.0, neginf=0.0)
    
    T_in, F_in = vals.shape
    if T_in == 0:
        return np.zeros((target_time, target_feat), dtype=np.float32)

    # Resample time
    vals = _fast_resample(vals, target_time)

    # Ensure exact dimensions
    if vals.shape[0] < target_time:
        pad_rows = target_time - vals.shape[0]
        vals = np.pad(vals, ((0, pad_rows), (0, 0)), mode=PAD_MODES.get(modality, "edge"))
    elif vals.shape[0] > target_time:
        vals = vals[:target_time, :]

    if vals.shape[1] < target_feat:
        pad_feat = np.zeros((target_time, target_feat - vals.shape[1]), dtype=np.float32)
        vals = np.hstack([vals, pad_feat])
    elif vals.shape[1] > target_feat:
        vals = vals[:, :target_feat]

    return vals.astype(np.float32)


def extract_gsr_features_fast(
    df: Optional[pd.DataFrame],
    onset: float
) -> np.ndarray:
    """Extract GSR features (fast, no peak detection)."""
    target_time, target_feat = TARGET_DIMS["gsr"]
    seg = extract_physio_poly(df, onset, "gsr")
    
    if seg.shape[1] == 0:
        gsr_signal = np.zeros(target_time, dtype=np.float32)
    else:
        gsr_signal = seg[:, 0].astype(float)

    mean_val = float(np.mean(gsr_signal) if gsr_signal.size else 0.0)
    std_val = float(np.std(gsr_signal) if gsr_signal.size else 0.0)
    min_val = float(np.min(gsr_signal) if gsr_signal.size else 0.0)
    max_val = float(np.max(gsr_signal) if gsr_signal.size else 0.0)

    base_feats = [mean_val, std_val, min_val, max_val]
    feat_vec = np.array((base_feats * ((target_feat // len(base_feats)) + 1))[:target_feat],
                        dtype=np.float32)
    tiled = np.tile(feat_vec.reshape(1, -1), (target_time, 1))
    return tiled.astype(np.float32)


# ============================================================================
# EEG
# ============================================================================

def load_eeg(subject: str, run: int) -> Optional[Any]:
    """Load EEG from .edf file."""
    if not MNE_AVAILABLE:
        return None

    candidates = [
        EEG_ROOT / subject / "eeg" / f"{subject}_task-fer_run-{run}_eeg.edf",
        EEG_ROOT / subject / f"{subject}_task-fer_run-{run}_eeg.edf",
        CORE_ROOT / subject / f"{subject}_task-fer_run-{run}_eeg.edf",
    ]
    eeg_path = None
    for p in candidates:
        if p.exists():
            eeg_path = p
            break
    
    if eeg_path is None:
        logger.debug("No EEG file found for %s run %d", subject, run)
        return None

    try:
        raw = mne.io.read_raw_edf(str(eeg_path), preload=True, verbose="ERROR")
        
        try:
            raw.filter(1.0, 80.0, fir_design="firwin", verbose=False)
        except Exception:
            pass
        
        try:
            raw._data = np.clip(raw._data, -200.0, 200.0)
        except Exception:
            pass
        
        try:
            if raw.info.get("sfreq", None) != FS_RATES["eeg"]:
                raw.resample(FS_RATES["eeg"], npad="auto")
        except Exception:
            pass
        
        return raw
        
    except Exception as e:
        logger.error("Failed to load EEG %s: %s", eeg_path, e)
        return None


def extract_eeg_window(raw: Any, onset: float) -> np.ndarray:
    """Extract EEG window."""
    target_ch, target_time = TARGET_DIMS["eeg"]
    
    if raw is None:
        return np.zeros((target_ch, target_time), dtype=np.float32)
    
    try:
        fs = raw.info["sfreq"]
    except Exception:
        fs = FS_RATES["eeg"]
    
    start_sample = int(round((onset - WINDOW_OFFSET_PRE) * fs))
    end_sample = start_sample + target_time
    
    n_times = getattr(raw, "n_times", None)
    if n_times is None:
        try:
            n_times = raw._data.shape[1]
        except Exception:
            n_times = 0
    
    safe_start = max(0, start_sample)
    safe_end = min(n_times, end_sample) if n_times else end_sample
    
    try:
        data = raw.get_data(start=safe_start, stop=safe_end)
    except Exception:
        try:
            data = raw._data[:, safe_start:safe_end]
        except Exception:
            data = None

    # 🔴 CRITICAL FIX: handle empty EEG windows safely
    if data is None or data.size == 0 or data.shape[1] == 0:
        return np.zeros((target_ch, target_time), dtype=np.float32)

    pad_pre = max(0, safe_start - start_sample)
    pad_post = max(0, end_sample - safe_end)

    if pad_pre > 0 or pad_post > 0:
        data = np.pad(
            data,
            ((0, 0), (pad_pre, pad_post)),
            mode="constant"  # ← constant is SAFE for edge cases
        )


    
    ch_names = raw.info.get("ch_names", []) if hasattr(raw, "info") else []
    name_to_idx = {name: i for i, name in enumerate(ch_names) if name in CANONICAL_EEG_CHANNELS}
    
    reordered = np.zeros((target_ch, data.shape[1]), dtype=np.float32)
    for i, canon in enumerate(CANONICAL_EEG_CHANNELS):
        if i >= target_ch:
            break
        if canon in name_to_idx:
            reordered[i] = data[name_to_idx[canon]]
    
    return reordered.astype(np.float32)


# ============================================================================
# MANIFEST
# ============================================================================

def save_dual_manifest(
    manifest: List[Dict[str, Any]],
    subject: str,
    run: int
) -> None:
    """Save manifest as JSON and CSV."""
    if not manifest:
        return
    
    json_path = MODALITY_OUT["manifests"] / f"{subject}_run-{run}_manifest.json"
    try:
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2)
        logger.debug("Saved manifest JSON: %s", json_path.name)
    except Exception as e:
        logger.error("Failed to write manifest json %s: %s", json_path, e)

    csv_path = MODALITY_OUT["manifests"] / f"{subject}_run-{run}_manifest.csv"
    try:
        man_df = pd.DataFrame(manifest)
        if "paths" in man_df.columns:
            try:
                paths_df = pd.json_normalize(man_df["paths"])
                man_df = pd.concat([man_df.drop(columns=["paths"]), paths_df], axis=1)
            except Exception:
                pass
        man_df.to_csv(csv_path, index=False)
        logger.debug("Saved manifest CSV: %s", csv_path.name)
    except Exception as e:
        logger.error("Failed to write manifest csv %s: %s", csv_path, e)



# ======================================================================
# RUN DISCOVERY
# ======================================================================

def _discover_runs_for_subject(subject: str) -> List[int]:
    """
    Discover all valid runs for a subject using AFFEC core events files.
    """
    runs = set()
    base = CORE_ROOT / subject

    if not base.exists():
        return []

    for p in base.glob(f"{subject}_task-fer_run-*_events.tsv"):
        try:
            run_str = p.name.split("run-")[1].split("_")[0]
            runs.add(int(run_str))
        except Exception:
            continue

    return sorted(runs)


# ======================================================================
# LOAD CONTINUOUS VA LABELS
# ======================================================================

def load_va_labels(subject: str, run: int) -> pd.DataFrame:
    """
    Load continuous Valence–Arousal labels from AFFEC beh.tsv
    Uses SELF-REPORTED felt emotion (f_emotion_v, f_emotion_a)
    """
    beh_path = (
        CORE_ROOT / subject / "beh" /
        f"{subject}_task-fer_run-{run}_beh.tsv"
    )

    if not beh_path.exists():
        raise FileNotFoundError(f"Missing beh file: {beh_path}")

    beh_df = pd.read_csv(beh_path, sep="\t")

    required_cols = ["trial", "f_emotion_v", "f_emotion_a"]
    missing = [c for c in required_cols if c not in beh_df.columns]

    if missing:
        raise ValueError(
            f"Missing required columns in {beh_path.name}: {missing}\n"
            f"Available columns: {list(beh_df.columns)}"
        )

    beh_df = beh_df[["trial", "f_emotion_v", "f_emotion_a"]].copy()

    beh_df.rename(
        columns={
            "f_emotion_v": "felt_valence",
            "f_emotion_a": "felt_arousal",
        },
        inplace=True,
    )

    beh_df["trial"] = beh_df["trial"].astype(int)
    beh_df["felt_valence"] = beh_df["felt_valence"].astype(float)
    beh_df["felt_arousal"] = beh_df["felt_arousal"].astype(float)

    return beh_df


# ======================================================================
# BUILD CONTINUOUS LABEL (VALENCE–AROUSAL)
# ======================================================================

def build_labels_continuous(
    trial_row: pd.Series,
    beh_df: pd.DataFrame
) -> np.ndarray:
    """
    Continuous emotion label for AFFEC.
    Returns normalized [valence, arousal] in range [-1, 1].
    """
    if "trial" in trial_row:
        trial_id = int(trial_row["trial"])
    elif "trial_nr" in trial_row:
        trial_id = int(trial_row["trial_nr"])
    else:
        raise KeyError("No trial identifier found in events.tsv")

    row = beh_df[beh_df["trial"] == trial_id]

    if row.empty:
        raise ValueError(f"No VA label for trial {trial_id}")

    valence_raw = float(row["felt_valence"].values[0])
    arousal_raw = float(row["felt_arousal"].values[0])

    # Normalize from [1–9] → [-1, 1]
    valence = (valence_raw - 5.0) / 4.0
    arousal = (arousal_raw - 5.0) / 4.0

    return np.array([valence, arousal], dtype=np.float32)

def process_subject_run(subject: str, run: int, dry_run: bool = False) -> Dict[str, int]:
    logger.info("Processing %s run %d...", subject, run)
    manifest = []

    ev_path = CORE_ROOT / subject / f"{subject}_task-fer_run-{run}_events.tsv"
    if not ev_path.exists():
        logger.warning("Missing events file: %s", ev_path)
        return {k: 0 for k in MODALITY_OUT.keys()}

    events = pd.read_csv(ev_path, sep="\t")

    beh_df = load_va_labels(subject, run)

    filter_col = "flag" if "flag" in events.columns else "trial_type"
    trials = events[events[filter_col].astype(str).str.lower() == "trial"].reset_index(drop=True)

    raw_eeg = load_eeg(subject, run)
    physio_raw = load_all_physio(subject, run)

    counts = {k: 0 for k in MODALITY_OUT.keys()}

    for idx, trial in trials.iterrows():
        trial_id = f"{subject}_run-{run}_trial-{idx:04d}"
        onset = float(trial["onset"])

        eeg = extract_eeg_window(raw_eeg, onset)
        if not dry_run:
            np.save(MODALITY_OUT["eeg"] / f"{trial_id}_eeg.npy", eeg)
        counts["eeg"] += 1

        for mod in ["facial", "pupil", "gaze", "cursor"]:
            arr = extract_physio_poly(physio_raw.get(mod), onset, mod)
            if not dry_run:
                np.save(MODALITY_OUT[mod] / f"{trial_id}_{mod}.npy", arr)
            counts[mod] += 1

        gsr = extract_gsr_features_fast(physio_raw.get("gsr"), onset)
        if not dry_run:
            np.save(MODALITY_OUT["gsr"] / f"{trial_id}_gsr.npy", gsr)
        counts["gsr"] += 1

        lbl = build_labels_continuous(trial, beh_df)
        if not dry_run:
            np.save(MODALITY_OUT["labels"] / f"{trial_id}_label.npy", lbl)
        counts["labels"] += 1

        manifest.append({
            "trial_id": trial_id,
            "subject": subject,
            "run": run,
            "onset": onset,
            "valence": float(lbl[0]),
            "arousal": float(lbl[1]),
        })

    save_dual_manifest(manifest, subject, run)
    counts["manifests"] = len(manifest)

    return counts


# ============================================================================
# CLI
# ============================================================================

def discover_subjects() -> List[str]:
    """Find all subjects."""
    subjects = set()
    if CORE_ROOT.exists():
        for d in CORE_ROOT.iterdir():
            if d.is_dir() and d.name.startswith("sub-"):
                subjects.add(d.name)
    if EEG_ROOT.exists():
        for d in EEG_ROOT.iterdir():
            if d.is_dir() and d.name.startswith("sub-"):
                subjects.add(d.name)
    return sorted(subjects)


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="AFFEC Multimodal Preprocessor - Modality-Specific Physio"
    )
    parser.add_argument("--subject", type=str, help="Subject ID (e.g., sub-acl)")
    parser.add_argument("--run", type=int, default=0, help="Run number (default: 0)")
    parser.add_argument("--all", action="store_true", help="Process all subjects")
    parser.add_argument("--dry-run", action="store_true", help="Dry run (no writes)")
    parser.add_argument("--verbose", action="store_true", help="Verbose logging")
    args = parser.parse_args()

    if args.verbose:
        ch.setLevel(logging.DEBUG)

    ensure_dirs()

    log_file = LOG_ROOT / f"preprocess_affec_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
    fh = logging.FileHandler(log_file, mode="w", encoding="utf-8")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(logging.Formatter("%(asctime)s - %(levelname)s - %(message)s"))
    logger.addHandler(fh)

    logger.info("=" * 80)
    logger.info("AFFEC MULTIMODAL PREPROCESSOR - MODALITY-SPECIFIC PHYSIO")
    logger.info("=" * 80)
    logger.info("MNE_AVAILABLE=%s", MNE_AVAILABLE)
    logger.info("Data root: %s", DATA_ROOT.resolve())
    logger.info("Output root: %s", OUT_ROOT.resolve())
    logger.info("=" * 80)

    if args.subject:
        counts = process_subject_run(args.subject, args.run, dry_run=args.dry_run)
        logger.info("Counts: %s", counts)
        return

    if args.all:
        subjects = discover_subjects()
        logger.info("Found %d subjects", len(subjects))
        total = {k: 0 for k in MODALITY_OUT.keys()}
        
        for i, subject in enumerate(subjects, 1):
            logger.info("[%d/%d] Processing %s", i, len(subjects), subject)
            runs = _discover_runs_for_subject(subject)
            if not runs:
                logger.debug("No runs for %s", subject)
                continue
            for run in runs:
                counts = process_subject_run(subject, run, dry_run=args.dry_run)
                for k, v in counts.items():
                    total[k] = total.get(k, 0) + v
        
        logger.info("=" * 80)
        logger.info("PREPROCESSING COMPLETE!")
        logger.info("=" * 80)
        for k, v in sorted(total.items()):
            logger.info("  %s: %d", k, v)
        logger.info("=" * 80)
        logger.info("Log saved to: %s", log_file)
        return

    parser.print_help()


if __name__ == "__main__":
    main()
