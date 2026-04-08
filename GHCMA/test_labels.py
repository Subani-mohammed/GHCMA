import pandas as pd
from pathlib import Path

def load_affec_labels(subject, run, data_root):
    events_path = (
        Path(data_root)
        / "core"
        / subject
        / f"{subject}_task-fer_run-{run}_events.tsv"
    )

    if not events_path.exists():
        raise FileNotFoundError(f"Events file missing: {events_path}")

    events = pd.read_csv(events_path, sep="\t")

    labels = events[
        [
            "felt_arousal",
            "felt_valence",
            "perceived_arousal",
            "perceived_valence",
        ]
    ].values.astype("float32")

    return labels


if __name__ == "__main__":
    DATA_ROOT = "/home/xxxxx/PROJECT/GHCMA/data/raw/Affec_Dataset"

    labels = load_affec_labels("sub-acl", 0, DATA_ROOT)

    print("Shape:", labels.shape)
    print("First 5 rows:\n", labels[:5])
    print("Min:", labels.min(), "Max:", labels.max())
