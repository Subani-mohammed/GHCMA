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
