"""Configuration for EEG MI project."""
from pathlib import Path

DATA_DIR = Path("data")
RESULTS_DIR = Path("results")
FIGURES_DIR = Path("figures")
CHECKPOINTS_DIR = RESULTS_DIR / "checkpoints"
PREDICTIONS_DIR = RESULTS_DIR / "predictions"   # y_true / y_pred .npz files for the confusion matrices

for d in [DATA_DIR, RESULTS_DIR, FIGURES_DIR, CHECKPOINTS_DIR, PREDICTIONS_DIR]:
    d.mkdir(exist_ok=True, parents=True)

DEFAULT_HPARAMS = {
    "n_channels": 22,
    "n_classes": 4,
    "sfreq": 250,
    "low_cut": 4.0,
    "high_cut": 38.0,
    "tmin": 0.5,
    "tmax": 2.5,
    "batch_size": 32,
    "max_epochs": 50,
    "learning_rate": 1e-3,
    "fine_tune_lr": 1e-4,
    "k_values": [8, 16, 32, 64],
    "n_seeds": 5,
}

LABEL_MAP = {0: "left_hand", 1: "right_hand", 2: "feet", 3: "tongue"}
BCI_IV_2A_INFO = {"n_subjects": 9, "n_sessions": 2}
