"""Training and evaluation utilities."""
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, cohen_kappa_score
from torch.utils.data import TensorDataset, DataLoader


def _is_improvement(
    es_metric: str, val_acc: float, val_loss: float, best_acc: float, best_loss: float
) -> bool:
    """
    Decide whether the current epoch is better than the best one so far.

    'acc'  : higher validation accuracy wins; on an exact tie, lower validation loss wins.
    'loss' : strictly lower validation loss wins.
    """
    if es_metric == "acc":
        return val_acc > best_acc or (val_acc == best_acc and val_loss < best_loss)
    return val_loss < best_loss


def train_model(
    model: nn.Module,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    lr: float = 1e-3,
    batch_size: int = 64,
    max_epochs: int = 200,
    patience: int = 30,
    device: str = "cpu",
    es_metric: str = "acc",
    min_epochs: int = 30,
) -> tuple[dict, int]:
    """
    Train model with early stopping on a validation split.

    Args:
        model: PyTorch model to train.
        X_train: Training data (n_trials, n_chans, n_times).
        y_train: Training labels (n_trials,).
        X_val: Validation data.
        y_val: Validation labels.
        lr: Learning rate.
        batch_size: Batch size for training.
        max_epochs: Maximum number of epochs.
        patience: Stop after this many consecutive epochs without improvement.
        device: Device to use ('cuda' or 'cpu').
        es_metric: 'acc' selects the best epoch by validation accuracy (ties broken by
            lower validation loss); 'loss' selects by lowest validation loss.
        min_epochs: Early stopping cannot trigger before this many epochs have been run.

    Returns:
        history: Dict with 'train_loss', 'val_loss', 'val_acc' lists per epoch.
        best_epoch: Epoch number (0-indexed) of the selected best epoch. The model
            is left holding the weights of that epoch.
    """
    if es_metric not in ("acc", "loss"):
        raise ValueError(f"es_metric must be 'acc' or 'loss', got {es_metric!r}")

    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    # Create data loaders
    train_dataset = TensorDataset(
        torch.tensor(X_train, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.long)
    )
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

    X_val_t = torch.tensor(X_val, dtype=torch.float32).to(device)
    y_val_t = torch.tensor(y_val, dtype=torch.long).to(device)

    # Training loop with early stopping
    history = {'train_loss': [], 'val_loss': [], 'val_acc': []}
    best_val_acc = -1.0          # so that epoch 0 always counts as the first "best"
    best_val_loss = float('inf')
    best_epoch = 0
    best_state = None
    patience_counter = 0

    for epoch in range(max_epochs):
        # Training phase
        model.train()
        train_loss_sum = 0.0
        train_batches = 0

        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)

            optimizer.zero_grad()
            outputs = model(X_batch)
            loss = criterion(outputs, y_batch)
            loss.backward()
            optimizer.step()

            train_loss_sum += loss.item()
            train_batches += 1

        avg_train_loss = train_loss_sum / train_batches

        # Validation phase
        model.eval()
        with torch.no_grad():
            val_outputs = model(X_val_t)
            val_loss = criterion(val_outputs, y_val_t).item()
            val_preds = val_outputs.argmax(dim=1).cpu().numpy()
            val_acc = accuracy_score(y_val, val_preds)

        history['train_loss'].append(avg_train_loss)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)

        # Early stopping check (criterion chosen by es_metric)
        if _is_improvement(es_metric, val_acc, val_loss, best_val_acc, best_val_loss):
            best_val_acc = val_acc
            best_val_loss = val_loss
            best_epoch = epoch
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1
            # Stopping is not allowed before min_epochs epochs have been completed.
            if patience_counter >= patience and (epoch + 1) >= min_epochs:
                break

    # Restore best-epoch weights (incl. BatchNorm running stats) before any test evaluation
    if best_state is not None:
        model.load_state_dict(best_state)

    return history, best_epoch


def evaluate(model: nn.Module, X: np.ndarray, y: np.ndarray, device: str = "cpu") -> tuple[float, float]:
    """
    Evaluate model and return accuracy and Cohen's kappa.

    Args:
        model: Trained PyTorch model.
        X: Test data (n_trials, n_chans, n_times).
        y: Test labels (n_trials,).
        device: Device to use.

    Returns:
        accuracy: Classification accuracy.
        kappa: Cohen's kappa score.
    """
    model = model.to(device)
    model.eval()

    X_t = torch.tensor(X, dtype=torch.float32).to(device)

    with torch.no_grad():
        outputs = model(X_t)
        preds = outputs.argmax(dim=1).cpu().numpy()

    accuracy = accuracy_score(y, preds)
    kappa = cohen_kappa_score(y, preds)

    return accuracy, kappa