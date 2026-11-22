"""Debug script to diagnose Condition A training issues."""
import sys
from pathlib import Path
import torch
import numpy as np
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data import load_subject, fit_normalization_stats, apply_normalization
from src.models import build_eegnet
from src.train import train_model, evaluate
from src.utils import set_seed

def debug_run():
    """Run a single training with detailed diagnostics."""
    subject = 1
    seed = 0
    device = "cpu"
    
    print("="*60)
    print("DEBUG RUN: Subject 1, Seed 0")
    print("="*60)
    
    set_seed(seed)
    
    # Load data
    data = load_subject(subject)
    X_all, y_all, session = data['X'], data['y'], data['session']
    
    print(f"\nData shapes:")
    print(f"  X_all: {X_all.shape}")
    print(f"  y_all: {y_all.shape}")
    print(f"  Unique labels: {np.unique(y_all)}")
    
    # Split into train/test
    train_mask = session == 'T'
    test_mask = session == 'E'
    
    X_train_pool = X_all[train_mask]
    y_train_pool = y_all[train_mask]
    X_test = X_all[test_mask]
    y_test = y_all[test_mask]
    
    print(f"\nSplit:")
    print(f"  Train pool: {X_train_pool.shape}, labels: {np.bincount(y_train_pool)}")
    print(f"  Test: {X_test.shape}, labels: {np.bincount(y_test)}")
    
    # Split train/val
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_pool, y_train_pool,
        test_size=0.2,
        stratify=y_train_pool,
        random_state=seed
    )
    
    print(f"\nTrain/Val split:")
    print(f"  Train: {X_train.shape}, labels: {np.bincount(y_train)}")
    print(f"  Val: {X_val.shape}, labels: {np.bincount(y_val)}")
    
    # Normalize
    norm_stats = fit_normalization_stats(X_train)
    print(f"\nNormalization stats:")
    print(f"  Mean shape: {norm_stats['mean'].shape}, values: {norm_stats['mean'][:3]}")
    print(f"  Std shape: {norm_stats['std'].shape}, values: {norm_stats['std'][:3]}")
    
    X_train = apply_normalization(X_train, norm_stats)
    X_val = apply_normalization(X_val, norm_stats)
    X_test_norm = apply_normalization(X_test, norm_stats)
    
    print(f"\nAfter normalization:")
    print(f"  Train - min: {X_train.min():.3f}, max: {X_train.max():.3f}, mean: {X_train.mean():.3f}, std: {X_train.std():.3f}")
    print(f"  Val - min: {X_val.min():.3f}, max: {X_val.max():.3f}, mean: {X_val.mean():.3f}, std: {X_val.std():.3f}")
    print(f"  Test - min: {X_test_norm.min():.3f}, max: {X_test_norm.max():.3f}, mean: {X_test_norm.mean():.3f}, std: {X_test_norm.std():.3f}")
    
    # Build model
    model = build_eegnet(n_chans=22, n_outputs=4, n_times=501)
    print(f"\nModel created:")
    print(f"  Total parameters: {sum(p.numel() for p in model.parameters())}")
    
    # Test forward pass
    model.eval()
    with torch.no_grad():
        test_input = torch.randn(2, 22, 501)
        test_output = model(test_input)
        print(f"  Test forward pass - input: {test_input.shape}, output: {test_output.shape}")
        print(f"  Output logits (first sample): {test_output[0].numpy()}")
    
    # Train
    print(f"\nTraining for 50 epochs...")
    history, best_epoch = train_model(
        model, X_train, y_train, X_val, y_val,
        lr=1e-3, batch_size=64, max_epochs=50, patience=20, device=device
    )
    
    print(f"\nTraining complete:")
    print(f"  Best epoch: {best_epoch}")
    print(f"  Epochs run: {len(history['train_loss'])}")
    print(f"  Final train loss: {history['train_loss'][-1]:.4f}")
    print(f"  Final val loss: {history['val_loss'][-1]:.4f}")
    print(f"  Final val acc: {history['val_acc'][-1]:.4f}")
    print(f"  Best val loss: {min(history['val_loss']):.4f}")
    
    # Evaluate
    train_acc, train_kappa = evaluate(model, X_train, y_train, device)
    val_acc, val_kappa = evaluate(model, X_val, y_val, device)
    test_acc, test_kappa = evaluate(model, X_test_norm, y_test, device)
    
    print(f"\nFinal evaluation:")
    print(f"  Train: acc={train_acc:.4f}, kappa={train_kappa:.4f}")
    print(f"  Val: acc={val_acc:.4f}, kappa={val_kappa:.4f}")
    print(f"  Test: acc={test_acc:.4f}, kappa={test_kappa:.4f}")
    
    # Check predictions distribution
    model.eval()
    with torch.no_grad():
        test_preds = model(torch.tensor(X_test_norm, dtype=torch.float32)).argmax(dim=1).numpy()
    print(f"\nTest predictions distribution: {np.bincount(test_preds, minlength=4)}")
    print(f"Test true labels distribution: {np.bincount(y_test, minlength=4)}")
    
    # Check if model is just predicting one class
    if len(np.unique(test_preds)) == 1:
        print("\n⚠️ WARNING: Model is predicting only one class!")
    
    print("\n" + "="*60)

if __name__ == '__main__':
    debug_run()