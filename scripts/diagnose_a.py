"""Standalone diagnostic for Condition A (subject 1). Independent of src/train.py.

Check 1: CSP + LDA on session T -> session E. If this is far above 25%, data/labels/sessions are fine.
Check 2: EEGNet trained 100 epochs with NO early stopping. Prints train/val/test accuracy.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from mne.decoding import CSP
from braindecode.models import EEGNet

from src.data import load_subject, fit_normalization_stats, apply_normalization

SUBJECT = int(sys.argv[1]) if len(sys.argv) > 1 else 1
torch.manual_seed(0)
np.random.seed(0)

d = load_subject(SUBJECT)
X, y, ses = d["X"], d["y"], d["session"]
XT, yT = X[ses == "T"], y[ses == "T"]
XE, yE = X[ses == "E"], y[ses == "E"]
print(f"Subject {SUBJECT}: T {XT.shape}, E {XE.shape}, "
      f"T classes {np.bincount(yT)}, E classes {np.bincount(yE)}")

# ---- Check 1: CSP + LDA (no neural net) ----
csp = CSP(n_components=8, log=True)
Ftr = csp.fit_transform(XT.astype(np.float64), yT)
lda = LinearDiscriminantAnalysis().fit(Ftr, yT)
acc_csp = lda.score(csp.transform(XE.astype(np.float64)), yE)
print(f"\n[Check 1] CSP+LDA  train T -> test E accuracy: {acc_csp:.3f}  (chance 0.25)")

# ---- Check 2: EEGNet, no early stopping ----
Xtr, Xva, ytr, yva = train_test_split(XT, yT, test_size=0.2, stratify=yT, random_state=0)
stats = fit_normalization_stats(Xtr)  # train part only
Xtr, Xva, XEn = (apply_normalization(a, stats).astype(np.float32) for a in (Xtr, Xva, XE))
print("After normalization, train mean/std:", float(Xtr.mean()), float(Xtr.std()))

def T(a, dt=torch.float32):
    return torch.as_tensor(a, dtype=dt)

xtr, xva, xte = T(Xtr), T(Xva), T(XEn)
ytr_t, yva_t, yte_t = T(ytr, torch.long), T(yva, torch.long), T(yE, torch.long)

model = EEGNet(n_chans=22, n_outputs=4, n_times=Xtr.shape[2])
bn_layers = [m for m in model.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)]
print("BatchNorm momenta in model:", sorted({m.momentum for m in bn_layers}))
BN_MOM = float(sys.argv[2]) if len(sys.argv) > 2 else None
if BN_MOM is not None:
    for m in bn_layers:
        m.momentum = BN_MOM
    print("BatchNorm momentum overridden to", BN_MOM)
model.eval()
with torch.no_grad():
    out = model(xtr[:4])
print("Model output shape:", tuple(out.shape))
log_probs = bool(torch.allclose(out.exp().sum(1), torch.ones(4), atol=1e-3))
print("Model output looks like log-softmax:", log_probs)
loss_fn = nn.NLLLoss() if log_probs else nn.CrossEntropyLoss()
print("Using loss:", loss_fn.__class__.__name__)

opt = torch.optim.Adam(model.parameters(), lr=1e-3)

def acc(x, yt):
    model.eval()
    with torch.no_grad():
        return (model(x).argmax(1) == yt).float().mean().item()

print("\n[Check 2] EEGNet, 100 epochs, no early stopping")
print("epoch  train_loss  train_acc  val_acc  test_acc")
for ep in range(1, 101):
    model.train()
    perm = torch.randperm(len(xtr))
    losses = []
    for i in range(0, len(perm), 64):
        idx = perm[i:i + 64]
        opt.zero_grad()
        loss = loss_fn(model(xtr[idx]), ytr_t[idx])
        loss.backward()
        opt.step()
        losses.append(loss.item())
    if ep == 1 or ep % 10 == 0:
        print(f"{ep:5d}  {np.mean(losses):10.4f}  {acc(xtr, ytr_t):9.3f}  "
              f"{acc(xva, yva_t):7.3f}  {acc(xte, yte_t):8.3f}")