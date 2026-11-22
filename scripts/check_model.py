"""Check EEGNet model architecture."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.models import build_eegnet
import torch

model = build_eegnet(n_chans=22, n_outputs=4, n_times=501)

print("="*60)
print("EEGNet Model Architecture")
print("="*60)
print(model)
print("\n" + "="*60)
print("Parameter counts:")
print("="*60)
total = 0
for name, param in model.named_parameters():
    params = param.numel()
    total += params
    print(f"{name:40s} {params:8d}")
print("="*60)
print(f"{'TOTAL':40s} {total:8d}")
print("="*60)

# Test forward pass
x = torch.randn(1, 22, 501)
print(f"\nInput shape: {x.shape}")
y = model(x)
print(f"Output shape: {y.shape}")
print(f"Output logits: {y[0].detach().numpy()}")