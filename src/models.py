"""Model creation utilities."""
import torch
from braindecode.models import EEGNet


def build_eegnet(
    n_chans: int = 22,
    n_outputs: int = 4,
    n_times: int = 501,
    bn_momentum: float = 0.1,
) -> EEGNet:
    """
    Build EEGNet model for motor imagery classification.

    Args:
        n_chans: Number of EEG channels (22 for BCI Competition IV-2a).
        n_outputs: Number of output classes (4 for MI: left/right hand, feet, tongue).
        n_times: Number of time samples in the input window (501 for 2.0s at 250Hz).
        bn_momentum: Momentum applied to every BatchNorm layer. braindecode 2.0.0
            builds EEGNet with BatchNorm momentum=0.01. With so small a momentum the
            running mean/var used in eval mode adapt very slowly, so they lag behind
            the weights during training and the model predicts a single class for
            dozens of epochs (chance-level accuracy). The PyTorch default of 0.1
            fixes this (standalone diagnostic: subject 1 reached ~70% test accuracy).

    Returns:
        EEGNet model instance.
    """
    model = EEGNet(
        n_chans=n_chans,
        n_outputs=n_outputs,
        n_times=n_times,
        final_conv_length='auto',
        pool_mode='mean',
        F1=8,
        D=2,
        F2=None,  # Let braindecode compute F2 = F1 * D automatically
        kernel_length=64,
        drop_prob=0.25,
    )

    # Override the library's BatchNorm momentum on every BatchNorm layer (see docstring).
    for m in model.modules():
        if isinstance(m, torch.nn.modules.batchnorm._BatchNorm):
            m.momentum = bn_momentum

    return model