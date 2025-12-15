"""Model and loss implementations for the Viscoelastic Instability project.

This package is designed to run experiments on the `viscoelastic_instability`
dataset from PolymathicAI's The Well.

Key components
- ConvNeXt-style U-Net backbone
- Optional CBAM attention blocks
- Optional ConvLSTM temporal bottleneck
- VRMSE-based loss and a spatial-gradient regularizer
"""

from .cbam import CBAM
from .convlstm import ConvLSTM
from .convnext_unet import ConvNeXtUNet, ConvNeXtUNetConfig
from .losses import vrmse_loss, gradient_mse, vrmse_plus_grad

__all__ = [
    "CBAM",
    "ConvLSTM",
    "ConvNeXtUNet",
    "ConvNeXtUNetConfig",
    "vrmse_loss",
    "gradient_mse",
    "vrmse_plus_grad",
]
