"""
Losses for The Well-style surrogate modeling.

The default metric used in The Well benchmark is VRMSE (Variable RMSE), which
normalizes each output channel by its RMS (or standard deviation) and averages.

We also provide a spatial-gradient MSE regularizer to encourage sharper,
physically plausible outputs (e.g., preserving fronts/filaments).

All functions assume tensors are float and on the same device.
"""

from __future__ import annotations

from typing import Tuple

import torch
import torch.nn.functional as F


def vrmse_loss(y_hat: torch.Tensor, y: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Compute VRMSE between predictions and targets.

    Args:
        y_hat: (B,H,W,F) or (B,F,H,W)
        y:     same shape as y_hat
    """
    if y_hat.shape != y.shape:
        raise ValueError(f"Shape mismatch: y_hat {y_hat.shape} vs y {y.shape}")

    # Convert to (B,F,H,W)
    if y_hat.dim() == 4 and y_hat.shape[1] != y_hat.shape[-1]:
        # assume (B,H,W,F)
        y_hat = y_hat.permute(0, 3, 1, 2)
        y = y.permute(0, 3, 1, 2)

    # per-channel RMSE
    mse = (y_hat - y).pow(2).mean(dim=(0, 2, 3))  # (F,)
    rmse = torch.sqrt(mse + eps)

    # per-channel RMS of target
    rms = torch.sqrt(y.pow(2).mean(dim=(0, 2, 3)) + eps)  # (F,)
    vrmse = (rmse / (rms + eps)).mean()
    return vrmse


def _finite_diff(x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute forward finite differences along H and W for (B,F,H,W)."""
    dx = x[:, :, 1:, :] - x[:, :, :-1, :]
    dy = x[:, :, :, 1:] - x[:, :, :, :-1]
    return dx, dy


def gradient_mse(y_hat: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """MSE on spatial gradients (H and W)."""
    if y_hat.shape != y.shape:
        raise ValueError(f"Shape mismatch: y_hat {y_hat.shape} vs y {y.shape}")

    # Convert to (B,F,H,W)
    if y_hat.dim() == 4 and y_hat.shape[1] != y_hat.shape[-1]:
        y_hat = y_hat.permute(0, 3, 1, 2)
        y = y.permute(0, 3, 1, 2)

    dx_hat, dy_hat = _finite_diff(y_hat)
    dx, dy = _finite_diff(y)

    # Match sizes: dx is (B,F,H-1,W), dy is (B,F,H,W-1)
    loss_dx = F.mse_loss(dx_hat, dx)
    loss_dy = F.mse_loss(dy_hat, dy)
    return 0.5 * (loss_dx + loss_dy)


def vrmse_plus_grad(
    y_hat: torch.Tensor, y: torch.Tensor, grad_weight: float = 0.0
) -> torch.Tensor:
    """VRMSE + (grad_weight)*gradient_MSE."""
    base = vrmse_loss(y_hat, y)
    if grad_weight <= 0:
        return base
    return base + grad_weight * gradient_mse(y_hat, y)
