#!/usr/bin/env python3
"""
Evaluate the official UNetConvNext checkpoint (Hugging Face) on a chosen split.

This is useful to:
- verify your environment and data pipeline
- compute VRMSE and an additional gradient-sensitive metric

Example:
  python scripts/eval_pretrained.py --dataset viscoelastic_instability \
    --base-path hf://datasets/polymathic-ai/ --split test --outdir outputs/eval
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from the_well.data import WellDataModule
from the_well.benchmark.models import UNetConvNext

from visco_models.losses import vrmse_loss, gradient_mse


def combined_metric(y_hat: torch.Tensor, y: torch.Tensor, alpha: float, beta: float) -> torch.Tensor:
    """alpha * VRMSE + beta * grad_MSE (both scalar)."""
    return alpha * vrmse_loss(y_hat, y) + beta * gradient_mse(y_hat, y)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="viscoelastic_instability")
    p.add_argument("--base-path", default="hf://datasets/polymathic-ai/")
    p.add_argument("--split", default="test", choices=["train", "valid", "test"])
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--outdir", default="outputs/eval_pretrained")
    p.add_argument("--alpha", type=float, default=1.0, help="Weight for VRMSE")
    p.add_argument("--beta", type=float, default=0.0, help="Weight for gradient MSE")
    args = p.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    dm = WellDataModule(
        well_base_path=args.base_path,
        well_dataset_name=args.dataset,
        batch_size=args.batch_size,
        num_workers=2,
        pin_memory=False,
        n_steps_input=4,
        n_steps_output=1,
    )
    dm.setup(stage=None)

    loader_fn = {
        "train": dm.train_dataloader,
        "valid": dm.val_dataloader,
        "test": dm.test_dataloader,
    }[args.split]
    loader = loader_fn()

    model = UNetConvNext.from_pretrained(f"polymathic-ai/UNetConvNext-{args.dataset}")
    model.to(args.device)
    model.eval()

    vrmse_vals = []
    combo_vals = []

    with torch.no_grad():
        for batch in loader:
            # WellDataModule yields (x, y, metadata)
            if isinstance(batch, (list, tuple)) and len(batch) >= 2:
                x, y = batch[0], batch[1]
            else:
                raise RuntimeError("Unexpected batch structure from WellDataModule.")

            x = x.to(args.device)
            y = y.to(args.device)

            y_hat = model(x)

            # Standardize to one-step (B,H,W,F)
            if y.dim() == 5:
                y1 = y[:, 0]
            else:
                y1 = y
            if y_hat.dim() == 5:
                y_hat1 = y_hat[:, 0]
            else:
                y_hat1 = y_hat

            v = vrmse_loss(y_hat1, y1).item()
            c = combined_metric(y_hat1, y1, alpha=args.alpha, beta=args.beta).item()
            vrmse_vals.append(v)
            combo_vals.append(c)

    vrmse_mean = float(np.mean(vrmse_vals)) if vrmse_vals else float("nan")
    combo_mean = float(np.mean(combo_vals)) if combo_vals else float("nan")

    (outdir / "metrics.txt").write_text(
        f"dataset={args.dataset}\nsplit={args.split}\nVRMSE_mean={vrmse_mean:.6f}\ncombined_mean={combo_mean:.6f}\n",
        encoding="utf-8",
    )
    print((outdir / "metrics.txt").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
