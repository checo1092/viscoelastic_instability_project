#!/usr/bin/env python3
"""
Train a ConvNeXt-style U-Net on The Well datasets (focused on viscoelastic_instability).

This script is designed to be reproducible and easy to run locally without
needing to modify The Well's internal benchmark code.

Example (HF streaming):
  python scripts/train_visco.py --config configs/visco_cbam_convlstm.yaml \
    --base-path hf://datasets/polymathic-ai/

Example (local download):
  python scripts/train_visco.py --config configs/visco_baseline.yaml \
    --base-path /path/to/datasets

Outputs:
  - checkpoints/last.pt, checkpoints/best.pt
  - logs/train_log.csv
"""

from __future__ import annotations

import argparse
import csv
import os
import time
from dataclasses import asdict
from typing import Dict, Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from the_well.data import WellDataset

from visco_models import ConvNeXtUNet, ConvNeXtUNetConfig, vrmse_plus_grad


def set_seed(seed: int):
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_yaml(path: str) -> Dict[str, Any]:
    import yaml

    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


@torch.no_grad()
def evaluate(model, loader, device, grad_weight: float) -> float:
    model.eval()
    losses = []
    for batch in loader:
        x = batch["input_fields"].to(device)   # (B,T,H,W,F)
        y = batch["output_fields"].to(device)  # (B,T_out,H,W,F)
        y = y[:, 0]  # (B,H,W,F) one-step target
        y_hat = model(x)
        loss = vrmse_plus_grad(y_hat, y, grad_weight=grad_weight)
        losses.append(loss.item())
    return float(np.mean(losses)) if losses else float("nan")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True, help="Path to YAML config in ./configs")
    p.add_argument("--base-path", required=True, help="Local base path OR hf://datasets/polymathic-ai/")
    p.add_argument("--workdir", default="outputs/train_run")
    args = p.parse_args()

    cfg = load_yaml(args.config)

    os.makedirs(args.workdir, exist_ok=True)
    os.makedirs(os.path.join(args.workdir, "checkpoints"), exist_ok=True)
    os.makedirs(os.path.join(args.workdir, "logs"), exist_ok=True)

    seed = int(cfg.get("seed", 0))
    if seed:
        set_seed(seed)

    device = "cuda" if torch.cuda.is_available() and cfg.get("device", "auto") != "cpu" else "cpu"

    dataset_name = cfg.get("dataset", "viscoelastic_instability")
    n_steps_input = int(cfg.get("n_steps_input", 4))
    n_steps_output = int(cfg.get("n_steps_output", 1))
    use_norm = bool(cfg.get("use_normalization", True))
    batch_size = int(cfg.get("batch_size", 4))
    num_workers = int(cfg.get("num_workers", 4))

    trainset = WellDataset(
        well_base_path=args.base_path,
        well_dataset_name=dataset_name,
        well_split_name="train",
        n_steps_input=n_steps_input,
        n_steps_output=n_steps_output,
        use_normalization=use_norm,
    )
    validset = WellDataset(
        well_base_path=args.base_path,
        well_dataset_name=dataset_name,
        well_split_name="valid",
        n_steps_input=n_steps_input,
        n_steps_output=n_steps_output,
        use_normalization=use_norm,
    )

    train_loader = DataLoader(trainset, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True)
    valid_loader = DataLoader(validset, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)

    # Infer F from a sample
    sample = trainset[0]["input_fields"]  # (T,H,W,F)
    in_channels = int(sample.shape[-1])

    model_cfg = ConvNeXtUNetConfig(
        in_channels=in_channels,
        base_channels=int(cfg.get("base_channels", 64)),
        depth=int(cfg.get("depth", 4)),
        blocks_per_stage=int(cfg.get("blocks_per_stage", 2)),
        use_cbam=bool(cfg.get("use_cbam", False)),
        cbam_reduction=int(cfg.get("cbam_reduction", 16)),
        use_convlstm=bool(cfg.get("use_convlstm", False)),
        convlstm_hidden=cfg.get("convlstm_hidden", None),
        dropout=float(cfg.get("dropout", 0.0)),
    )

    model = ConvNeXtUNet(model_cfg).to(device)

    lr = float(cfg.get("lr", 1e-3))
    weight_decay = float(cfg.get("weight_decay", 0.0))
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    epochs = int(cfg.get("epochs", 10))
    grad_weight = float(cfg.get("grad_weight", 0.0))
    max_grad_norm = float(cfg.get("max_grad_norm", 0.0))

    log_path = os.path.join(args.workdir, "logs", "train_log.csv")
    with open(log_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "train_loss", "valid_loss", "elapsed_sec", "device", "model_cfg"])

    best_val = float("inf")

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        train_losses = []

        for batch in train_loader:
            x = batch["input_fields"].to(device)   # (B,T,H,W,F)
            y = batch["output_fields"].to(device)  # (B,T_out,H,W,F)
            y = y[:, 0]  # (B,H,W,F)

            optimizer.zero_grad(set_to_none=True)
            y_hat = model(x)
            loss = vrmse_plus_grad(y_hat, y, grad_weight=grad_weight)
            loss.backward()

            if max_grad_norm and max_grad_norm > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)

            optimizer.step()
            train_losses.append(loss.item())

        train_loss = float(np.mean(train_losses)) if train_losses else float("nan")
        val_loss = evaluate(model, valid_loader, device=device, grad_weight=grad_weight)

        elapsed = time.time() - t0

        # checkpoints
        ckpt_last = os.path.join(args.workdir, "checkpoints", "last.pt")
        torch.save({"model": model.state_dict(), "model_cfg": asdict(model_cfg), "epoch": epoch, "val_loss": val_loss}, ckpt_last)

        if val_loss < best_val:
            best_val = val_loss
            ckpt_best = os.path.join(args.workdir, "checkpoints", "best.pt")
            torch.save({"model": model.state_dict(), "model_cfg": asdict(model_cfg), "epoch": epoch, "val_loss": val_loss}, ckpt_best)

        with open(log_path, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([epoch, train_loss, val_loss, round(elapsed, 2), device, str(asdict(model_cfg))])

        print(f"[{epoch:03d}/{epochs}] train={train_loss:.4f}  valid={val_loss:.4f}  time={elapsed:.1f}s  best={best_val:.4f}")

    print(f"Done. Outputs in: {args.workdir}")


if __name__ == "__main__":
    main()
