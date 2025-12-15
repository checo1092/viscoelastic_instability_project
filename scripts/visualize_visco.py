#!/usr/bin/env python3
"""
Visualize samples from The Well dataset (focused on viscoelastic_instability).

Produces:
- grid of input fields over the input time horizon
- grid of output/target fields for the next step

Example:
  python scripts/visualize_visco.py --base-path hf://datasets/polymathic-ai/ \
    --dataset viscoelastic_instability --split train --index 42 --outdir outputs/viz
"""

from __future__ import annotations

import argparse
import os
from typing import List

import matplotlib.pyplot as plt
import numpy as np

from the_well.data import WellDataset


def _as_f_t_h_w(x):
    # x expected in (T, H, W, F) -> (F, T, H, W)
    if x.ndim != 4:
        raise ValueError(f"Expected array with 4 dims (T,H,W,F), got {x.shape}")
    return np.transpose(x, (3, 0, 1, 2))


def plot_input_fields(x_fthw: np.ndarray, outpath: str, title: str = "Input fields"):
    F, T, H, W = x_fthw.shape
    fig, axs = plt.subplots(F, T, figsize=(T * 2.6, F * 2.2))
    if F == 1:
        axs = np.expand_dims(axs, 0)
    if T == 1:
        axs = np.expand_dims(axs, 1)

    for f in range(F):
        vmin = np.nanmin(x_fthw[f])
        vmax = np.nanmax(x_fthw[f])
        for t in range(T):
            ax = axs[f, t]
            ax.imshow(x_fthw[f, t], interpolation="none", vmin=vmin, vmax=vmax)
            ax.set_xticks([])
            ax.set_yticks([])
            if f == 0:
                ax.set_title(f"t={t}")
        axs[f, 0].set_ylabel(f"Field {f}")

    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(outpath, dpi=180)
    plt.close(fig)


def plot_output_fields(y_fthw: np.ndarray, outpath: str, title: str = "Output/target fields"):
    # y may be (T_out,H,W,F); usually T_out=1
    F, T, H, W = y_fthw.shape
    fig, axs = plt.subplots(F, T, figsize=(T * 2.6, F * 2.2))
    if F == 1:
        axs = np.expand_dims(axs, 0)
    if T == 1:
        axs = np.expand_dims(axs, 1)

    for f in range(F):
        vmin = np.nanmin(y_fthw[f])
        vmax = np.nanmax(y_fthw[f])
        for t in range(T):
            ax = axs[f, t]
            ax.imshow(y_fthw[f, t], interpolation="none", vmin=vmin, vmax=vmax)
            ax.set_xticks([])
            ax.set_yticks([])
            if f == 0:
                ax.set_title(f"t+{t+1}")
        axs[f, 0].set_ylabel(f"Field {f}")

    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(outpath, dpi=180)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base-path", required=True, help="Local base path OR hf://datasets/polymathic-ai/")
    p.add_argument("--dataset", default="viscoelastic_instability")
    p.add_argument("--split", default="train", choices=["train", "valid", "test"])
    p.add_argument("--index", type=int, default=42)
    p.add_argument("--n-steps-input", type=int, default=4)
    p.add_argument("--n-steps-output", type=int, default=1)
    p.add_argument("--outdir", default="outputs/viz")
    p.add_argument("--use-normalization", action="store_true", help="Use dataset-provided normalization")
    args = p.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    dset = WellDataset(
        well_base_path=args.base_path,
        well_dataset_name=args.dataset,
        well_split_name=args.split,
        n_steps_input=args.n_steps_input,
        n_steps_output=args.n_steps_output,
        use_normalization=args.use_normalization,
    )

    if args.index < 0 or args.index >= len(dset):
        raise ValueError(f"--index must be in [0, {len(dset)-1}]")

    item = dset[args.index]
    x = item["input_fields"].numpy()   # (T_in,H,W,F)
    y = item["output_fields"].numpy()  # (T_out,H,W,F)

    x_fthw = _as_f_t_h_w(x)
    y_fthw = _as_f_t_h_w(y)

    plot_input_fields(x_fthw, os.path.join(args.outdir, "input_fields.png"))
    plot_output_fields(y_fthw, os.path.join(args.outdir, "output_fields.png"))

    # Also produce a quick "last input vs target" view for each field
    last = x_fthw[:, -1]  # (F,H,W)
    tgt = y_fthw[:, 0]
    fig, axs = plt.subplots(x_fthw.shape[0], 2, figsize=(2 * 2.8, x_fthw.shape[0] * 2.2))
    if x_fthw.shape[0] == 1:
        axs = np.expand_dims(axs, 0)
    for f in range(x_fthw.shape[0]):
        vmin = np.nanmin(np.stack([last[f], tgt[f]]))
        vmax = np.nanmax(np.stack([last[f], tgt[f]]))
        axs[f, 0].imshow(last[f], interpolation="none", vmin=vmin, vmax=vmax)
        axs[f, 0].set_title("última entrada")
        axs[f, 1].imshow(tgt[f], interpolation="none", vmin=vmin, vmax=vmax)
        axs[f, 1].set_title("objetivo (t+1)")
        for j in range(2):
            axs[f, j].set_xticks([])
            axs[f, j].set_yticks([])
        axs[f, 0].set_ylabel(f"Field {f}")
    fig.suptitle("Comparación rápida")
    fig.tight_layout()
    fig.savefig(os.path.join(args.outdir, "last_vs_target.png"), dpi=180)
    plt.close(fig)

    print(f"Saved figures to: {args.outdir}")


if __name__ == "__main__":
    main()
