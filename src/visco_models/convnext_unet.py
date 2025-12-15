"""
ConvNeXt-style U-Net for 2D spatiotemporal fields.

Design goals:
- Simple and dependency-light (PyTorch + einops optional elsewhere)
- Works on per-timestep inputs and supports an optional ConvLSTM bottleneck
- Optional CBAM attention after each stage

Expected input format for forward():
  x: (B, T_in, H, W, F) OR (B, T_in, F, H, W)

Output:
  y_hat: (B, H, W, F)   (one-step prediction)

Notes:
- This is not an exact replica of any specific "UNetConvNext" implementation,
  but it captures the same architectural intent: ConvNeXt blocks in a U-Net.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .cbam import CBAM
from .convlstm import ConvLSTM


class LayerNorm2d(nn.Module):
    """Channel-first LayerNorm for (B,C,H,W)."""

    def __init__(self, channels: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(channels))
        self.bias = nn.Parameter(torch.zeros(channels))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # normalize over C
        mean = x.mean(dim=1, keepdim=True)
        var = (x - mean).pow(2).mean(dim=1, keepdim=True)
        x = (x - mean) / torch.sqrt(var + self.eps)
        return x * self.weight.view(1, -1, 1, 1) + self.bias.view(1, -1, 1, 1)


class ConvNeXtBlock(nn.Module):
    def __init__(self, channels: int, drop_path: float = 0.0, layer_scale_init: float = 1e-6):
        super().__init__()
        self.dwconv = nn.Conv2d(channels, channels, kernel_size=7, padding=3, groups=channels)
        self.norm = LayerNorm2d(channels)
        self.pw1 = nn.Conv2d(channels, 4 * channels, kernel_size=1)
        self.act = nn.GELU()
        self.pw2 = nn.Conv2d(4 * channels, channels, kernel_size=1)
        self.gamma = nn.Parameter(layer_scale_init * torch.ones(channels)) if layer_scale_init > 0 else None
        self.drop_path = drop_path

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.dwconv(x)
        x = self.norm(x)
        x = self.pw1(x)
        x = self.act(x)
        x = self.pw2(x)
        if self.gamma is not None:
            x = x * self.gamma.view(1, -1, 1, 1)
        # stochastic depth (simple)
        if self.training and self.drop_path > 0.0:
            keep_prob = 1.0 - self.drop_path
            mask = torch.rand((x.shape[0], 1, 1, 1), device=x.device, dtype=x.dtype) < keep_prob
            x = x / keep_prob * mask
        return residual + x


@dataclass
class ConvNeXtUNetConfig:
    in_channels: int  # number of physical fields (F)
    base_channels: int = 64
    depth: int = 4
    blocks_per_stage: int = 2
    use_cbam: bool = False
    cbam_reduction: int = 16
    use_convlstm: bool = False
    convlstm_hidden: Optional[int] = None
    dropout: float = 0.0


class DownStage(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, blocks: int, use_cbam: bool, cbam_reduction: int):
        super().__init__()
        self.down = nn.Conv2d(in_ch, out_ch, kernel_size=2, stride=2)
        self.blocks = nn.Sequential(*[ConvNeXtBlock(out_ch) for _ in range(blocks)])
        self.attn = CBAM(out_ch, reduction=cbam_reduction) if use_cbam else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.down(x)
        x = self.blocks(x)
        x = self.attn(x)
        return x


class UpStage(nn.Module):
    def __init__(self, in_ch: int, skip_ch: int, out_ch: int, blocks: int, use_cbam: bool, cbam_reduction: int):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_ch, out_ch, kernel_size=2, stride=2)
        self.fuse = nn.Conv2d(out_ch + skip_ch, out_ch, kernel_size=1)
        self.blocks = nn.Sequential(*[ConvNeXtBlock(out_ch) for _ in range(blocks)])
        self.attn = CBAM(out_ch, reduction=cbam_reduction) if use_cbam else nn.Identity()

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.up(x)
        # In case shapes mismatch due to odd sizes, center-crop skip
        if x.shape[-2:] != skip.shape[-2:]:
            dh = skip.shape[-2] - x.shape[-2]
            dw = skip.shape[-1] - x.shape[-1]
            skip = skip[:, :, dh // 2 : dh // 2 + x.shape[-2], dw // 2 : dw // 2 + x.shape[-1]]
        x = torch.cat([x, skip], dim=1)
        x = self.fuse(x)
        x = self.blocks(x)
        x = self.attn(x)
        return x


class ConvNeXtUNet(nn.Module):
    def __init__(self, cfg: ConvNeXtUNetConfig):
        super().__init__()
        self.cfg = cfg

        chs = [cfg.base_channels * (2 ** i) for i in range(cfg.depth)]
        self.stem = nn.Sequential(
            nn.Conv2d(cfg.in_channels, chs[0], kernel_size=3, padding=1),
            nn.GELU(),
            ConvNeXtBlock(chs[0]),
        )
        self.stem_attn = CBAM(chs[0], reduction=cfg.cbam_reduction) if cfg.use_cbam else nn.Identity()

        self.downs = nn.ModuleList()
        for i in range(cfg.depth - 1):
            self.downs.append(
                DownStage(
                    in_ch=chs[i],
                    out_ch=chs[i + 1],
                    blocks=cfg.blocks_per_stage,
                    use_cbam=cfg.use_cbam,
                    cbam_reduction=cfg.cbam_reduction,
                )
            )

        bottleneck_ch = chs[-1]
        self.bottleneck = nn.Sequential(*[ConvNeXtBlock(bottleneck_ch) for _ in range(cfg.blocks_per_stage)])
        self.bottleneck_attn = CBAM(bottleneck_ch, reduction=cfg.cbam_reduction) if cfg.use_cbam else nn.Identity()

        self.use_convlstm = cfg.use_convlstm
        if self.use_convlstm:
            hidden = cfg.convlstm_hidden or bottleneck_ch
            self.temporal = ConvLSTM(input_channels=bottleneck_ch, hidden_channels=hidden, kernel_size=3)
            self.temporal_proj = nn.Identity() if hidden == bottleneck_ch else nn.Conv2d(hidden, bottleneck_ch, 1)

        self.ups = nn.ModuleList()
        for i in reversed(range(cfg.depth - 1)):
            self.ups.append(
                UpStage(
                    in_ch=chs[i + 1],
                    skip_ch=chs[i],
                    out_ch=chs[i],
                    blocks=cfg.blocks_per_stage,
                    use_cbam=cfg.use_cbam,
                    cbam_reduction=cfg.cbam_reduction,
                )
            )

        self.head = nn.Sequential(
            nn.Dropout2d(cfg.dropout) if cfg.dropout > 0 else nn.Identity(),
            nn.Conv2d(chs[0], cfg.in_channels, kernel_size=1),
        )

    def _encode_single(self, x: torch.Tensor) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        """Encode a single time-step feature map x: (B,F,H,W)."""
        skips: List[torch.Tensor] = []
        x = self.stem(x)
        x = self.stem_attn(x)
        skips.append(x)
        for down in self.downs:
            x = down(x)
            skips.append(x)
        # last element in skips is deepest pre-bottleneck feature
        x = self.bottleneck(x)
        x = self.bottleneck_attn(x)
        return x, skips[:-1]  # exclude deepest skip to align with up stages

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Accept (B,T,H,W,F) or (B,T,F,H,W)
        if x.dim() != 5:
            raise ValueError("Expected x with 5 dims: (B,T,H,W,F) or (B,T,F,H,W)")
        if x.shape[2] == self.cfg.in_channels and x.shape[-1] != self.cfg.in_channels:
            # (B,T,F,H,W) -> (B,T,H,W,F)
            x = x.permute(0, 1, 3, 4, 2)

        b, t, h, w, f = x.shape
        if f != self.cfg.in_channels:
            raise ValueError(f"Expected {self.cfg.in_channels} channels, got {f}")

        bottlenecks = []
        last_skips = None

        for ti in range(t):
            x_t = x[:, ti].permute(0, 3, 1, 2).contiguous()  # (B,F,H,W)
            z, skips = self._encode_single(x_t)
            bottlenecks.append(z)
            last_skips = skips  # use skips from last input step

        z_seq = torch.stack(bottlenecks, dim=1)  # (B,T,C,Hb,Wb)

        if self.use_convlstm:
            h_last, _ = self.temporal(z_seq)
            z = self.temporal_proj(h_last)
        else:
            z = z_seq[:, -1]  # last time-step

        # Decode
        x_dec = z
        assert last_skips is not None
        # last_skips has depth-1 tensors, from shallow to (depth-2)
        for up, skip in zip(self.ups, reversed(last_skips)):
            x_dec = up(x_dec, skip)

        y = self.head(x_dec)  # (B,F,H,W)
        y = y.permute(0, 2, 3, 1).contiguous()  # (B,H,W,F)
        return y
