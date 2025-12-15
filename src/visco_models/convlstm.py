"""
ConvLSTM implementation (single-layer, unrolled over time).

Inputs:
  x: (B, T, C, H, W)  or list of length T with (B, C, H, W)

Outputs:
  h: (B, C_hidden, H, W) final hidden state
  c: (B, C_hidden, H, W) final cell state
  hs: (B, T, C_hidden, H, W) all hidden states (optional)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple, Union, List

import torch
import torch.nn as nn


@dataclass
class ConvLSTMConfig:
    input_channels: int
    hidden_channels: int
    kernel_size: int = 3
    bias: bool = True


class ConvLSTMCell(nn.Module):
    def __init__(self, cfg: ConvLSTMConfig):
        super().__init__()
        padding = (cfg.kernel_size - 1) // 2
        self.hidden_channels = cfg.hidden_channels
        self.conv = nn.Conv2d(
            cfg.input_channels + cfg.hidden_channels,
            4 * cfg.hidden_channels,
            kernel_size=cfg.kernel_size,
            padding=padding,
            bias=cfg.bias,
        )

    def forward(
        self, x: torch.Tensor, state: Tuple[torch.Tensor, torch.Tensor]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        h, c = state
        combined = torch.cat([x, h], dim=1)  # (B, C_in + C_h, H, W)
        gates = self.conv(combined)
        i, f, o, g = torch.chunk(gates, 4, dim=1)
        i = torch.sigmoid(i)
        f = torch.sigmoid(f)
        o = torch.sigmoid(o)
        g = torch.tanh(g)
        c_next = f * c + i * g
        h_next = o * torch.tanh(c_next)
        return h_next, c_next


class ConvLSTM(nn.Module):
    def __init__(self, input_channels: int, hidden_channels: int, kernel_size: int = 3):
        super().__init__()
        self.cell = ConvLSTMCell(
            ConvLSTMConfig(
                input_channels=input_channels,
                hidden_channels=hidden_channels,
                kernel_size=kernel_size,
            )
        )

    def forward(
        self,
        x: Union[torch.Tensor, List[torch.Tensor]],
        state: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        return_sequence: bool = False,
    ):
        if isinstance(x, list):
            xs = x
        else:
            # Expect (B,T,C,H,W)
            if x.dim() != 5:
                raise ValueError("ConvLSTM expects x with shape (B,T,C,H,W) or a list of (B,C,H,W)")
            xs = [x[:, t] for t in range(x.shape[1])]

        b, _, h, w = xs[0].shape
        device = xs[0].device
        dtype = xs[0].dtype

        if state is None:
            h_t = torch.zeros((b, self.cell.hidden_channels, h, w), device=device, dtype=dtype)
            c_t = torch.zeros((b, self.cell.hidden_channels, h, w), device=device, dtype=dtype)
        else:
            h_t, c_t = state

        hs = []
        for x_t in xs:
            h_t, c_t = self.cell(x_t, (h_t, c_t))
            if return_sequence:
                hs.append(h_t)

        if return_sequence:
            return h_t, c_t, torch.stack(hs, dim=1)  # (B,T,C,H,W)
        return h_t, c_t
