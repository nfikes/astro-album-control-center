#!/usr/bin/env python3
"""Residual U-Net for linear astro stacks: 3 -> 3 channels, 5 levels, SiLU, GroupNorm.

The DSND Filter's network. U-Net: Ronneberger, Fischer & Brox, MICCAI 2015
(arXiv:1505.04597). Residual output for denoising: Zhang et al., IEEE TIP 26(7)
2017 (DnCNN, arXiv:1608.03981). Trained by Noise2Noise (Lehtinen et al., ICML
2018). Full references: tools/n2n/CITATION.md.

Design constants (BRIEF section 4.2):
  * residual: output = input + net(input)  (a denoiser starts as identity);
  * 5 levels, channels 96-192-384-768-768 (>= the 64-128-256-512-512 asked for);
  * 3x3 double convs, max-pool down, bilinear + 1x1 up;
  * receptive field 245 px (computed by `receptive_field`, not estimated),
    above the 150 px the murk/swells need;
  * final 1x1 conv zero-initialised so step 0 is exactly the identity.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

BASE = 96
GROUPS = 32


class DoubleConv(nn.Module):
    """(3x3 conv - GroupNorm - SiLU) twice; no norm on the first layer's input."""

    def __init__(self, cin: int, cout: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(cin, cout, 3, padding=1, bias=False),
            nn.GroupNorm(GROUPS, cout), nn.SiLU(inplace=True),
            nn.Conv2d(cout, cout, 3, padding=1, bias=False),
            nn.GroupNorm(GROUPS, cout), nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ResidualUNet(nn.Module):
    """U-Net predicting a correction; forward returns x + correction."""

    def __init__(self, base: int = BASE, in_ch: int = 3, out_ch: int = 3):
        super().__init__()
        c = [base, base * 2, base * 4, base * 8, base * 8]
        self.enc0 = DoubleConv(in_ch, c[0])
        self.enc1 = DoubleConv(c[0], c[1])
        self.enc2 = DoubleConv(c[1], c[2])
        self.enc3 = DoubleConv(c[2], c[3])
        self.bottleneck = DoubleConv(c[3], c[4])
        self.up3 = nn.Conv2d(c[4], c[3], 1)
        self.dec3 = DoubleConv(c[3] + c[3], c[3])
        self.up2 = nn.Conv2d(c[3], c[2], 1)
        self.dec2 = DoubleConv(c[2] + c[2], c[2])
        self.up1 = nn.Conv2d(c[2], c[1], 1)
        self.dec1 = DoubleConv(c[1] + c[1], c[1])
        self.up0 = nn.Conv2d(c[1], base, 1)
        self.dec0 = DoubleConv(base + c[0], base)
        self.head = nn.Conv2d(base, out_ch, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    @staticmethod
    def _up(x: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
        return F.interpolate(x, size=ref.shape[-2:], mode="bilinear", align_corners=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e0 = self.enc0(x)
        e1 = self.enc1(F.max_pool2d(e0, 2))
        e2 = self.enc2(F.max_pool2d(e1, 2))
        e3 = self.enc3(F.max_pool2d(e2, 2))
        b = self.bottleneck(F.max_pool2d(e3, 2))
        d3 = self.dec3(torch.cat([self._up(self.up3(b), e3), e3], 1))
        d2 = self.dec2(torch.cat([self._up(self.up2(d3), e2), e2], 1))
        d1 = self.dec1(torch.cat([self._up(self.up1(d2), e1), e1], 1))
        d0 = self.dec0(torch.cat([self._up(self.up0(d1), e0), e0], 1))
        return x + self.head(d0)


def receptive_field(base: int = BASE, levels: int = 5) -> int:
    """Input pixels covered by one output pixel, for 3x3 double convs + max-pool.

    jump 1 at level 0, x2 per pool.  Each double conv adds 2*2*jump; the
    bottleneck sits at jump 2**(levels-1); the decoder repeats the encoder
    jumps in reverse.  1x1 up-convs add nothing.
    """
    rf, jump, terms = 1, 1, []
    for _ in range(levels - 1):
        terms.append(4 * jump)
        jump *= 2
    terms.append(4 * jump)                      # bottleneck
    for i in range(levels - 2, -1, -1):
        terms.append(4 * (2 ** i))
    return rf + sum(terms)


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def load_model(ckpt_path: str, device: str = "cuda") -> tuple[ResidualUNet, dict]:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = ckpt.get("config", {})
    model = ResidualUNet(base=int(cfg.get("base", BASE)))
    model.load_state_dict(ckpt["model"])
    model.eval().to(device)
    return model, ckpt


if __name__ == "__main__":
    m = ResidualUNet()
    print(f"parameters {count_params(m):,} | receptive field {receptive_field()} px")
