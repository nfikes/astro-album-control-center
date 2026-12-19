#!/usr/bin/env python3
"""Full-master inference: tiled 512 px, 64 px overlap, cosine-weighted blending.

Normalisation (BRIEF 4.1) uses m = per-channel median and s = 1.4826*MAD of
x - GaussianBlur(x, 3) from the INPUT only.  The default `--norm smooth` builds
smooth per-pixel m/s maps from overlapping 512 px blocks; unlike per-tile
scalars, the same pixel gets the same m/s under a shifted tile grid, so tile
seams cannot be caused by normalisation (G5).  `--norm global` uses one scalar
per channel, `--norm tile` the old per-tile statistics, and a `+tta` suffix
averages the network over the 8 dihedral views of each tile (measured on this
run: no material gain, so it is off by default).  Tiles are 512 with 64 px
overlap and a sin^2 weight.

--keep-grain g puts back only the < 2 px part of what was removed:
    output = D + g * (R - GaussianBlur(R, sigma=1.0)),  R = input - D
with g = 0 (default) pure denoised output.

    python tools/n2n/infer.py --input siril/ngc246/output/ngc246_master.fits \
        --output experiments/n2n/runs/phase1/ngc246_master_n2n.fits \
        --ckpt experiments/n2n/runs/phase1/latest.pt
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from astropy.io import fits

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from dataset import (channel_stats, denormalise, normalise,  # noqa: E402
                     stats_maps)
from model import load_model  # noqa: E402

TILE = 512          # BRIEF 4.4
OVERLAP = 64        # BRIEF 4.4
GRAIN_SIGMA = 1.0   # BRIEF 4.4
# The whole frame as ONE image (owner 2026-11-25: phase 3 showed "squares"; "it needs
# to be the full image"). The squares were the tile grid (448 px step, grid power up
# to 64x background): every GroupNorm layer normalised by its OWN tile's statistics,
# so a star-dense tile was denoised differently from its neighbour. A whole-frame
# pass is not an option (it blue-screened the display GPU, 0x133), so the 18 GroupNorm
# layers get statistics measured over the whole frame in tile-sized passes, then every
# tile is run with those same statistics. Tiles also overlap by half (sin^2 windows sum
# to one), so each pixel comes from tile interiors, not from tile borders.
SHARED_NORM_PASSES = 2   # collect, refine; then the output pass
OVERLAP_SHARED = 256


def tile_starts(length: int, tile: int, step: int, offset: int = 0) -> list[int]:
    """Start positions covering [0, length), grid shifted by `offset` px."""
    if length <= tile:
        return [0]
    starts = {0, length - tile}
    x = int(offset)
    while x <= length - tile:
        starts.add(x)
        x += step
    return sorted(starts)


def cos_window(size: int) -> np.ndarray:
    w = np.sin(np.pi * (np.arange(size) + 0.5) / size) ** 2
    return (w[:, None] * w[None, :]).astype(np.float32)


def norm_fields(img: np.ndarray, mode: str) -> tuple[np.ndarray, np.ndarray] | None:
    """(m, s) to use for every pixel: smooth maps, global scalars, or None (tile).

    `mode` may carry a `+tta` suffix; only the base before it selects fields.

    # fails when: the fields depend on the inference tile grid (G5 seams).
    """
    base = mode.split("+")[0]
    if base == "smooth":
        return stats_maps(img)
    if base == "global":
        return channel_stats(img)
    return None


def tta_predict(model, u: torch.Tensor) -> torch.Tensor:
    """Average the model over the 8 flips/rotations of one tile (variance cut).

    # fails when: the dihedral inverse is mis-ordered and the average is blurry
    # or rotated relative to the input.
    """
    total = None
    for k in range(4):
        r = torch.rot90(u, k, dims=(2, 3))
        for flip in (0, 1):
            z = torch.flip(r, dims=(3,)) if flip else r
            p = model(z)
            if flip:
                p = torch.flip(p, dims=(3,))
            p = torch.rot90(p, -k, dims=(2, 3)).float()
            total = p if total is None else total + p
    return total / 8.0


class _SharedGN(torch.nn.Module):
    """A GroupNorm whose statistics can be shared by every tile of one frame."""

    def __init__(self, gn: torch.nn.GroupNorm):
        super().__init__()
        self.gn, self.stats, self.acc = gn, None, None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n, c, h, w = x.shape
        g = self.gn.num_groups
        xg = x.float().reshape(n, g, -1)
        s = torch.stack([xg.mean(-1).sum(0), (xg * xg).mean(-1).sum(0)]) * (h * w)
        self.acc = (s, n * h * w) if self.acc is None else (self.acc[0] + s, self.acc[1] + n * h * w)
        if self.stats is None:
            return self.gn(x)
        mean, var = self.stats
        y = (xg - mean[None, :, None]) * torch.rsqrt(var[None, :, None] + self.gn.eps)
        y = y.reshape(n, c, h, w) * self.gn.weight[None, :, None, None] + self.gn.bias[None, :, None, None]
        return y.to(x.dtype)

    def freeze(self) -> None:
        s, cnt = self.acc
        mean = s[0] / cnt
        self.stats, self.acc = (mean, (s[1] / cnt - mean * mean).clamp_min(0)), None


def _share_norms(model) -> list:
    mods = []
    for name, m in list(model.named_modules()):
        for cn, ch in list(m.named_children()):
            if isinstance(ch, torch.nn.GroupNorm):
                w = _SharedGN(ch)
                setattr(m, cn, w)
                mods.append(w)
            elif isinstance(ch, _SharedGN):
                ch.stats, ch.acc = None, None
                mods.append(ch)
    return mods


@torch.inference_mode()
def infer_array(model, img: np.ndarray, tile: int = TILE, overlap: int = OVERLAP,
                offset: int = 0, device: str = "cuda",
                norm: str = "smooth", shared: bool = True) -> tuple[np.ndarray, float]:
    """Denoised array; with `shared`, the frame is normalised as one image."""
    if not shared:
        return _infer_tiles(model, img, tile, overlap, offset, device, norm)
    t0 = time.time()
    mods = _share_norms(model)
    for _ in range(SHARED_NORM_PASSES):           # statistics of the whole frame
        _infer_tiles(model, img, tile, overlap, offset, device, norm)
        for m in mods:
            m.freeze()
    out, _ = _infer_tiles(model, img, tile, max(overlap, OVERLAP_SHARED), offset, device, norm)
    for m in mods:
        m.acc = None
    return out, time.time() - t0


@torch.inference_mode()
def _infer_tiles(model, img: np.ndarray, tile: int = TILE, overlap: int = OVERLAP,
                offset: int = 0, device: str = "cuda",
                norm: str = "smooth", shared: bool = True) -> tuple[np.ndarray, float]:
    """Denoised array in data units, same layout, plus elapsed wall seconds."""
    t0 = time.time()
    _, h, w = img.shape
    if tile <= 0 or tile > 1024:
        # NEVER one giant pass. 2026-11-25 a whole-frame pass (1960x3640, the owner
        # asked for "the full image" because tile seams showed as squares) blue-
        # screened Windows: nvlddmkm errors every 4 s, then bugcheck 0x133 (DPC
        # watchdog). This GPU also drives the display, so every call must stay short.
        # The squares are fixed in the tiling instead (seam-free blending), not here.
        raise SystemExit(f"[infer] tile {tile} refused: a pass larger than 1024 px "
                         "crashed the display GPU (BSOD 0x133, 2026-11-25)")
    step = tile - overlap
    ys = tile_starts(h, tile, step, offset)
    xs = tile_starts(w, tile, step, offset)
    win = cos_window(tile)
    fields = norm_fields(img, norm)
    do_tta = "+tta" in norm
    out = np.zeros_like(img, dtype=np.float32)
    wsum = np.zeros((h, w), np.float32)
    for y in ys:
        for x in xs:
            patch = np.ascontiguousarray(img[:, y:y + tile, x:x + tile], dtype=np.float32)
            if fields is None:
                m, s = channel_stats(patch)
            elif fields[0].ndim == 1:
                m, s = fields
            else:
                m = fields[0][:, y:y + tile, x:x + tile]
                s = fields[1][:, y:y + tile, x:x + tile]
            u = torch.from_numpy(normalise(patch, m, s))[None].to(device)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
                pred = tta_predict(model, u) if do_tta else model(u)
            d = denormalise(pred.float()[0].cpu().numpy(), m, s)
            out[:, y:y + tile, x:x + tile] += d * win
            wsum[y:y + tile, x:x + tile] += win
    out /= np.maximum(wsum, 1e-8)[None]
    return out.astype(np.float32, copy=False), time.time() - t0


def apply_keep_grain(img: np.ndarray, denoised: np.ndarray, g: float) -> np.ndarray:
    """D + g*(R - blur(R, 1)); R = input - D, so only the <2 px grain returns."""
    if g <= 0:
        return denoised
    out = denoised.copy()
    for c in range(img.shape[0]):
        r = img[c] - denoised[c]
        out[c] += g * (r - cv2.GaussianBlur(r, (0, 0), GRAIN_SIGMA))
    return out


def read_master(path: str) -> tuple[np.ndarray, fits.Header]:
    with fits.open(path, memmap=False) as hdul:
        data = np.asarray(hdul[0].data, dtype=np.float32)
        header = hdul[0].header.copy()
    if data.ndim == 2:
        data = data[None]
    return np.ascontiguousarray(data), header


def write_master(path: Path, data: np.ndarray, header: fits.Header) -> None:
    hdu = fits.PrimaryHDU(np.ascontiguousarray(data, dtype=np.float32), header=header)
    hdu.writeto(str(path), overwrite=True, output_verify="fix")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--keep-grain", type=float, default=0.0)
    ap.add_argument("--tile", type=int, default=TILE)
    ap.add_argument("--overlap", type=int, default=OVERLAP)
    ap.add_argument("--per-tile-norm", action="store_true",
                    help="old behaviour: each tile normalised on its own (tile seams)")
    ap.add_argument("--offset", type=int, default=0, help="tile-grid shift in px (G5)")
    ap.add_argument("--norm", default="smooth",
                    choices=("smooth", "global", "tile", "smooth+tta",
                             "global+tta", "tile+tta"),
                    help="normalisation fields; smooth is G5-safe, +tta averages 8 views")
    ap.add_argument("--removed", default="", help="also write input - output")
    a = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, _ = load_model(a.ckpt, device)
    img, header = read_master(a.input)
    denoised, secs = infer_array(model, img, a.tile, a.overlap, a.offset, device,
                                 a.norm, not a.per_tile_norm)
    final = apply_keep_grain(img, denoised, a.keep_grain)
    out_path = Path(a.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    write_master(out_path, final, header)
    if a.removed:
        write_master(Path(a.removed), img - final, header)
    print(f"[infer] {Path(a.input).name} -> {out_path.name}: {secs:.1f} s, "
          f"tile {a.tile}/{a.overlap}, offset {a.offset}, norm {a.norm}, "
          f"keep-grain {a.keep_grain}, shape {final.shape} dtype {final.dtype}",
          flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
