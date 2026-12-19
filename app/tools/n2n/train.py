#!/usr/bin/env python3
"""Train the DSND Filter (Deep Sky Neural Denoiser): a residual U-Net, Noise2Noise, on the cached pairs.

Method: Lehtinen et al., "Noise2Noise: Learning Image Restoration without Clean
Data", ICML 2018, PMLR 80:2965-2974 (arXiv:1803.04189); full references in
tools/n2n/CITATION.md.

Loss: L2 in u-space between net(u_A) and u_B' (BRIEF 4.3); with L2 the optimum
of predicting an independent noisy realisation is the clean expectation
(Lehtinen et al. 2018).  AdamW, lr 2e-4 cosine to 2e-5 over the wall-clock
budget, bf16 autocast, seeded, CSV log, checkpoint every 15 min and at the end.

    python -u tools/n2n/train.py --run phase1 --minutes 75

Training budget for phase 1: <= 75 min GPU wall clock (BRIEF 5); `--minutes`
counts from the first optimiser step, including validation passes.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import psutil
import torch
from torch.utils.data import DataLoader, Dataset

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import dataset as D  # noqa: E402
from model import ResidualUNet, count_params, receptive_field  # noqa: E402

SEED = 7
LR = 2e-4                 # BRIEF 4.3
LR_MIN = 2e-5             # cosine floor, 10 % of LR
WEIGHT_DECAY = 1e-4       # AdamW default choice, not a goal-post constant
CKPT_SECONDS = 15 * 60    # BRIEF 4.3
# BRIEF resume note, binding: 31 GB machine, keep every process <= 6 GB and
# react before the low-memory guard does.
RAM_REDUCE = 4.0 * 1024 ** 3
RAM_EXIT = 2.5 * 1024 ** 3


class TrainCrops(Dataset):
    """Random 256x256 crops, 8 flips/rotations, both directions (BRIEF 4.1)."""

    def __init__(self, pairs: list[dict], size: int, seed: int):
        self.sources = [D.StripSource(p["cache_a"], p["cache_b"], size) for p in pairs]
        self.size, self.seed = size, seed

    def __len__(self) -> int:
        return 1_000_000

    def __getitem__(self, i: int):
        rng = np.random.default_rng((self.seed + 1_000_003 * i) % (2 ** 63))
        src = self.sources[(i // 7) % len(self.sources)]
        u, t = src.crop(rng)
        return torch.from_numpy(u), torch.from_numpy(t)


class FixedCrops(Dataset):
    def __init__(self, crops: list[tuple]):
        self.crops = crops

    def __len__(self) -> int:
        return len(self.crops)

    def __getitem__(self, i: int):
        return torch.from_numpy(self.crops[i][0]), torch.from_numpy(self.crops[i][1])


def make_loader(pairs: list[dict], size: int, batch: int, workers: int, seed: int):
    ds = TrainCrops(pairs, size, seed)
    return DataLoader(ds, batch_size=batch, shuffle=False, num_workers=workers,
                      pin_memory=True, persistent_workers=workers > 0,
                      prefetch_factor=2 if workers else None, drop_last=True)


def make_val_loader(crops: list[tuple], batch: int = 8):
    if not crops:
        return None
    return DataLoader(FixedCrops(crops), batch_size=batch, shuffle=False,
                      num_workers=0, pin_memory=True)


@torch.no_grad()
def eval_loss(model: ResidualUNet, loader, device: str) -> float | None:
    """Mean L2 in u-space on fixed crops; None when there is nothing to measure."""
    if loader is None:
        return None
    model.eval()
    total, n = 0.0, 0
    for u, t in loader:
        u, t = u.to(device, non_blocking=True), t.to(device, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
            pred = model(u)
            loss = (pred.float() - t.float()).pow(2).mean(dim=(1, 2, 3))
        total += float(loss.sum())
        n += int(loss.numel())
    model.train()
    return total / max(n, 1)


def save_ckpt(model, opt, step: int, elapsed: float, cfg: dict, path: Path) -> None:
    tmp = path.with_suffix(".tmp")
    torch.save({"model": model.state_dict(), "optimizer": opt.state_dict(),
                "step": step, "elapsed_s": elapsed, "config": cfg}, tmp)
    tmp.replace(path)


def ram_guard(s: dict, step: int, elapsed: float) -> tuple[str, float]:
    """Apply the BRIEF RAM rule; return (action, available bytes).

    < 4 GB free (once): save latest.pt and halve batch/workers.
    < 2.5 GB free: save latest.pt and tell the caller to stop cleanly.

    # fails when: training continues below 2.5 GB and the machine's low-memory
    # guard kills it (the first run's failure mode).
    """
    avail = float(psutil.virtual_memory().available)
    action = "ok"
    if avail < RAM_EXIT:
        action = "exit"
    elif avail < RAM_REDUCE and not s.get("ram_reduced"):
        action = "reduce"
    if action != "ok":
        save_ckpt(s["model"], s["opt"], step, s["start_elapsed"] + elapsed,
                  s["cfg"], s["rd"] / "latest.pt")
        print(f"[train] RAM available {avail / 1e9:.1f} GB: {action}; "
              f"latest.pt saved", flush=True)
    return action, avail


def log_row(writer, fh, step: int, elapsed: float, m: dict, lr: float) -> None:
    row = {"step": step, "elapsed_s": round(elapsed, 1),
           "train_loss": "" if m["train"] is None else round(m["train"], 6),
           "val_loss": "" if m["val"] is None else round(m["val"], 6),
           "heldout_loss": "" if m["held"] is None else round(m["held"], 6), "lr": lr}
    writer.writerow(row)
    fh.flush()
    train = "n/a" if m["train"] is None else f"{m['train']:.5f}"
    val = "n/a" if m["val"] is None else f"{m['val']:.5f}"
    held = "n/a" if m["held"] is None else f"{m['held']:.5f}"
    print(f"[train] step {step} t={elapsed / 60:.1f} min train {train} "
          f"val {val} held {held} lr {lr:.2e}", flush=True)


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run", default="phase1")
    ap.add_argument("--minutes", type=float, default=75.0)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--crop", type=int, default=256)
    ap.add_argument("--base", type=int, default=96)
    # 0 by default: the sandbox refuses the named pipes DataLoader workers need
    # (WinError 5, measured).  Crops are cheap enough that one process keeps up.
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--eval-every", type=int, default=400, help="steps between validations")
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--resume", default="")
    # Phase-2 fine-tune controls: oversample the classic (high-noise) pairs and
    # restart at a gentler LR when adapting the phase-1 checkpoint.
    ap.add_argument("--classic-repeat", type=int, default=1,
                    help="repeat every classic pair this many times in the train sources")
    ap.add_argument("--lr", type=float, default=LR)
    ap.add_argument("--lr-min", type=float, default=LR_MIN)
    return ap.parse_args()


def setup(args) -> dict:
    """Model, data loaders, CSV and resume state."""
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    device = "cuda" if torch.cuda.is_available() else "cpu"
    rd = D.run_dir(args.run)
    index = D.load_index()
    unique = D.valid_pairs(index, "train")
    held = D.valid_pairs(index, "held_out")
    excluded = [k for k, p in index["pairs"].items() if not p.get("ok")]
    if not unique:
        raise SystemExit("no G1-valid training pairs in the cache")
    pairs = list(unique)
    if args.classic_repeat > 1:
        pairs += [p for p in unique if p["classic"]] * (args.classic_repeat - 1)
    print(f"[train] {len(pairs)} train sources from {len(unique)} pairs, "
          f"{sorted({p['target'] for p in unique})}; held-out pairs: {len(held)}; "
          f"excluded: {excluded or 'none'}", flush=True)
    model = ResidualUNet(base=args.base).to(device)
    print(f"[train] parameters {count_params(model):,}, receptive field "
          f"{receptive_field(args.base)} px", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=WEIGHT_DECAY)
    step, start_elapsed = 0, 0.0
    if args.resume:
        ck = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        step, start_elapsed = int(ck.get("step", 0)), float(ck.get("elapsed_s", 0.0))
        print(f"[train] resumed {args.resume} at step {step}", flush=True)
    cfg = {"base": args.base, "crop": args.crop, "batch": args.batch,
           "seed": args.seed, "run": args.run, "lr": args.lr, "lr_min": args.lr_min,
           "classic_repeat": args.classic_repeat}
    (rd / "train_config.json").write_text(json.dumps(cfg, indent=1), encoding="utf-8")
    size = min(args.crop, 256)
    val_loader = make_val_loader(D.fixed_crops(unique, size, count=2))
    held_loader = make_val_loader(D.fixed_crops(held, size, count=2) if held else [])
    loader = make_loader(pairs, args.crop, args.batch, args.workers, args.seed)
    csv_path = rd / "train.csv"
    new = not csv_path.exists() or step == 0
    fh = csv_path.open("a" if not new else "w", newline="", encoding="utf-8")
    writer = csv.DictWriter(fh, fieldnames=["step", "elapsed_s", "train_loss",
                                            "val_loss", "heldout_loss", "lr"])
    if new:
        writer.writeheader()
        fh.flush()
    return {"device": device, "rd": rd, "pairs": pairs, "held": held,
            "excluded": excluded, "model": model, "opt": opt, "step": step,
            "start_elapsed": start_elapsed, "cfg": cfg, "val_loader": val_loader,
            "held_loader": held_loader, "loader": loader, "writer": writer, "fh": fh,
            "total_s": args.minutes * 60.0, "size": size}


def run_training(args, s: dict) -> tuple[int, float, bool]:
    """The optimiser loop; returns (step, GPU wall-clock seconds, ram_exit)."""
    model, opt, device = s["model"], s["opt"], s["device"]
    t0, last_ckpt, run_loss, run_n = time.time(), time.time(), 0.0, 0
    step, ram_exit = s["step"], False
    model.train()
    it = iter(s["loader"])
    action, avail = ram_guard(s, step, 0.0)
    if action == "exit":
        return step, 0.0, True
    while True:
        elapsed = time.time() - t0
        if elapsed >= s["total_s"]:
            break
        try:
            u, t = next(it)
        except StopIteration:
            it = iter(s["loader"])
            continue
        try:
            u = u.to(device, non_blocking=True)
            t = t.to(device, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
                pred = model(u)
                loss = (pred.float() - t.float()).pow(2).mean()
            lr = args.lr_min + 0.5 * (args.lr - args.lr_min) * (1 + math.cos(
                math.pi * min(elapsed / s["total_s"], 1)))
            for g in opt.param_groups:
                g["lr"] = lr
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            args.batch = max(2, args.batch // 2)
            if args.batch < 2 and args.crop > 128:
                args.crop, args.batch = 192, 4
            print(f"[train] CUDA OOM: batch {args.batch}, crop {args.crop}", flush=True)
            s["loader"] = make_loader(s["pairs"], args.crop, args.batch, args.workers,
                                      args.seed)
            it = iter(s["loader"])
            continue
        step += 1
        run_loss += float(loss.detach())
        run_n += 1
        now = time.time()
        if step % 400 == 0:
            action, avail = ram_guard(s, step, now - t0)
            if action == "exit":
                ram_exit = True
                break
            if action == "reduce":
                args.batch = max(2, args.batch // 2)
                args.workers = max(0, args.workers // 2)
                s["ram_reduced"] = True
                print(f"[train] RAM low ({avail / 1e9:.1f} GB): batch "
                      f"{args.batch}, workers {args.workers}", flush=True)
                s["loader"] = make_loader(s["pairs"], args.crop, args.batch,
                                          args.workers, args.seed)
                it = iter(s["loader"])
        if step % args.eval_every == 0:
            m = {"train": run_loss / max(run_n, 1),
                 "val": eval_loss(model, s["val_loader"], device),
                 "held": eval_loss(model, s["held_loader"], device)}
            log_row(s["writer"], s["fh"], step, now - t0, m, opt.param_groups[0]["lr"])
            run_loss, run_n = 0.0, 0
        if now - last_ckpt >= CKPT_SECONDS:
            save_ckpt(model, opt, step, s["start_elapsed"] + now - t0, s["cfg"],
                      s["rd"] / "latest.pt")
            save_ckpt(model, opt, step, s["start_elapsed"] + now - t0, s["cfg"],
                      s["rd"] / f"step_{step:06d}.pt")
            last_ckpt = now
            print(f"[train] checkpoint at step {step}", flush=True)
    return step, time.time() - t0, ram_exit


def finalise(args, s: dict, step: int, elapsed: float, ram_exit: bool = False) -> None:
    model, opt, device, rd = s["model"], s["opt"], s["device"], s["rd"]
    val = held = None
    if not ram_exit:
        val = eval_loss(model, s["val_loader"], device)
        held = eval_loss(model, s["held_loader"], device)
    log_row(s["writer"], s["fh"], step, elapsed, {"train": None, "val": val,
                                                  "held": held},
            opt.param_groups[0]["lr"])
    save_ckpt(model, opt, step, s["start_elapsed"] + elapsed, s["cfg"], rd / "latest.pt")
    save_ckpt(model, opt, step, s["start_elapsed"] + elapsed, s["cfg"], rd / "final.pt")
    s["fh"].close()
    meta = {"steps": step, "gpu_seconds": round(elapsed, 1),
            "finish": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "train_pairs": sorted({p["key"] for p in s["pairs"]}),
            "held_out_pairs": [p["key"] for p in s["held"]],
            "excluded": s["excluded"], "parameters": count_params(model),
            "receptive_field": receptive_field(args.base),
            "ram_exit": ram_exit, "train_targets": sorted({p["target"] for p in s["pairs"]})}
    (rd / "train_meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(f"[train] done: {step} steps in {elapsed / 60:.1f} min GPU wall clock"
          f"{' (RAM stop)' if ram_exit else ''}", flush=True)


def main() -> int:
    args = parse_args()
    avail = float(psutil.virtual_memory().available)
    print(f"[train] RAM available {avail / 1e9:.1f} GB", flush=True)
    if avail < RAM_EXIT:
        print("[train] below 2.5 GB free: not starting; latest.pt left intact",
              flush=True)
        return 0
    if avail < RAM_REDUCE:
        args.batch, args.workers = max(2, args.batch // 2), 0
        print(f"[train] below 4 GB free: batch {args.batch}, workers 0", flush=True)
    s = setup(args)
    step, elapsed, ram_exit = run_training(args, s)
    finalise(args, s, step, elapsed, ram_exit)
    return 0


if __name__ == "__main__":
    sys.exit(main())
