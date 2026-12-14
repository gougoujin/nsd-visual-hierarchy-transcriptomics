#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""NSD v2 stage2 features. See README.md for commands and inputs."""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from numpy.lib.format import open_memmap
from tqdm import tqdm


def save_json_atomic(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


class RetinotopicGaborColorExtractor(nn.Module):
    """GPU quadrature-pair Gabor filter bank + 4x4 opponent color/contrast grid.

    Input:  uint8/float32 tensor [B, 3, H, W] in [0, 1] RGB.
    Output: float32 tensor [B, 576].
    """

    def __init__(self, img_size: int = 128, grid: int = 4):
        super().__init__()
        self.img_size = img_size
        self.grid = grid
        # 4 spatial wavelengths (pixels on 128x128 image) x 8 orientations
        wavelengths = (4.0, 8.0, 16.0, 32.0)
        n_ori = 8
        ksize = 31  # odd kernel covering up to lambda=32
        half = ksize // 2
        yy, xx = torch.meshgrid(
            torch.arange(-half, half + 1, dtype=torch.float32),
            torch.arange(-half, half + 1, dtype=torch.float32),
            indexing="ij",
        )
        cos_kernels = []
        sin_kernels = []
        for lam in wavelengths:
            sigma = 0.56 * lam  # ~1 octave spatial-frequency bandwidth
            gamma = 0.5  # aspect ratio
            for k in range(n_ori):
                theta = k * math.pi / n_ori
                xr = xx * math.cos(theta) + yy * math.sin(theta)
                yr = -xx * math.sin(theta) + yy * math.cos(theta)
                env = torch.exp(-0.5 * (xr**2 + (gamma * yr) ** 2) / (sigma**2))
                c = env * torch.cos(2.0 * math.pi * xr / lam)
                s = env * torch.sin(2.0 * math.pi * xr / lam)
                # Zero-mean DC removal & unit L1 normalization for scale invariance
                c = c - c.mean()
                s = s - s.mean()
                c = c / (c.abs().sum() + 1e-8)
                s = s / (s.abs().sum() + 1e-8)
                cos_kernels.append(c)
                sin_kernels.append(s)

        # Shape: [32, 1, ksize, ksize]
        self.register_buffer("w_cos", torch.stack(cos_kernels, dim=0).unsqueeze(1))
        self.register_buffer("w_sin", torch.stack(sin_kernels, dim=0).unsqueeze(1))
        self.pad = half

    @torch.inference_mode()
    def forward(self, x_rgb_01: torch.Tensor) -> torch.Tensor:
        # Resize to 128x128 on GPU
        x = F.interpolate(
            x_rgb_01.float(),
            size=(self.img_size, self.img_size),
            mode="bilinear",
            align_corners=False,
        )
        r, g, b = x[:, 0:1], x[:, 1:2], x[:, 2:3]
        # Rec.709 luminance & perceptual opponent channels
        lum = 0.2126 * r + 0.7152 * g + 0.0722 * b
        rg = r - g
        by = 0.5 * (r + g) - b

        # Gabor quadrature energy
        e_cos = F.conv2d(lum, self.w_cos, padding=self.pad)
        e_sin = F.conv2d(lum, self.w_sin, padding=self.pad)
        energy = torch.sqrt(e_cos * e_cos + e_sin * e_sin + 1e-10)
        energy = torch.log1p(energy * 10.0)  # compress heavy tail
        gabor_grid = F.adaptive_avg_pool2d(energy, (self.grid, self.grid)).flatten(1)  # [B, 512]

        # Opponent color & local RMS contrast on 4x4 grid
        lum_mean = F.adaptive_avg_pool2d(lum, (self.grid, self.grid))
        lum_sq_mean = F.adaptive_avg_pool2d(lum * lum, (self.grid, self.grid))
        lum_std = torch.sqrt(torch.clamp(lum_sq_mean - lum_mean * lum_mean, min=0.0) + 1e-8)
        rg_mean = F.adaptive_avg_pool2d(rg, (self.grid, self.grid))
        by_mean = F.adaptive_avg_pool2d(by, (self.grid, self.grid))
        color_grid = torch.cat([lum_mean, lum_std, rg_mean, by_mean], dim=1).flatten(1)  # [B, 64]

        return torch.cat([gabor_grid, color_grid], dim=1)  # [B, 576]


class SpatialResNet50MidExtractor(nn.Module):
    """Pretrained ResNet-50 layer3 with 2x2 spatial grid pooling -> 4096 dims."""

    def __init__(self, grid: int = 2):
        super().__init__()
        from torchvision import models

        weights = models.ResNet50_Weights.DEFAULT
        backbone = models.resnet50(weights=weights)
        # Keep only layers up through layer3 (faster, less VRAM)
        self.stem = nn.Sequential(
            backbone.conv1,
            backbone.bn1,
            backbone.relu,
            backbone.maxpool,
            backbone.layer1,
            backbone.layer2,
            backbone.layer3,
        )
        self.grid = grid
        self.register_buffer(
            "mean", torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1)
        )
        self.register_buffer(
            "std", torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1)
        )

    @torch.inference_mode()
    def forward(self, x_rgb_01: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x_rgb_01, size=(224, 224), mode="bilinear", align_corners=False)
        x = (x - self.mean) / self.std
        feat = self.stem(x)  # [B, 1024, 14, 14]
        pooled = F.adaptive_avg_pool2d(feat, (self.grid, self.grid)).flatten(1)  # [B, 4096]
        return pooled


class OpenCLIPExtractor(nn.Module):
    """OpenAI CLIP ViT-L-14 (or specified model) GPU-native preprocessing + image encoder."""

    def __init__(self, model_name: str = "ViT-L-14", pretrained: str = "openai"):
        super().__init__()
        try:
            import open_clip
        except ImportError as exc:
            raise SystemExit(
                "Missing open_clip_torch. Install with: pip install open_clip_torch"
            ) from exc

        model, _, _ = open_clip.create_model_and_transforms(model_name, pretrained=pretrained)
        self.visual = model.visual
        # Determine input image size cleanly
        img_size = getattr(self.visual, "image_size", 224)
        self.img_size = int(img_size[0]) if isinstance(img_size, (tuple, list)) else int(img_size)
        self.embed_dim = int(getattr(self.visual, "output_dim", 768))
        # Official OpenAI CLIP normalization constants
        self.register_buffer(
            "mean", torch.tensor([0.48145466, 0.4578275, 0.40821073], dtype=torch.float32).view(1, 3, 1, 1)
        )
        self.register_buffer(
            "std", torch.tensor([0.26862954, 0.26130258, 0.27577711], dtype=torch.float32).view(1, 3, 1, 1)
        )

    @torch.inference_mode()
    def forward(self, x_rgb_01: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(
            x_rgb_01,
            size=(self.img_size, self.img_size),
            mode="bicubic",
            align_corners=False,
            antialias=True,
        ).clamp(0.0, 1.0)
        x = (x - self.mean) / self.std
        emb = self.visual(x)
        emb = emb.float()
        emb = emb / (emb.norm(dim=-1, keepdim=True) + 1e-6)
        return emb


def normalize_hwc_to_nchw(chunk: np.ndarray) -> np.ndarray:
    """Ensure [N, H, W, 3] uint8 -> contiguous [N, 3, H, W] uint8."""
    if chunk.ndim != 4:
        raise ValueError(f"Unexpected image chunk shape: {chunk.shape}")
    if chunk.shape[1] == 3 and chunk.shape[-1] != 3:
        return np.ascontiguousarray(chunk, dtype=np.uint8)
    if chunk.shape[-1] == 3:
        return np.ascontiguousarray(np.moveaxis(chunk, -1, 1), dtype=np.uint8)
    raise ValueError(f"Unsupported image channel layout: {chunk.shape}")


def open_or_resume_outputs(dst: Path, n_total: int, clip_dim: int, clip_model: str):
    state_path = dst / "stage2_v2_progress.json"
    specs = {
        "low_gabor.npy": ((n_total, 576), np.float32),
        "mid_cnn.npy": ((n_total, 4096), np.float16),
        "high_clip.npy": ((n_total, clip_dim), np.float32),
    }
    exists = {k: (dst / k).exists() for k in specs}
    if state_path.exists():
        state = json.loads(state_path.read_text(encoding="utf-8"))
        if state.get("images_total") != n_total or state.get("clip_model") != clip_model:
            raise RuntimeError(
                f"Existing progress in {dst} does not match current run "
                f"(saved total={state.get('images_total')}, clip={state.get('clip_model')}). "
                "Delete or move the old features folder to restart cleanly."
            )
        if not all(exists.values()):
            raise RuntimeError(f"Progress exists but some feature arrays are missing: {exists}")
        arrays = {}
        for name, (shape, dtype) in specs.items():
            arr = np.load(dst / name, mmap_mode="r+")
            if arr.shape != shape or arr.dtype != dtype:
                raise RuntimeError(f"{name}: got {arr.shape}/{arr.dtype}, expected {shape}/{dtype}")
            arrays[name] = arr
        start = int(state["next_index"])
    else:
        if any(exists.values()):
            raise RuntimeError(
                f"Feature files exist in {dst} without progress JSON: {exists}. "
                "Clean the directory before running."
            )
        dst.mkdir(parents=True, exist_ok=True)
        arrays = {
            name: open_memmap(dst / name, mode="w+", dtype=dtype, shape=shape)
            for name, (shape, dtype) in specs.items()
        }
        start = 0
        state = {
            "version": "nsd-v2-stage2-1.0",
            "images_total": n_total,
            "next_index": 0,
            "completed": False,
            "clip_model": clip_model,
            "features": {
                "low_gabor.npy": {"dim": 576, "dtype": "float32", "desc": "4x8 Gabor energy 4x4 grid (512) + 4x4 opponent color/contrast (64)"},
                "mid_cnn.npy": {"dim": 4096, "dtype": "float16", "desc": "ResNet-50 layer3 2x2 spatial grid"},
                "high_clip.npy": {"dim": clip_dim, "dtype": "float32", "desc": f"OpenAI CLIP {clip_model} L2-normalized embedding"},
            },
        }
        save_json_atomic(state_path, state)
    return arrays, state_path, state, start


def flush_checkpoint(arrays: dict, state_path: Path, state: dict, next_idx: int) -> None:
    for arr in arrays.values():
        arr.flush()
    state["next_index"] = int(next_idx)
    state["completed"] = bool(next_idx >= state["images_total"])
    state["last_update_utc"] = datetime.now(timezone.utc).isoformat()
    save_json_atomic(state_path, state)


def self_test() -> None:
    print("Running NSD v2 Stage 2 self-test (synthetic images, no download)...", flush=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gabor = RetinotopicGaborColorExtractor().to(device).eval()
    rng = np.random.default_rng(2026)
    imgs = rng.integers(0, 256, size=(8, 425, 425, 3), dtype=np.uint8)
    nchw = normalize_hwc_to_nchw(imgs)
    x = torch.from_numpy(nchw).to(device=device, dtype=torch.float32) / 255.0
    out_low = gabor(x).cpu().numpy()
    assert out_low.shape == (8, 576), out_low.shape
    assert np.isfinite(out_low).all(), "Non-finite Gabor output"
    assert out_low.std() > 0.01, "Degenerate Gabor output"
    # Verify spatial sensitivity: flipping an asymmetric image changes the 4x4 grid!
    asym = np.zeros((1, 3, 128, 128), dtype=np.float32)
    asym[:, :, :48, :48] = 1.0
    a1 = gabor(torch.from_numpy(asym).to(device)).cpu().numpy()
    a2 = gabor(torch.from_numpy(asym[:, :, :, ::-1].copy()).to(device)).cpu().numpy()
    diff = float(np.max(np.abs(a1 - a2)))
    assert diff > 0.1, f"Gabor extractor failed retinotopic sensitivity check: diff={diff}"
    print(f"SELF-TEST PASS on {device}: low_gabor shape={out_low.shape}, spatial_diff={diff:.4f}")


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--nsd-root", type=Path, default=Path("data/nsd"), help="Read-only raw NSD root")
    ap.add_argument("--out-root", type=Path, default=None, help="New v2 output root")
    ap.add_argument("--clip-model", type=str, default="ViT-L-14", help="OpenCLIP model (ViT-L-14 or ViT-B-32)")
    ap.add_argument("--clip-pretrained", type=str, default="openai", help="OpenCLIP pretrained tag")
    ap.add_argument("--chunk-size", type=int, default=512, help="Sequential HDD read chunk size (images)")
    ap.add_argument("--batch-size", type=int, default=128, help="GPU forward batch size (128 fits easily in 16GB VRAM)")
    ap.add_argument("--checkpoint-every", type=int, default=4096, help="Flush memmaps to HDD every N images")
    ap.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    ap.add_argument("--limit", type=int, default=None, help="Smoke test on first N images (writes to _smoke_N)")
    ap.add_argument("--self-test", action="store_true", help="Run fast offline self-test and exit")
    args = ap.parse_args()
    if args.out_root is None:
        args.out_root = args.nsd_root / "newresult"

    if args.self_test:
        self_test()
        return

    import h5py

    h5_path = args.nsd_root / "nsddata_stimuli" / "stimuli" / "nsd" / "nsd_stimuli.hdf5"
    if not h5_path.is_file():
        raise SystemExit(f"NSD stimulus HDF5 not found: {h5_path}")

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
        if device.type == "cuda" and not torch.cuda.is_available():
            raise SystemExit("CUDA requested but not available.")

    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    if use_amp:
        torch.backends.cudnn.benchmark = True

    print(f"Device: {device} | AMP: {use_amp} ({amp_dtype if use_amp else 'off'})", flush=True)
    print("Loading models: Retinotopic Gabor + ResNet-50 (layer3 2x2) + CLIP", args.clip_model, flush=True)
    low_model = RetinotopicGaborColorExtractor().to(device).eval()
    mid_model = SpatialResNet50MidExtractor(grid=2).to(device).eval()
    clip_model = OpenCLIPExtractor(args.clip_model, args.clip_pretrained).to(device).eval()
    clip_dim = clip_model.embed_dim

    dst = args.out_root / "features"
    if args.limit is not None:
        dst = dst / f"_smoke_{args.limit}"

    with h5py.File(h5_path, "r") as h5:
        if "imgBrick" not in h5:
            raise SystemExit("Dataset imgBrick not found in HDF5")
        brick = h5["imgBrick"]
        n_available = int(brick.shape[0])
        if n_available != 73000:
            raise SystemExit(f"Expected 73000 NSD images, found {n_available}")
        n_total = min(n_available, args.limit) if args.limit is not None else n_available

        arrays, state_path, state, start = open_or_resume_outputs(
            dst, n_total, clip_dim, f"{args.clip_model}:{args.clip_pretrained}"
        )
        if start >= n_total:
            print(f"Already completed all {n_total} images in {dst}")
            return

        print(
            f"Single-pass sequential extraction: images {start}..{n_total} | "
            f"HDD chunk={args.chunk_size} | GPU batch={args.batch_size} | out={dst}",
            flush=True,
        )

        def read_chunk(s_idx: int, e_idx: int) -> np.ndarray:
            raw = np.asarray(brick[s_idx:e_idx], dtype=np.uint8)
            return normalize_hwc_to_nchw(raw)

        chunk_bounds = [
            (s, min(s + args.chunk_size, n_total))
            for s in range(start, n_total, args.chunk_size)
        ]
        last_flush = start
        t0 = time.monotonic()

        # Prefetch next sequential HDD chunk in background thread while GPU computes current chunk
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(read_chunk, chunk_bounds[0][0], chunk_bounds[0][1])
            pbar = tqdm(total=n_total - start, unit="img", desc="Stage2 v2 (1-pass)")
            for idx, (cs, ce) in enumerate(chunk_bounds):
                chunk_nchw = future.result()
                if idx + 1 < len(chunk_bounds):
                    ns, ne = chunk_bounds[idx + 1]
                    future = pool.submit(read_chunk, ns, ne)

                n_chunk = ce - cs
                low_buf = np.empty((n_chunk, 576), dtype=np.float32)
                mid_buf = np.empty((n_chunk, 4096), dtype=np.float16)
                clip_buf = np.empty((n_chunk, clip_dim), dtype=np.float32)

                with torch.inference_mode():
                    for b0 in range(0, n_chunk, args.batch_size):
                        b1 = min(b0 + args.batch_size, n_chunk)
                        x_u8 = torch.from_numpy(chunk_nchw[b0:b1]).to(device, non_blocking=True)
                        x_f32 = x_u8.float().mul_(1.0 / 255.0)
                        # Gabor stays in fp32 (tiny & numerically clean)
                        f_low = low_model(x_f32)
                        if use_amp:
                            with torch.amp.autocast("cuda", dtype=amp_dtype):
                                f_mid = mid_model(x_f32)
                                f_clip = clip_model(x_f32)
                        else:
                            f_mid = mid_model(x_f32)
                            f_clip = clip_model(x_f32)

                        low_buf[b0:b1] = f_low.cpu().numpy()
                        mid_buf[b0:b1] = f_mid.to(torch.float16).cpu().numpy()
                        clip_buf[b0:b1] = f_clip.float().cpu().numpy()

                if not (np.isfinite(low_buf).all() and np.isfinite(mid_buf).all() and np.isfinite(clip_buf).all()):
                    raise RuntimeError(f"Non-finite features detected in chunk {cs}:{ce}")

                arrays["low_gabor.npy"][cs:ce] = low_buf
                arrays["mid_cnn.npy"][cs:ce] = mid_buf
                arrays["high_clip.npy"][cs:ce] = clip_buf
                pbar.update(n_chunk)

                if (ce - last_flush) >= args.checkpoint_every or ce == n_total:
                    flush_checkpoint(arrays, state_path, state, ce)
                    last_flush = ce
            pbar.close()

        elapsed = time.monotonic() - t0
        print(
            f"STAGE 2 v2 COMPLETE: {n_total} images in {elapsed/60:.2f} min "
            f"({(n_total-start)/max(elapsed,1):.1f} img/s) -> {dst}",
            flush=True,
        )


if __name__ == "__main__":
    main()
