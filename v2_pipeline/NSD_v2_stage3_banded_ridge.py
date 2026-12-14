#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""NSD v2 stage3 banded ridge. See README.md for commands and inputs."""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.decomposition import PCA
from tqdm import tqdm

GROUPS = (
    ("low", "low_gabor.npy", 576),
    ("mid", "mid_cnn.npy", 4096),
    ("clip", "high_clip.npy", None),  # 768 for ViT-L-14 or 512 for ViT-B-32
)
BETA_VARIANT = "betas_fithrf_GLMdenoise_RR"
DEFAULT_ALPHAS_LOG10 = (-2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0)


def save_json_atomic(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def make_simplex_grid(n_groups: int, steps: int = 5, floor: float = 1e-4) -> np.ndarray:
    """Barycentric simplex grid for n_groups in {1, 2, 3}.

    Replacing exact zeros with `floor` (1e-4) gives a 10,000x larger penalty on
    that feature block, allowing a vertex to effectively switch off irrelevant tiers
    while keeping the linear system strictly positive definite.
    """
    if n_groups == 1:
        return np.array([[1.0]], dtype=np.float64)
    if n_groups == 2:
        pts = []
        for i in range(steps + 1):
            w = np.array([i, steps - i], dtype=np.float64) / steps
            w = np.where(w == 0.0, floor, w)
            w /= w.sum()
            pts.append(w)
        return np.asarray(pts, dtype=np.float64)
    if n_groups == 3:
        pts = []
        for i in range(steps + 1):
            for j in range(steps + 1 - i):
                k = steps - i - j
                w = np.array([i, j, k], dtype=np.float64) / steps
                w = np.where(w == 0.0, floor, w)
                w /= w.sum()
                pts.append(w)
        return np.asarray(pts, dtype=np.float64)
    raise ValueError(f"Unsupported n_groups={n_groups}")


def load_v2_features(out_root: Path) -> dict[str, np.ndarray]:
    folder = out_root / "features"
    prog = folder / "stage2_v2_progress.json"
    if not prog.is_file():
        raise FileNotFoundError(f"Missing Stage 2 v2 progress file: {prog}")
    meta = json.loads(prog.read_text(encoding="utf-8"))
    if not meta.get("completed"):
        raise RuntimeError(f"Stage 2 v2 is not completed yet: {meta}")

    result = {}
    totals = set()
    for key, filename, expected_dim in GROUPS:
        p = folder / filename
        if not p.is_file():
            raise FileNotFoundError(f"Missing v2 feature matrix: {p}")
        arr = np.load(p, mmap_mode="r")
        if arr.ndim != 2:
            raise ValueError(f"{p}: expected 2D array, got {arr.shape}")
        if expected_dim is not None and arr.shape[1] != expected_dim:
            raise ValueError(f"{p}: expected dim {expected_dim}, got {arr.shape[1]}")
        result[key] = arr
        totals.add(arr.shape[0])
    if len(totals) != 1 or next(iter(totals)) != int(meta["images_total"]):
        raise ValueError(f"Feature row mismatch: {totals} vs {meta['images_total']}")
    print(
        "Loaded Stage 2 v2 features:",
        ", ".join(f"{k}={v.shape}({v.dtype})" for k, v in result.items()),
        flush=True,
    )
    return result


def get_trial_table(nsd_root: Path, sid: int) -> pd.DataFrame:
    path = nsd_root / "analysis" / "trial_image_index" / f"subj{sid:02d}_trial_to_image.csv"
    if not path.is_file():
        raise FileNotFoundError(path)
    df = pd.read_csv(path, low_memory=False)
    req = {"nsd_image_index_0based", "session_1based", "beta_trial_in_session_0based", "is_shared1000_design"}
    if not req.issubset(df.columns):
        raise ValueError(f"{path} missing columns: {sorted(req - set(df.columns))}")
    return df


def choose_common_test_ids(nsd_root: Path) -> list[int]:
    common = None
    for sid in range(1, 9):
        df = get_trial_table(nsd_root, sid)
        shared = df.loc[df["is_shared1000_design"].astype(bool), "nsd_image_index_0based"].to_numpy(np.int64)
        counts = Counter(shared.tolist())
        full = {int(i) for i, c in counts.items() if c >= 3}
        common = full if common is None else (common & full)
    ids = sorted(common or [])
    if len(ids) != 515:
        raise RuntimeError(f"Expected 515 shared test images (>=3 reps in all 8 subjects), got {len(ids)}")
    return ids


def make_split(df: pd.DataFrame, test_ids: list[int], seed: int, val_fraction: float):
    ids = df["nsd_image_index_0based"].to_numpy(np.int64)
    is_test = np.isin(ids, test_ids)
    train_pool = np.unique(ids[~is_test])
    rng = np.random.default_rng(seed)
    perm = rng.permutation(train_pool)
    n_val = max(1, round(len(perm) * val_fraction))
    val_ids = perm[:n_val]
    is_val = (~is_test) & np.isin(ids, val_ids)
    is_train = (~is_test) & (~is_val)
    splits = np.full(ids.size, -1, dtype=np.int8)
    splits[is_train] = 0
    splits[is_val] = 1
    splits[is_test] = 2
    assert (splits >= 0).all()
    return ids, splits


def build_block_design(
    arrays: dict[str, np.ndarray],
    ids: np.ndarray,
    splits: np.ndarray,
    pca_dims: dict[str, int],
    seed: int,
):
    """Strictly training-only standardization + PCA + eigenvalue-preserving block scaling.

    Each feature block g is normalized so that mean(||X_{g,train}||_2^2) == 1.0,
    preserving natural PCA variance decay inside each block while making simplex
    weights gamma_g directly comparable across blocks.
    """
    train_unique = np.unique(ids[splits == 0])
    all_unique, inv_idx = np.unique(ids, return_inverse=True)
    tr_mask = splits == 0

    blocks = []
    slices = {}
    notes = {}
    cursor = 0
    for key, _, _ in GROUPS:
        raw = arrays[key]
        learn = np.asarray(raw[train_unique], dtype=np.float32)
        uniq_mat = np.asarray(raw[all_unique], dtype=np.float32)
        if not np.isfinite(learn).all() or not np.isfinite(uniq_mat).all():
            raise ValueError(f"Non-finite values in feature group {key}")

        mu = learn.mean(axis=0, dtype=np.float64).astype(np.float32)
        sd = learn.std(axis=0, dtype=np.float64).astype(np.float32)
        sd[sd < 1e-6] = 1.0
        learn = (learn - mu) / sd
        uniq_mat = (uniq_mat - mu) / sd

        k = min(int(pca_dims[key]), learn.shape[1], learn.shape[0] - 1)
        if k < learn.shape[1]:
            pca = PCA(n_components=k, svd_solver="randomized", random_state=seed)
            pca.fit(learn)
            uniq_proj = pca.transform(uniq_mat).astype(np.float32)
            var_kept = float(pca.explained_variance_ratio_.sum())
        else:
            uniq_proj = uniq_mat
            var_kept = 1.0

        trials = uniq_proj[inv_idx]
        # Center on training trials, scale whole block by RMS norm (preserving PC spectrum!)
        tr_sub = trials[tr_mask]
        block_mean = tr_sub.mean(axis=0, dtype=np.float64).astype(np.float32)
        trials = trials - block_mean
        tr_sub = trials[tr_mask]
        block_rms = float(np.sqrt(np.mean(np.sum(tr_sub.astype(np.float64) ** 2, axis=1))))
        if block_rms < 1e-8:
            raise RuntimeError(f"Degenerate block variance for {key}")
        trials = (trials / block_rms).astype(np.float32)

        blocks.append(np.ascontiguousarray(trials))
        slices[key] = np.arange(cursor, cursor + k, dtype=np.int64)
        cursor += k
        notes[key] = {
            "raw_dim": int(raw.shape[1]),
            "pca_dim": int(k),
            "pca_variance_retained": round(var_kept, 5),
            "block_rms_norm": round(block_rms, 5),
        }

    X = np.ascontiguousarray(np.concatenate(blocks, axis=1), dtype=np.float32)
    return X, slices, notes


def load_beta_mgh(path: Path, expected_t: int, expected_v: int) -> np.ndarray:
    import nibabel as nib

    img = nib.load(str(path))
    if img.shape != (expected_v, 1, 1, expected_t):
        raise ValueError(f"{path}: shape {img.shape}, expected {(expected_v, 1, 1, expected_t)}")
    return np.asarray(img.dataobj, dtype=np.float32).reshape(expected_v, expected_t)


def adjust_session_y(raw: np.ndarray, train_mask: np.ndarray, zscore: bool = True):
    finite = np.isfinite(raw)
    cnt = finite[:, train_mask].sum(axis=1, keepdims=True)
    safe = np.where(finite, raw, 0.0)
    mu = (safe[:, train_mask].sum(axis=1, keepdims=True, dtype=np.float64) / np.maximum(cnt, 1)).astype(np.float32)
    y = np.where(finite, raw, mu) - mu
    if zscore:
        sd = np.sqrt((y[:, train_mask] ** 2).mean(axis=1, keepdims=True, dtype=np.float64)).astype(np.float32)
        sd[sd < 1e-5] = 1.0
        y /= sd
    return np.ascontiguousarray(y, dtype=np.float32), (~finite).sum(axis=1).astype(np.int32)


def accumulate_subject_hemi(
    nsd_root: Path,
    sid: int,
    hemi: str,
    df: pd.DataFrame,
    X: np.ndarray,
    splits: np.ndarray,
    test_ids: list[int],
    ncsnr_min: float,
    max_sessions: int | None,
):
    import nibabel as nib

    subj = f"subj{sid:02d}"
    base = nsd_root / "nsddata_betas" / "ppdata" / subj / "fsaverage" / BETA_VARIANT
    ncsnr_path = base / f"{hemi}.ncsnr.mgh"
    if not ncsnr_path.is_file():
        raise FileNotFoundError(ncsnr_path)
    ncsnr = np.asarray(nib.load(str(ncsnr_path)).dataobj, dtype=np.float32).reshape(-1)
    n_vert_total = len(ncsnr)
    # Exact NSD 3-trial averaged noise ceiling: NC = ncsnr^2 / (ncsnr^2 + 1/3)
    nc3 = np.where(np.isfinite(ncsnr) & (ncsnr > 0), (ncsnr**2) / (ncsnr**2 + 1.0 / 3.0), 0.0).astype(np.float32)
    valid = np.flatnonzero(np.isfinite(ncsnr) & (ncsnr >= ncsnr_min))
    if len(valid) == 0:
        raise RuntimeError(f"{subj} {hemi}: no vertices meet ncsnr >= {ncsnr_min}")

    n_v = len(valid)
    d = X.shape[1]
    xx_tr = np.zeros((d, d), dtype=np.float64)
    xx_val = np.zeros((d, d), dtype=np.float64)
    xty_tr = np.zeros((d, n_v), dtype=np.float32)
    xty_val = np.zeros((d, n_v), dtype=np.float32)
    y2_val = np.zeros(n_v, dtype=np.float64)

    test_ids_arr = np.asarray(test_ids, dtype=np.int64)
    test_sum = np.zeros((len(test_ids_arr), n_v), dtype=np.float32)
    test_cnt = np.zeros(len(test_ids_arr), dtype=np.int32)
    missing_cnt = np.zeros(n_v, dtype=np.int64)

    sessions = df["session_1based"].unique().tolist()
    if max_sessions is not None:
        sessions = sessions[:max_sessions]

    sess_locs = []
    for s in sessions:
        loc = np.flatnonzero(df["session_1based"].to_numpy() == s)
        p = base / f"{hemi}.betas_session{int(s):02d}.mgh"
        if not p.is_file():
            raise FileNotFoundError(p)
        sess_locs.append((s, loc, p))

    n_trials_proc = 0
    n_tr_trials = 0
    n_val_trials = 0

    def _read_sess(item):
        s, loc, p = item
        Yfull = load_beta_mgh(p, len(loc), n_vert_total)
        return s, loc, np.ascontiguousarray(Yfull[valid, :], dtype=np.float32)

    # Background prefetch 1 session ahead to hide HDD read latency
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        fut = pool.submit(_read_sess, sess_locs[0])
        for idx in tqdm(range(len(sess_locs)), desc=f"{subj}/{hemi} HDD stream", unit="sess"):
            s, loc, Y = fut.result()
            if idx + 1 < len(sess_locs):
                fut = pool.submit(_read_sess, sess_locs[idx + 1])

            sk = splits[loc]
            Y, bad = adjust_session_y(Y, sk == 0, zscore=True)
            missing_cnt += bad
            lx = X[loc, :]

            m_tr = sk == 0
            if np.any(m_tr):
                A = np.ascontiguousarray(lx[m_tr], dtype=np.float32)
                B = np.ascontiguousarray(Y[:, m_tr].T, dtype=np.float32)
                xx_tr += np.asarray(A.T @ A, dtype=np.float64)
                xty_tr += A.T @ B
                n_tr_trials += int(m_tr.sum())

            m_val = sk == 1
            if np.any(m_val):
                A = np.ascontiguousarray(lx[m_val], dtype=np.float32)
                B = np.ascontiguousarray(Y[:, m_val].T, dtype=np.float32)
                xx_val += np.asarray(A.T @ A, dtype=np.float64)
                xty_val += A.T @ B
                y2_val += np.sum(B.astype(np.float64) ** 2, axis=0)
                n_val_trials += int(m_val.sum())

            tpos = np.flatnonzero(sk == 2)
            if len(tpos):
                img_ix = df.iloc[loc[tpos]]["nsd_image_index_0based"].to_numpy(np.int64)
                rows = np.searchsorted(test_ids_arr, img_ix)
                np.add.at(test_sum, rows, Y[:, tpos].T)
                np.add.at(test_cnt, rows, 1)

            n_trials_proc += len(loc)
            del Y

    obs = test_cnt > 0
    if max_sessions is None and not np.all(obs):
        raise RuntimeError(f"{subj}: {(~obs).sum()} shared test images missing")
    Y_test = np.ascontiguousarray(test_sum[obs] / test_cnt[obs, None], dtype=np.float32)
    ids_all = df["nsd_image_index_0based"].to_numpy(np.int64)
    first_pos = {int(i): int(np.flatnonzero(ids_all == i)[0]) for i in test_ids_arr[obs]}
    X_test = np.ascontiguousarray(X[[first_pos[int(i)] for i in test_ids_arr[obs]]], dtype=np.float32)
    qc_mask = (missing_cnt / max(n_trials_proc, 1)) <= 0.05

    return {
        "xx_tr": xx_tr,
        "xx_val": xx_val,
        "xty_tr": xty_tr,
        "xty_val": xty_val,
        "y2_val": y2_val,
        "X_test": X_test,
        "Y_test": Y_test,
        "valid": valid,
        "qc_mask": qc_mask,
        "n_vert_total": n_vert_total,
        "ncsnr": ncsnr,
        "nc3": nc3,
        "n_tr": n_tr_trials,
        "n_val": n_val_trials,
        "n_test_images": int(obs.sum()),
    }


def _solve_banded_grid_gpu(
    xx_tr: np.ndarray,
    xx_val: np.ndarray,
    xty_tr: np.ndarray,
    xty_val: np.ndarray,
    y2_val: np.ndarray,
    X_test: np.ndarray,
    Y_test: np.ndarray,
    group_dims: list[int],
    alpha_scales: np.ndarray,
    simplex: np.ndarray,
    n_tr: int,
    n_val: int,
    device: torch.device,
    return_splits: bool = False,
):
    """Exact per-vertex Banded Ridge CV selection + refit on train+val + test evaluation."""
    d = xx_tr.shape[0]
    n_v = xty_tr.shape[1]
    assert sum(group_dims) == d

    # Prepare GPU tensors (float64 for small dxd solves; float32 for dxV matrices to save VRAM)
    A_tr_g = torch.from_numpy(xx_tr).to(device=device, dtype=torch.float64)
    A_val_g = torch.from_numpy(xx_val).to(device=device, dtype=torch.float32)
    A_tv_g = torch.from_numpy(xx_tr + xx_val).to(device=device, dtype=torch.float64)
    B_tr_g = torch.from_numpy(xty_tr).to(device=device, dtype=torch.float32)
    B_val_g = torch.from_numpy(xty_val).to(device=device, dtype=torch.float32)
    B_tv_g = B_tr_g + B_val_g
    y2_v_g = torch.from_numpy(np.maximum(y2_val, 1e-12)).to(device=device, dtype=torch.float32)

    # Precompute group index vector for diagonal penalty construction
    g_ids = np.concatenate([np.full(gd, i, dtype=np.int64) for i, gd in enumerate(group_dims)])

    # Build flat list of (gamma_vec, alpha_rel)
    combos = []
    for g_vec in simplex:
        for a_rel in alpha_scales:
            combos.append((g_vec, float(a_rel)))

    best_r2 = torch.full((n_v,), -1e9, device=device, dtype=torch.float32)
    best_idx = torch.zeros((n_v,), device=device, dtype=torch.int32)

    # 1. Per-vertex validation search
    with torch.inference_mode():
        for c_idx, (g_vec, a_rel) in enumerate(combos):
            pen = (a_rel * max(n_tr, 1)) / g_vec[g_ids]
            M = A_tr_g.clone()
            M.diagonal().add_(torch.from_numpy(pen).to(device=device, dtype=torch.float64))
            # Invert tiny dxd matrix in float64 -> cast to float32 for fast GEMM
            L = torch.linalg.cholesky(M)
            M_inv = torch.cholesky_inverse(L).to(torch.float32)
            W = M_inv @ B_tr_g  # [d, V]
            proj = A_val_g @ W  # [d, V]
            sse = y2_v_g - 2.0 * (W * B_val_g).sum(dim=0) + (W * proj).sum(dim=0)
            r2_val = 1.0 - sse / y2_v_g
            better = r2_val > best_r2
            best_r2 = torch.where(better, r2_val, best_r2)
            best_idx = torch.where(better, torch.tensor(c_idx, device=device, dtype=torch.int32), best_idx)

        # 2. Refit each vertex on train + val using its exact optimal (gamma, alpha)
        X_te_g = torch.from_numpy(X_test).to(device=device, dtype=torch.float32)
        Y_te_g = torch.from_numpy(Y_test).to(device=device, dtype=torch.float32)
        Y_te_c = Y_te_g - Y_te_g.mean(dim=0, keepdim=True)
        ss_tot = torch.clamp((Y_te_c * Y_te_c).sum(dim=0), min=1e-12)

        Yhat_full = torch.empty_like(Y_te_g)
        Yhat_blocks = (
            [torch.empty_like(Y_te_g) for _ in group_dims] if return_splits else None
        )

        # Offsets for each feature block
        offsets = [0]
        for gd in group_dims:
            offsets.append(offsets[-1] + gd)

        n_tv = max(n_tr + n_val, 1)
        unique_combos = torch.unique(best_idx).cpu().tolist()
        for c_idx in unique_combos:
            g_vec, a_rel = combos[int(c_idx)]
            mask = best_idx == int(c_idx)
            pen = (a_rel * n_tv) / g_vec[g_ids]
            M = A_tv_g.clone()
            M.diagonal().add_(torch.from_numpy(pen).to(device=device, dtype=torch.float64))
            L = torch.linalg.cholesky(M)
            M_inv = torch.cholesky_inverse(L).to(torch.float32)
            W_sub = M_inv @ B_tv_g[:, mask]
            if return_splits:
                acc = torch.zeros((X_te_g.shape[0], W_sub.shape[1]), device=device, dtype=torch.float32)
                for b_i in range(len(group_dims)):
                    s0, s1 = offsets[b_i], offsets[b_i + 1]
                    pred_b = X_te_g[:, s0:s1] @ W_sub[s0:s1, :]
                    Yhat_blocks[b_i][:, mask] = pred_b
                    acc += pred_b
                Yhat_full[:, mask] = acc
            else:
                Yhat_full[:, mask] = X_te_g @ W_sub

        # 3. Centered out-of-sample R2, Pearson r, and exact primal Split-R2
        Yhat_c = Yhat_full - Yhat_full.mean(dim=0, keepdim=True)
        sse_te = ((Y_te_c - Yhat_c) ** 2).sum(dim=0)
        r2_te = (1.0 - sse_te / ss_tot).cpu().numpy().astype(np.float32)

        yhat_norm = torch.sqrt(torch.clamp((Yhat_c * Yhat_c).sum(dim=0), min=1e-12))
        r_te = ((Y_te_c * Yhat_c).sum(dim=0) / (torch.sqrt(ss_tot) * yhat_norm)).cpu().numpy().astype(np.float32)

        splits_r2 = None
        if return_splits:
            splits_r2 = []
            for b_i in range(len(group_dims)):
                yb_c = Yhat_blocks[b_i] - Yhat_blocks[b_i].mean(dim=0, keepdim=True)
                # Exact algebraic R2 split: sum_g split_r2_g == r2_te
                sr2 = (2.0 * (Y_te_c * yb_c).sum(dim=0) - (Yhat_c * yb_c).sum(dim=0)) / ss_tot
                splits_r2.append(sr2.cpu().numpy().astype(np.float32))

        best_idx_np = best_idx.cpu().numpy()

    return r2_te, r_te, splits_r2, best_idx_np


def fit_all_variants(
    stats: dict,
    slices: dict[str, np.ndarray],
    alpha_scales: np.ndarray,
    device: torch.device,
):
    valid = stats["valid"]
    qc = stats["qc_mask"]
    n_tot = stats["n_vert_total"]
    keys = [g[0] for g in GROUPS]  # ['low', 'mid', 'clip']

    def to_full_surface(vals: np.ndarray) -> np.ndarray:
        out = np.full(n_tot, np.nan, dtype=np.float32)
        v = vals.astype(np.float32, copy=True)
        v[~qc] = np.nan
        out[valid] = v
        return out

    results = {}
    meta = {}

    # 1. Full 3-space Banded Ridge + exact Split-R2
    full_idx = np.concatenate([slices[k] for k in keys])
    full_dims = [len(slices[k]) for k in keys]
    simplex3 = make_simplex_grid(3, steps=5, floor=1e-4)
    r2_full, r_full, split_list, chosen3 = _solve_banded_grid_gpu(
        stats["xx_tr"][np.ix_(full_idx, full_idx)],
        stats["xx_val"][np.ix_(full_idx, full_idx)],
        stats["xty_tr"][full_idx],
        stats["xty_val"][full_idx],
        stats["y2_val"],
        stats["X_test"][:, full_idx],
        stats["Y_test"],
        full_dims,
        alpha_scales,
        simplex3,
        stats["n_tr"],
        stats["n_val"],
        device,
        return_splits=True,
    )
    # Self-verify exact split sum identity
    split_err = float(np.max(np.abs((split_list[0] + split_list[1] + split_list[2]) - r2_full)))
    if split_err > 1e-4:
        raise RuntimeError(f"Split-R2 algebraic sum mismatch: {split_err}")

    results["full.r2"] = to_full_surface(r2_full)
    results["full.r"] = to_full_surface(r_full)
    for k, sr2 in zip(keys, split_list):
        results[f"split_{k}.r2"] = to_full_surface(sr2)

    # Noise-ceiling normalized R2 (only where NC3 >= 0.05 to prevent noise blowup)
    nc3 = stats["nc3"]
    nc_norm = np.full(n_tot, np.nan, dtype=np.float32)
    ok_nc = np.isfinite(results["full.r2"]) & (nc3 >= 0.05)
    nc_norm[ok_nc] = results["full.r2"][ok_nc] / nc3[ok_nc]
    results["full.r2_ncnorm"] = nc_norm
    results["ncsnr"] = stats["ncsnr"].astype(np.float32)
    results["nc3"] = nc3.astype(np.float32)

    # Continuous SNR-invariant Visual Representation Hierarchy Index (RHI in [0, 2])
    # 0 = pure low_gabor, 1 = pure mid_cnn, 2 = pure high_clip (defined where full R2 >= 0.01)
    p_low = np.maximum(results["split_low.r2"], 0.0)
    p_mid = np.maximum(results["split_mid.r2"], 0.0)
    p_clip = np.maximum(results["split_clip.r2"], 0.0)
    p_sum = p_low + p_mid + p_clip
    rhi = np.full(n_tot, np.nan, dtype=np.float32)
    ok_rhi = np.isfinite(results["full.r2"]) & (results["full.r2"] >= 0.01) & (p_sum > 1e-4)
    rhi[ok_rhi] = (1.0 * p_mid[ok_rhi] + 2.0 * p_clip[ok_rhi]) / p_sum[ok_rhi]
    results["rhi.score"] = rhi

    meta["full"] = {
        "n_simplex_points": int(len(simplex3)),
        "n_alphas": int(len(alpha_scales)),
        "split_r2_max_sum_error": split_err,
        "mean_full_r2": float(np.nanmean(results["full.r2"])),
        "positive_full_r2_frac": float(np.mean(results["full.r2"][np.isfinite(results["full.r2"])] > 0)),
        "mean_split_low": float(np.nanmean(results["split_low.r2"])),
        "mean_split_mid": float(np.nanmean(results["split_mid.r2"])),
        "mean_split_clip": float(np.nanmean(results["split_clip.r2"])),
        "mean_rhi_valid_vertices": float(np.nanmean(rhi)) if np.isfinite(rhi).any() else None,
        "n_rhi_valid_vertices": int(np.isfinite(rhi).sum()),
    }

    # 2. Reduced 2-space Banded Ridge models -> unbiased unique delta-R2
    simplex2 = make_simplex_grid(2, steps=5, floor=1e-4)
    for drop_k in keys:
        keep_keys = [k for k in keys if k != drop_k]
        sub_idx = np.concatenate([slices[k] for k in keep_keys])
        sub_dims = [len(slices[k]) for k in keep_keys]
        r2_wo, _, _, _ = _solve_banded_grid_gpu(
            stats["xx_tr"][np.ix_(sub_idx, sub_idx)],
            stats["xx_val"][np.ix_(sub_idx, sub_idx)],
            stats["xty_tr"][sub_idx],
            stats["xty_val"][sub_idx],
            stats["y2_val"],
            stats["X_test"][:, sub_idx],
            stats["Y_test"],
            sub_dims,
            alpha_scales,
            simplex2,
            stats["n_tr"],
            stats["n_val"],
            device,
            return_splits=False,
        )
        wo_map = to_full_surface(r2_wo)
        delta_map = (results["full.r2"] - wo_map).astype(np.float32)
        results[f"without_{drop_k}.r2"] = wo_map
        results[f"unique_{drop_k}.delta_r2"] = delta_map
        meta[f"unique_{drop_k}"] = {
            "mean_delta_r2": float(np.nanmean(delta_map)),
            "positive_delta_frac": float(np.mean(delta_map[np.isfinite(delta_map)] > 0)),
        }

    # 3. Single-space per-vertex Ridge models
    simplex1 = make_simplex_grid(1)
    for k in keys:
        sub_idx = slices[k]
        r2_only, r_only, _, _ = _solve_banded_grid_gpu(
            stats["xx_tr"][np.ix_(sub_idx, sub_idx)],
            stats["xx_val"][np.ix_(sub_idx, sub_idx)],
            stats["xty_tr"][sub_idx],
            stats["xty_val"][sub_idx],
            stats["y2_val"],
            stats["X_test"][:, sub_idx],
            stats["Y_test"],
            [len(sub_idx)],
            alpha_scales,
            simplex1,
            stats["n_tr"],
            stats["n_val"],
            device,
            return_splits=False,
        )
        results[f"only_{k}.r2"] = to_full_surface(r2_only)
        results[f"only_{k}.r"] = to_full_surface(r_only)
        meta[f"only_{k}"] = {
            "mean_r2": float(np.nanmean(results[f"only_{k}.r2"])),
            "positive_r2_frac": float(np.mean(results[f"only_{k}.r2"][np.isfinite(results[f"only_{k}.r2"])] > 0)),
        }

    return results, meta


def write_group_mean(enc_root: Path, subjects: list[int], config_info: dict) -> None:
    out = enc_root / "group_mean"
    out.mkdir(parents=True, exist_ok=True)
    tags = [
        "full.r2", "full.r", "full.r2_ncnorm", "rhi.score", "ncsnr", "nc3",
        "split_low.r2", "split_mid.r2", "split_clip.r2",
        "unique_low.delta_r2", "unique_mid.delta_r2", "unique_clip.delta_r2",
        "only_low.r2", "only_mid.r2", "only_clip.r2",
        "only_low.r", "only_mid.r", "only_clip.r",
    ]
    summary = {}
    for hemi in ("lh", "rh"):
        summary[hemi] = {}
        for tag in tags:
            arrs = []
            for s in subjects:
                p = enc_root / f"subj{s:02d}" / f"{hemi}.{tag}.npy"
                if not p.is_file():
                    raise FileNotFoundError(p)
                arrs.append(np.load(p, mmap_mode="r"))
            stack = np.stack(arrs, axis=0).astype(np.float32)
            cnt = np.isfinite(stack).sum(axis=0)
            avg = np.divide(
                np.nansum(stack, axis=0),
                cnt,
                out=np.full(stack.shape[1], np.nan, dtype=np.float32),
                where=cnt > 0,
            )
            np.save(out / f"{hemi}.{tag}.npy", avg)
            fin = avg[np.isfinite(avg)]
            summary[hemi][tag] = {
                "mean": round(float(fin.mean()), 6) if len(fin) else None,
                "pos_frac": round(float((fin > 0).mean()), 5) if len(fin) else None,
                "n_valid": int(len(fin)),
            }
    save_json_atomic(
        out / "group_summary.json",
        {
            "version": "nsd-v2-stage3-banded-ridge",
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "subjects": subjects,
            "config": config_info,
            "group_vertex_summary": summary,
        },
    )
    print("\nGroup mean summary (LH):", flush=True)
    for k in ("full.r2", "split_low.r2", "split_mid.r2", "split_clip.r2", "unique_low.delta_r2", "unique_mid.delta_r2", "unique_clip.delta_r2", "rhi.score"):
        print(f"  lh.{k:20s}: mean={summary['lh'][k]['mean']} | pos={summary['lh'][k]['pos_frac']}", flush=True)


def self_test() -> None:
    print("Running NSD v2 Stage 3 Banded Ridge self-test...", flush=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rng = np.random.default_rng(20261103)
    n_tr, n_val, n_te = 800, 150, 120
    d1, d2, d3 = 16, 16, 16
    d = d1 + d2 + d3
    n_v = 300

    # Synthetic ground truth:
    # V[0:100] driven purely by low; V[100:200] by mid; V[200:300] by clip
    X_tr = rng.normal(size=(n_tr, d)).astype(np.float32) / np.sqrt(d1)
    X_val = rng.normal(size=(n_val, d)).astype(np.float32) / np.sqrt(d1)
    X_te = rng.normal(size=(n_te, d)).astype(np.float32) / np.sqrt(d1)
    W_true = np.zeros((d, n_v), dtype=np.float32)
    W_true[:d1, :100] = rng.normal(scale=0.8, size=(d1, 100))
    W_true[d1:d1+d2, 100:200] = rng.normal(scale=0.8, size=(d2, 100))
    W_true[d1+d2:, 200:300] = rng.normal(scale=0.8, size=(d3, 100))

    Y_tr = X_tr @ W_true + rng.normal(scale=0.5, size=(n_tr, n_v)).astype(np.float32)
    Y_val = X_val @ W_true + rng.normal(scale=0.5, size=(n_val, n_v)).astype(np.float32)
    Y_te = X_te @ W_true + rng.normal(scale=0.5, size=(n_te, n_v)).astype(np.float32)

    stats = {
        "xx_tr": (X_tr.T @ X_tr).astype(np.float64),
        "xx_val": (X_val.T @ X_val).astype(np.float64),
        "xty_tr": (X_tr.T @ Y_tr).astype(np.float32),
        "xty_val": (X_val.T @ Y_val).astype(np.float32),
        "y2_val": np.sum(Y_val.astype(np.float64) ** 2, axis=0),
        "X_test": X_te,
        "Y_test": Y_te,
        "valid": np.arange(n_v, dtype=np.int64),
        "qc_mask": np.ones(n_v, dtype=bool),
        "n_vert_total": n_v,
        "ncsnr": np.full(n_v, 0.8, dtype=np.float32),
        "nc3": np.full(n_v, 0.65, dtype=np.float32),
        "n_tr": n_tr,
        "n_val": n_val,
        "n_test_images": n_te,
    }
    slices = {
        "low": np.arange(0, d1, dtype=np.int64),
        "mid": np.arange(d1, d1 + d2, dtype=np.int64),
        "clip": np.arange(d1 + d2, d, dtype=np.int64),
    }
    alphas = np.power(10.0, DEFAULT_ALPHAS_LOG10)
    res, meta = fit_all_variants(stats, slices, alphas, device)

    # Verify each synthetic cortical zone is accurately recovered!
    rhi_low = float(np.nanmean(res["rhi.score"][:100]))
    rhi_mid = float(np.nanmean(res["rhi.score"][100:200]))
    rhi_clip = float(np.nanmean(res["rhi.score"][200:300]))
    assert rhi_low < 0.15 and 0.85 < rhi_mid < 1.15 and rhi_clip > 1.85, (rhi_low, rhi_mid, rhi_clip)
    assert meta["unique_low"]["mean_delta_r2"] > 0.1
    assert meta["unique_mid"]["mean_delta_r2"] > 0.1
    assert meta["unique_clip"]["mean_delta_r2"] > 0.1
    print(
        f"SELF-TEST PASS on {device}: split_err={meta['full']['split_r2_max_sum_error']:.2e} | "
        f"RHI(low/mid/clip)={rhi_low:.3f} / {rhi_mid:.3f} / {rhi_clip:.3f}"
    )


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--nsd-root", type=Path, default=Path("data/nsd"), help="Read-only raw NSD root")
    ap.add_argument("--out-root", type=Path, default=None, help="v2 output root")
    ap.add_argument("--subjects", type=int, nargs="+", default=[1, 2, 3, 4, 5, 6, 7, 8])
    ap.add_argument("--pca-dims", type=str, default="128,128,128", help="low,mid,clip PCA dims (train-only)")
    ap.add_argument("--ncsnr-min", type=float, default=0.05)
    ap.add_argument("--val-fraction", type=float, default=0.10)
    ap.add_argument("--seed", type=int, default=20261103)
    ap.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    ap.add_argument("--max-sessions", type=int, default=None, help="Fast smoke test on first N sessions")
    ap.add_argument("--force", action="store_true", help="Overwrite completed subject/hemi outputs")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.out_root is None:
        args.out_root = args.nsd_root / "newresult"

    if args.self_test:
        self_test()
        return

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
        if device.type == "cuda" and not torch.cuda.is_available():
            raise SystemExit("CUDA requested but unavailable")

    dims = [int(x) for x in args.pca_dims.split(",")]
    if len(dims) != 3 or any(d < 8 for d in dims):
        ap.error("--pca-dims must be 3 integers >= 8 (low,mid,clip)")
    pca_dims = dict(zip([g[0] for g in GROUPS], dims))
    alpha_scales = np.power(10.0, DEFAULT_ALPHAS_LOG10)
    subjects = sorted(set(args.subjects))

    arrays = load_v2_features(args.out_root)
    test_ids = choose_common_test_ids(args.nsd_root)
    smoke = args.max_sessions is not None
    enc_root = args.out_root / ("encoding_smoke" if smoke else "encoding")
    enc_root.mkdir(parents=True, exist_ok=True)

    config_info = {
        "subjects": subjects,
        "pca_dims": pca_dims,
        "alphas_log10": list(DEFAULT_ALPHAS_LOG10),
        "ncsnr_min": args.ncsnr_min,
        "val_fraction": args.val_fraction,
        "seed": args.seed,
        "n_common_test_images": len(test_ids),
        "beta_variant": BETA_VARIANT,
        "smoke_max_sessions": args.max_sessions,
    }
    save_json_atomic(enc_root / "stage3_v2_config.json", config_info)
    print(f"Stage 3 v2 Banded Ridge | Device={device} | PCA={pca_dims} | Out={enc_root}", flush=True)

    t_all = time.monotonic()
    for sid in subjects:
        subj_dir = enc_root / f"subj{sid:02d}"
        if (
            not args.force
            and (subj_dir / "lh.fit_summary.json").is_file()
            and (subj_dir / "rh.fit_summary.json").is_file()
        ):
            print(f"SKIP subj{sid:02d} (already completed; use --force to recompute)", flush=True)
            continue

        df = get_trial_table(args.nsd_root, sid)
        if args.max_sessions is not None:
            df = df.loc[df["session_1based"] <= args.max_sessions].reset_index(drop=True)
        img_ids, splits = make_split(df, test_ids, args.seed + sid, args.val_fraction)
        X, slices, feat_notes = build_block_design(arrays, img_ids, splits, pca_dims, args.seed + sid)
        print(
            f"\nsubj{sid:02d}: trials={len(img_ids)} | X={X.shape} | "
            f"train={(splits==0).sum()} val={(splits==1).sum()} test={(splits==2).sum()}",
            flush=True,
        )

        subj_dir.mkdir(parents=True, exist_ok=True)
        for hemi in ("lh", "rh"):
            if not args.force and (subj_dir / f"{hemi}.fit_summary.json").is_file():
                print(f"  SKIP subj{sid:02d}/{hemi}", flush=True)
                continue
            t0 = time.monotonic()
            stats = accumulate_subject_hemi(
                args.nsd_root, sid, hemi, df, X, splits, test_ids, args.ncsnr_min, args.max_sessions
            )
            t1 = time.monotonic()
            res, fit_meta = fit_all_variants(stats, slices, alpha_scales, device)
            t2 = time.monotonic()

            for tag, arr in res.items():
                np.save(subj_dir / f"{hemi}.{tag}.npy", arr)
            summary = {
                "subject": f"subj{sid:02d}",
                "hemi": hemi,
                "created_utc": datetime.now(timezone.utc).isoformat(),
                "n_trials": len(img_ids),
                "n_train_trials": stats["n_tr"],
                "n_val_trials": stats["n_val"],
                "n_test_images": stats["n_test_images"],
                "n_vertices_modeled": int(len(stats["valid"])),
                "n_vertices_qc_pass": int(stats["qc_mask"].sum()),
                "features": feat_notes,
                "fit": fit_meta,
                "timing_sec": {
                    "hdd_stream": round(t1 - t0, 2),
                    "gpu_banded_ridge": round(t2 - t1, 2),
                },
            }
            save_json_atomic(subj_dir / f"{hemi}.fit_summary.json", summary)
            print(
                f"  DONE subj{sid:02d}/{hemi}: stream={t1-t0:.1f}s | GPU fit={t2-t1:.2f}s | "
                f"full_R2={fit_meta['full']['mean_full_r2']:.5f} | "
                f"split(low/mid/clip)={fit_meta['full']['mean_split_low']:.5f}/"
                f"{fit_meta['full']['mean_split_mid']:.5f}/{fit_meta['full']['mean_split_clip']:.5f}",
                flush=True,
            )
            del stats, res
        del X

    if not smoke and subjects == list(range(1, 9)):
        write_group_mean(enc_root, subjects, config_info)

    print(f"\nSTAGE 3 v2 COMPLETE in {(time.monotonic()-t_all)/60:.2f} min -> {enc_root}", flush=True)


if __name__ == "__main__":
    main()
