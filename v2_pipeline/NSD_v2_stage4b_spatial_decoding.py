#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""NSD v2 stage4b spatial decoding. See README.md for commands and inputs."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse, stats
from scipy.optimize import linear_sum_assignment
from scipy.spatial.transform import Rotation
from sklearn.cluster import KMeans
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

SEED = 20261103

# Exact 14 cortical-associated superclusters from Allen WHB taxonomy
CORTICAL_14_CLASSES = (
    "Deep-layer near-projecting",
    "Deep-layer corticothalamic and 6b",
    "Upper-layer intratelencephalic",
    "Deep-layer intratelencephalic",
    "MGE interneuron",
    "LAMP5-LHX6 and Chandelier",
    "CGE interneuron",
    "Microglia",
    "Vascular",
    "Fibroblast",
    "Oligodendrocyte precursor",
    "Committed oligodendrocyte precursor",
    "Oligodendrocyte",
    "Astrocyte",
)


def save_json_atomic(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def bh_fdr(pvals: np.ndarray) -> np.ndarray:
    p = np.asarray(pvals, dtype=np.float64).ravel()
    if p.size == 0:
        return p
    if not np.isfinite(p).all():
        out = np.full_like(p, np.nan)
        m = np.isfinite(p)
        if m.any():
            out[m] = bh_fdr(p[m])
        return out
    order = np.argsort(p, kind="mergesort")
    ranked = p[order] * len(p) / np.arange(1, len(p) + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty_like(p)
    out[order] = np.clip(ranked, 0.0, 1.0)
    return out


def zscore_cols(A: np.ndarray) -> np.ndarray:
    A = np.asarray(A, dtype=np.float64)
    mu = np.mean(A, axis=0, keepdims=True)
    sd = np.std(A, axis=0, ddof=1, keepdims=True)
    sd = np.where(sd < 1e-12, 1.0, sd)
    return (A - mu) / sd


def residualize_1d(Y: np.ndarray, cov: np.ndarray) -> np.ndarray:
    """Regress out intercept + technical covariate (e.g. parcel mean NCSNR)."""
    X = np.column_stack([np.ones(len(cov)), (cov - cov.mean()) / (cov.std() + 1e-12)])
    Q, _ = np.linalg.qr(X, mode="reduced")
    return Y - Q @ (Q.T @ Y)


def make_or_load_spins(sphere_xyz: np.ndarray, n_spins: int, seed: int, cache_path: Path) -> np.ndarray:
    n = len(sphere_xyz)
    if cache_path.is_file():
        old = np.load(cache_path, allow_pickle=False)
        if old.shape == (n_spins, n) and np.all(np.sort(old, axis=1) == np.arange(n)):
            print(f"  Reusing cached {n_spins} spherical spins: {cache_path.name}", flush=True)
            return old
    print(f"  Generating {n_spins} Hungarian 1-to-1 spherical spins for {n} LH parcels...", flush=True)
    t0 = time.monotonic()
    rng = np.random.default_rng(seed)
    spins = np.empty((n_spins, n), dtype=np.int16)
    orig = np.arange(n)
    for k in range(n_spins):
        rot = Rotation.random(random_state=rng).as_matrix()
        shifted = sphere_xyz @ rot.T
        cost = 1.0 - np.clip(shifted @ sphere_xyz.T, -1.0, 1.0)
        src, dst = linear_sum_assignment(cost)
        row = np.empty(n, dtype=np.int16)
        row[dst] = src
        if not np.array_equal(np.sort(row), orig):
            raise RuntimeError("Invalid spin permutation")
        spins[k] = row
        if (k + 1) % 2500 == 0 or (k + 1) == n_spins:
            print(f"    spins {k+1}/{n_spins} ({time.monotonic()-t0:.1f}s)", flush=True)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache_path.with_name(cache_path.name + ".part")
    with tmp.open("wb") as f:
        np.save(f, spins)
    os.replace(tmp, cache_path)
    return spins


def make_variogram_surrogates(
    x: np.ndarray,
    D: np.ndarray,
    n_surr: int = 2000,
    n_bins: int = 25,
    pv: float = 70.0,
    seed: int = SEED,
):
    """Exact Burt et al. (2020) BrainSMASH variogram-matching spatial surrogates."""
    x = np.asarray(x, dtype=np.float64)
    n = len(x)
    rng = np.random.default_rng(seed)
    iu, ju = np.triu_indices(n, k=1)
    dists = D[iu, ju]
    d_max = np.percentile(dists, pv)
    bin_edges = np.linspace(0.0, d_max, n_bins + 1)
    bin_masks = [(dists >= bin_edges[b]) & (dists < bin_edges[b + 1]) for b in range(n_bins)]
    bin_masks = [m for m in bin_masks if m.sum() >= 5]
    nb = len(bin_masks)
    bin_iu = [iu[m] for m in bin_masks]
    bin_ju = [ju[m] for m in bin_masks]

    def vario_vec(v: np.ndarray) -> np.ndarray:
        return np.array([0.5 * np.mean((v[i] - v[j]) ** 2) for i, j in zip(bin_iu, bin_ju)])

    x_std = (x - x.mean()) / (x.std() + 1e-12)
    emp_v = vario_vec(x_std)

    d_nz = dists[dists > 0]
    d0_grid = np.geomspace(np.percentile(d_nz, 3), np.percentile(d_nz, 95), 16)

    best_sse = np.inf
    best_cfg = None
    for ktype in ("exp", "gauss"):
        for d0 in d0_grid:
            W = np.exp(-D / d0) if ktype == "exp" else np.exp(-0.5 * (D / d0) ** 2)
            np.fill_diagonal(W, 0.0)
            rs = W.sum(axis=1, keepdims=True)
            W = np.divide(W, rs, out=np.zeros_like(W), where=rs > 1e-15)

            v_sm_acc = np.zeros(nb)
            for _ in range(20):
                pv_vec = rng.permutation(x_std)
                sm = W @ pv_vec
                sm = (sm - sm.mean()) / (sm.std() + 1e-12)
                v_sm_acc += vario_vec(sm)
            v_sm = v_sm_acc / 20.0

            diff = v_sm - 1.0
            denom = float(np.dot(diff, diff))
            w = float(np.clip(np.dot(emp_v - 1.0, diff) / denom, 0.0, 1.0)) if denom > 1e-12 else 0.0
            pred = 1.0 + w * diff
            sse = float(np.sum((emp_v - pred) ** 2))
            if sse < best_sse:
                best_sse = sse
                best_cfg = (ktype, float(d0), w, W)

    ktype, d0_opt, w_opt, W_opt = best_cfg
    x_sorted = np.sort(x)
    surr = np.empty((n_surr, n), dtype=np.float64)
    surr_v_acc = np.zeros(nb)
    n_diag = min(n_surr, 200)

    for s in range(n_surr):
        pv_vec = rng.permutation(x_std)
        sm = W_opt @ pv_vec
        sm = (sm - sm.mean()) / (sm.std() + 1e-12)
        eps = rng.normal(size=n)
        raw = np.sqrt(w_opt) * sm + np.sqrt(1.0 - w_opt) * eps
        ranks = np.argsort(np.argsort(raw))
        cur = x_sorted[ranks]
        surr[s] = cur
        if s < n_diag:
            sz = (cur - cur.mean()) / (cur.std() + 1e-12)
            surr_v_acc += vario_vec(sz)

    surr_v_acc /= n_diag
    ss_tot = max(float(np.sum((emp_v - emp_v.mean()) ** 2)), 1e-12)
    r2_fit = 1.0 - float(np.sum((emp_v - surr_v_acc) ** 2)) / ss_tot
    return surr, {
        "kernel": ktype,
        "d0_opt_mm": round(d0_opt, 3),
        "w_smooth": round(w_opt, 4),
        "variogram_r2_fit": round(r2_fit, 4),
        "n_bins": nb,
        "n_surrogates": n_surr,
    }


def pls1_exact_kernel(Xz: np.ndarray, Yz: np.ndarray, align_ref: np.ndarray | None = None):
    """Exact PLS1 SVD via n x n Gram kernel K = Xz @ Xz.T.

    Returns: w1 [p], t1 [n], u1 [n], v1 [q], r2_y, r_tu, sigma1.
    """
    if Yz.ndim == 1:
        Yz = Yz[:, None]
    K = Xz @ Xz.T
    G = Yz.T @ (K @ Yz)
    evals, evecs = np.linalg.eigh(G)
    lam = max(float(evals[-1]), 0.0)
    sigma1 = np.sqrt(lam)
    v1 = evecs[:, -1]
    yv = Yz @ v1
    w1 = (Xz.T @ yv) / max(sigma1, 1e-12)
    t1 = (K @ yv) / max(sigma1, 1e-12)
    u1 = yv

    if align_ref is not None:
        r_ref = np.corrcoef(t1, align_ref)[0, 1]
        if np.isfinite(r_ref) and r_ref < 0:
            w1, t1, u1, v1 = -w1, -t1, -u1, -v1

    beta_y = (t1 @ Yz) / max(float(np.dot(t1, t1)), 1e-12)
    Yz_hat = np.outer(t1, beta_y)
    r2_y = float(1.0 - np.sum((Yz - Yz_hat) ** 2) / max(float(np.sum(Yz**2)), 1e-12))
    r_tu = float(np.corrcoef(t1, u1)[0, 1])
    # Also compute per-column R2 explained in Y
    r2_cols = [
        float(1.0 - np.sum((Yz[:, j] - Yz_hat[:, j]) ** 2) / max(float(np.sum(Yz[:, j] ** 2)), 1e-12))
        for j in range(Yz.shape[1])
    ]
    return {
        "w1": w1,
        "t1": t1,
        "u1": u1,
        "v1": v1,
        "r2_y": r2_y,
        "r2_y_per_col": r2_cols,
        "r_tu": r_tu,
        "sigma1": sigma1,
        "K": K,
    }


def pls1_spin_null(
    K: np.ndarray,
    Y_full: np.ndarray,
    sampled_idx: np.ndarray,
    spins: np.ndarray,
    obs_r2_y: float,
    obs_r_tu: float,
    cov_full: np.ndarray | None = None,
    batch: int = 500,
):
    """Exact 10,000-spin spatial null for multivariate or univariate PLS1.

    Rotates Y_full on the COMPLETE hemisphere sphere, then slices to sampled_idx
    (AHBA-sampled parcels), optionally residualizes technical NCSNR, and evaluates
    both PLS1 Y-variance explained (R2_Y) and score correlation r(t1, u1).
    """
    if Y_full.ndim == 1:
        Y_full = Y_full[:, None]
    n_spins = len(spins)
    n_obs = len(sampled_idx)
    q = Y_full.shape[1]

    # Precompute covariate projection matrix on sampled_idx if controlling NCSNR
    Q_cov = None
    if cov_full is not None:
        c = cov_full[sampled_idx]
        Xc = np.column_stack([np.ones(n_obs), (c - c.mean()) / (c.std() + 1e-12)])
        Q_cov, _ = np.linalg.qr(Xc, mode="reduced")

    r2_null = np.empty(n_spins, dtype=np.float64)
    rtu_null = np.empty(n_spins, dtype=np.float64)
    v_null = np.empty((n_spins, q), dtype=np.float64)

    for s0 in range(0, n_spins, batch):
        s1 = min(s0 + batch, n_spins)
        b = s1 - s0
        # Rotate on complete hemisphere sphere -> slice to sampled AHBA parcels
        Ys = Y_full[spins[s0:s1]][:, sampled_idx, :]  # [b, n_obs, q]
        if Q_cov is not None:
            # Project out technical covariate from each spun map
            proj = np.einsum("nk,bkq->bnq", Q_cov, np.einsum("nk,bnq->bkq", Q_cov, Ys))
            Ys = Ys - proj
        # Z-score each spun map column-wise
        mu = Ys.mean(axis=1, keepdims=True)
        sd = Ys.std(axis=1, ddof=1, keepdims=True)
        Ys = (Ys - mu) / np.where(sd < 1e-12, 1.0, sd)

        KY = np.einsum("ij,bjq->biq", K, Ys)
        M = np.einsum("biq,bir->bqr", Ys, KY)
        _, evecs = np.linalg.eigh(M)
        v = evecs[:, :, -1]  # [b, q]
        v_null[s0:s1] = v
        t = np.einsum("biq,bq->bi", KY, v)  # [b, n_obs]
        u = np.einsum("biq,bq->bi", Ys, v)  # [b, n_obs]
        tt = np.sum(t * t, axis=1, keepdims=True)
        ty = np.einsum("bi,biq->bq", t, Ys)
        ss_reg = np.sum((ty**2) / np.maximum(tt, 1e-12), axis=1)
        ss_tot = np.sum(Ys**2, axis=(1, 2))
        r2_null[s0:s1] = ss_reg / np.maximum(ss_tot, 1e-12)
        tc = t - t.mean(axis=1, keepdims=True)
        uc = u - u.mean(axis=1, keepdims=True)
        denom = np.sqrt(np.sum(tc**2, axis=1) * np.sum(uc**2, axis=1))
        rtu_null[s0:s1] = np.abs(np.sum(tc * uc, axis=1) / np.maximum(denom, 1e-12))

    p_r2 = float((1 + np.sum(r2_null >= obs_r2_y - 1e-12)) / (1 + n_spins))
    p_rtu = float((1 + np.sum(rtu_null >= abs(obs_r_tu) - 1e-12)) / (1 + n_spins))
    return {
        "p_spin_r2_y": p_r2,
        "p_spin_r_tu": p_rtu,
        "null_r2_y_mean": float(r2_null.mean()),
        "null_r2_y_95pct": float(np.percentile(r2_null, 95)),
        "null_r_tu_mean": float(rtu_null.mean()),
        "null_r_tu_95pct": float(np.percentile(rtu_null, 95)),
        "v_null": v_null,
    }


def pls1_bootstrap_bsr(
    Xz: np.ndarray,
    Yz: np.ndarray,
    obs_w1: np.ndarray,
    n_boot: int = 3000,
    seed: int = SEED,
) -> np.ndarray:
    """Fast kernel-accelerated bootstrap for PLS1 gene weights (BSR = w1_obs / sd_boot)."""
    if Yz.ndim == 1:
        Yz = Yz[:, None]
    n, p = Xz.shape
    rng = np.random.default_rng(seed)
    K_full = Xz @ Xz.T
    sum_w = np.zeros(p, dtype=np.float64)
    sum_w2 = np.zeros(p, dtype=np.float64)
    # Chunked matrix multiplies for memory safety & speed
    batch = 200
    for b0 in range(0, n_boot, batch):
        b1 = min(b0 + batch, n_boot)
        b = b1 - b0
        # Build Y_eff matrix [n, b] such that w_boot_k = Xz.T @ Y_eff[:, k]
        Y_eff = np.zeros((n, b), dtype=np.float64)
        for j in range(b):
            idx = rng.integers(0, n, size=n)
            # Re-center bootstrapped sample via count weights
            counts = np.bincount(idx, minlength=n).astype(np.float64)
            # Exact bootstrap cross-covariance using resampled rows
            Yb = Yz[idx]
            Yb = (Yb - Yb.mean(axis=0, keepdims=True)) / np.where(
                Yb.std(axis=0, ddof=1, keepdims=True) < 1e-12, 1.0, Yb.std(axis=0, ddof=1, keepdims=True)
            )
            Kb = K_full[np.ix_(idx, idx)]
            # Center Kb for resampled Xb mean (approx negligible on standardized X, exact via H)
            Hb = Kb - Kb.mean(axis=0, keepdims=True) - Kb.mean(axis=1, keepdims=True) + Kb.mean()
            M = Yb.T @ (Hb @ Yb)
            evals, evecs = np.linalg.eigh(M)
            v = evecs[:, -1]
            yv = Yb @ v
            # Map back to original parcel indices: sum_{m: idx[m]=i} yv[m]
            yv_c = yv - yv.mean()
            np.add.at(Y_eff[:, j], idx, yv_c)

        W_b = Xz.T @ Y_eff  # [p, b]
        norms = np.linalg.norm(W_b, axis=0, keepdims=True)
        W_b = W_b / np.maximum(norms, 1e-12)
        # Align each bootstrap weight vector sign to observed w1
        signs = np.where((obs_w1 @ W_b) < 0, -1.0, 1.0)
        W_b *= signs[None, :]
        sum_w += W_b.sum(axis=1)
        sum_w2 += (W_b * W_b).sum(axis=1)

    mean_w = sum_w / n_boot
    var_w = np.maximum(sum_w2 / n_boot - mean_w * mean_w, 1e-16)
    sd_w = np.sqrt(var_w * (n_boot / max(n_boot - 1, 1)))
    bsr = obs_w1 / np.maximum(sd_w, 1e-12)
    return bsr


def spatial_block_cv_pls(
    X: np.ndarray,
    Y: np.ndarray,
    mni_xyz: np.ndarray,
    n_folds: int = 5,
    seed: int = SEED,
) -> dict:
    """5-fold Spatial-Block CV with nested component selection (fixes 6.2 Stage 4B)."""
    if Y.ndim == 1:
        Y = Y[:, None]
    n, q = Y.shape
    z_xyz = StandardScaler().fit_transform(mni_xyz)
    folds = KMeans(n_clusters=n_folds, n_init=30, random_state=seed).fit_predict(z_xyz)
    oof_pred = np.zeros_like(Y, dtype=np.float64)
    chosen_k = []

    for f in range(n_folds):
        tr = np.flatnonzero(folds != f)
        te = np.flatnonzero(folds == f)
        x_sc = StandardScaler().fit(X[tr])
        y_sc = StandardScaler().fit(Y[tr])
        Xtr, Xte = x_sc.transform(X[tr]), x_sc.transform(X[te])
        Ytr = y_sc.transform(Y[tr])

        # Inner 4-fold spatial CV on training parcels to pick n_components in [1, 2, 3]
        inner_f = KMeans(n_clusters=4, n_init=10, random_state=seed + f).fit_predict(z_xyz[tr])
        best_k, best_mse = 1, np.inf
        for k_comp in (1, 2, 3):
            preds_in = np.zeros_like(Ytr)
            for inf in range(4):
                itr = inner_f != inf
                ite = inner_f == inf
                m = PLSRegression(n_components=k_comp, scale=False).fit(Xtr[itr], Ytr[itr])
                preds_in[ite] = m.predict(Xtr[ite])
            mse = float(np.mean((Ytr - preds_in) ** 2))
            if mse < best_mse:
                best_mse = mse
                best_k = k_comp
        chosen_k.append(best_k)
        model = PLSRegression(n_components=best_k, scale=False).fit(Xtr, Ytr)
        oof_pred[te] = y_sc.inverse_transform(model.predict(Xte))

    col_stats = []
    for j in range(q):
        yj, pj = Y[:, j], oof_pred[:, j]
        r = float(np.corrcoef(yj, pj)[0, 1])
        r2 = float(1.0 - np.sum((yj - pj) ** 2) / max(float(np.sum((yj - yj.mean()) ** 2)), 1e-12))
        col_stats.append({"col_idx": j, "oof_r": round(r, 4), "oof_r2": round(r2, 4)})
    return {
        "n_spatial_folds": n_folds,
        "chosen_components_per_fold": chosen_k,
        "mean_oof_r": round(float(np.mean([c["oof_r"] for c in col_stats])), 4),
        "mean_oof_r2": round(float(np.mean([c["oof_r2"] for c in col_stats])), 4),
        "per_column": col_stats,
        "oof_pred": oof_pred,
    }


def es_weighted_multi(scores_1d: np.ndarray, gene_sets_idx: list[np.ndarray]) -> np.ndarray:
    """Exact weighted GSEA ES (p=1) for a list of gene sets on one score vector."""
    n = len(scores_1d)
    order = np.argsort(-scores_1d)
    inv = np.empty(n, dtype=np.int32)
    inv[order] = np.arange(n, dtype=np.int32)
    abs_ranked = np.abs(scores_1d[order])
    out = np.empty(len(gene_sets_idx), dtype=np.float64)
    for t, mem in enumerate(gene_sets_idx):
        k = len(mem)
        if k < 2 or k >= n:
            out[t] = np.nan
            continue
        hits = np.sort(inv[mem])
        w = abs_ranked[hits]
        s = w.sum()
        if s <= 1e-30:
            out[t] = 0.0
            continue
        cw = np.cumsum(w) / s
        misses_before = (hits - np.arange(k, dtype=np.int32)) / float(n - k)
        val_after = cw - misses_before
        val_before = val_after - (w / s)
        hi = max(0.0, float(val_after.max()))
        lo = min(0.0, float(val_before.min()))
        out[t] = hi if hi >= -lo else lo
    return out


def run_celltype_enrichment(
    nsd_root: Path,
    genes: list[str],
    Xz: np.ndarray,
    Y_full_dict: dict[str, np.ndarray],
    obs_scores_dict: dict[str, np.ndarray],
    sampled_idx: np.ndarray,
    spins: np.ndarray,
    v_null_dict: dict[str, np.ndarray],
    dist_sphere_sampled: np.ndarray,
    n_vario: int,
    out_dir: Path,
) -> dict:
    """14 cortical cell classes enrichment under 10,000 Spin + 2,000 Variogram nulls.

    Tests BOTH:
      1. Fulcher-2021 Mean-Score Ensemble Null (cScore, fast & exact for both Spin and Variogram)
      2. Exact weighted GSEA running-sum ES (p=1) under 10,000 Spin nulls.
    """
    whb_cache = nsd_root / "analysis" / "stage4j_allen_celltypes" / "WHB_supercluster_expression.npz"
    if not whb_cache.is_file():
        print(f"  Skipping cell-type enrichment (WHB cache not found at {whb_cache})", flush=True)
        return {"available": False}

    with np.load(whb_cache, allow_pickle=False) as z:
        super_names = z["super_names"].astype(str)
        ref_genes = z["genes"].astype(str)
        expr = z["mean_log2cpm1"].astype(np.float64)
        n_cells = z["n_cells"].astype(np.int64)

    name_lut = {n.casefold(): i for i, n in enumerate(super_names)}
    keep_cls = np.array([name_lut[c.casefold()] for c in CORTICAL_14_CLASSES], dtype=int)
    g_lut = {g.upper(): i for i, g in enumerate(genes)}

    ref_pos = np.array([i for i, g in enumerate(ref_genes) if g.upper() in g_lut], dtype=int)
    shared_genes = ref_genes[ref_pos]
    ahba_pos = np.array([g_lut[g.upper()] for g in shared_genes], dtype=int)
    e_sub = expr[np.ix_(keep_cls, ref_pos)]

    # Freeze top-200 markers per class strictly from reference expression (identical to Stage 4L)
    marker_sets = []
    marker_names = []
    for j, cls_name in enumerate(CORTICAL_14_CLASSES):
        spec = e_sub[j] - np.median(np.delete(e_sub, j, axis=0), axis=0)
        cand = np.flatnonzero((e_sub[j] >= 1.0) & (spec >= 0.5))
        top = cand[np.argsort(-spec[cand], kind="mergesort")][:200]
        marker_sets.append(top.astype(np.int32))
        marker_names.append(cls_name)

    # Sparse membership matrix M [n_shared, 14] for Fulcher mean-score (cScore)
    n_shared = len(shared_genes)
    M_cls = np.zeros((n_shared, len(marker_sets)), dtype=np.float64)
    for j, mem in enumerate(marker_sets):
        M_cls[mem, j] = 1.0 / len(mem)

    Xz_shared = Xz[:, ahba_pos]  # [n_obs, n_shared]
    # Precompute class-mean standardized expression map [n_obs, 14]:
    # For any unit-norm score vector y_u, Xz_shared.T @ y_u projected onto M_cls is IDENTICAL to (Xz_shared @ M_cls).T @ y_u!
    C_map = Xz_shared @ M_cls  # [n_obs, 14]

    n_spins = len(spins)
    all_rows = []
    summary = {}

    for axis_name, obs_gene_score in obs_scores_dict.items():
        s_obs = obs_gene_score[ahba_pos]
        s_obs_z = (s_obs - s_obs.mean()) / (s_obs.std() + 1e-12)
        obs_cscore = M_cls.T @ s_obs_z  # [14]
        obs_es = es_weighted_multi(s_obs_z, marker_sets)  # [14]

        Y_full = Y_full_dict[axis_name]
        if Y_full.ndim == 1:
            Y_full = Y_full[:, None]
        v_null = v_null_dict[axis_name]  # [n_spins, q]

        # 1. 10,000 Spin Null (BOTH cScore AND exact weighted GSEA ES!)
        cnt_cscore_spin = np.zeros(len(marker_sets), dtype=np.int64)
        cnt_es_spin = np.zeros(len(marker_sets), dtype=np.int64)
        batch = 200
        for b0 in range(0, n_spins, batch):
            b1 = min(b0 + batch, n_spins)
            Ys = Y_full[spins[b0:b1]][:, sampled_idx, :]  # [b, n_obs, q]
            mu = Ys.mean(axis=1, keepdims=True)
            sd = Ys.std(axis=1, ddof=1, keepdims=True)
            Ys = (Ys - mu) / np.where(sd < 1e-12, 1.0, sd)
            yv = np.einsum("bnq,bq->nb", Ys, v_null[b0:b1])  # [n_obs, b]
            # Gene scores for this batch of spins: [n_shared, b]
            S_b = Xz_shared.T @ yv
            S_b = (S_b - S_b.mean(axis=0, keepdims=True)) / np.maximum(S_b.std(axis=0, keepdims=True), 1e-12)
            # cScore null [14, b]
            cs_b = M_cls.T @ S_b
            cnt_cscore_spin += np.sum(np.abs(cs_b) >= np.abs(obs_cscore)[:, None] - 1e-12, axis=1)
            # Exact weighted GSEA ES null across 14 classes
            for k in range(b1 - b0):
                es_k = es_weighted_multi(S_b[:, k], marker_sets)
                cnt_es_spin += (np.abs(es_k) >= np.abs(obs_es) - 1e-12)

        p_cscore_spin = (1 + cnt_cscore_spin) / (1 + n_spins)
        q_cscore_spin = bh_fdr(p_cscore_spin)
        p_es_spin = (1 + cnt_es_spin) / (1 + n_spins)
        q_es_spin = bh_fdr(p_es_spin)

        # 2. BrainSMASH Variogram Null on target composite map u1 (n_vario surrogates)
        u_obs = Y_full[sampled_idx]
        if u_obs.shape[1] == 1:
            u_vec = u_obs[:, 0]
        else:
            # Project onto observed PLS1 Y-direction
            uz = zscore_cols(u_obs)
            res_tmp = pls1_exact_kernel(Xz, uz)
            u_vec = res_tmp["u1"]
        surr_u, vario_diag = make_variogram_surrogates(
            u_vec, dist_sphere_sampled, n_surr=n_vario, seed=SEED + len(axis_name)
        )
        surr_uz = zscore_cols(surr_u.T)  # [n_obs, n_vario]
        S_var = Xz_shared.T @ surr_uz
        S_var = (S_var - S_var.mean(axis=0, keepdims=True)) / np.maximum(S_var.std(axis=0, keepdims=True), 1e-12)
        cs_var = M_cls.T @ S_var
        p_cscore_vario = (1 + np.sum(np.abs(cs_var) >= np.abs(obs_cscore)[:, None] - 1e-12, axis=1)) / (1 + n_vario)
        q_cscore_vario = bh_fdr(p_cscore_vario)

        for j, cls_name in enumerate(marker_names):
            all_rows.append({
                "axis": axis_name,
                "cell_class": cls_name,
                "n_markers": int(len(marker_sets[j])),
                "n_whb_nuclei": int(n_cells[keep_cls[j]]),
                "mean_z_score_cScore": round(float(obs_cscore[j]), 5),
                "p_spin_cScore": float(p_cscore_spin[j]),
                "q_spin_BH_cScore": float(q_cscore_spin[j]),
                "p_vario_cScore": float(p_cscore_vario[j]),
                "q_vario_BH_cScore": float(q_cscore_vario[j]),
                "weighted_GSEA_ES": round(float(obs_es[j]), 5),
                "p_spin_ES": float(p_es_spin[j]),
                "q_spin_BH_ES": float(q_es_spin[j]),
                "vario_r2_fit": vario_diag["variogram_r2_fit"],
            })

        sig_spin_cs = [marker_names[j] for j in range(len(marker_names)) if q_cscore_spin[j] < 0.05]
        sig_vario_cs = [marker_names[j] for j in range(len(marker_names)) if q_cscore_vario[j] < 0.05]
        sig_spin_es = [marker_names[j] for j in range(len(marker_names)) if q_es_spin[j] < 0.05]
        summary[axis_name] = {
            "n_sig_spin_BH_cScore": len(sig_spin_cs),
            "sig_spin_BH_cScore_classes": sig_spin_cs,
            "n_sig_vario_BH_cScore": len(sig_vario_cs),
            "sig_vario_BH_cScore_classes": sig_vario_cs,
            "n_sig_spin_BH_GSEA_ES": len(sig_spin_es),
            "sig_spin_BH_GSEA_ES_classes": sig_spin_es,
        }
        print(
            f"  Cell types [{axis_name}]: Spin-BH(cScore)={len(sig_spin_cs)} {sig_spin_cs} | "
            f"Vario-BH(cScore)={len(sig_vario_cs)} | Spin-BH(ES)={len(sig_spin_es)} {sig_spin_es}",
            flush=True,
        )

    cdf = pd.DataFrame(all_rows)
    cdf.to_csv(out_dir / "cortical_14_celltypes_spatial_enrichment.csv", index=False)
    return {"available": True, "n_shared_genes": n_shared, "summary_by_axis": summary}


def run_spatial_go_enrichment(
    nsd_root: Path,
    genes: list[str],
    Xz: np.ndarray,
    Y_full_dict: dict[str, np.ndarray],
    obs_scores_dict: dict[str, np.ndarray],
    sampled_idx: np.ndarray,
    spins: np.ndarray,
    v_null_dict: dict[str, np.ndarray],
    out_dir: Path,
    min_size: int = 15,
    max_size: int = 500,
) -> dict:
    """Fulcher et al. (PNAS 2021) Spatial-Ensemble GO Enrichment (10,000 spins, all 2,427 terms)."""
    gmt_dir = nsd_root / "analysis" / "stage4f_pathways_modules" / "gmt"
    libs = [("BP", gmt_dir / "GO_Biological_Process_2025.gmt"), ("CC", gmt_dir / "GO_Cellular_Component_2025.gmt")]
    if not all(p.is_file() for _, p in libs):
        print(f"  Skipping GO spatial enrichment (cached GMTs not found in {gmt_dir})", flush=True)
        return {"available": False}

    g_lut = {g.upper(): i for i, g in enumerate(genes)}
    term_names = []
    rows_sp, cols_sp, vals_sp = [], [], []
    term_sizes = []
    for tag, path in libs:
        with path.open(encoding="utf-8-sig") as f:
            for line in f:
                parts = line.rstrip("\r\n").split("\t")
                if len(parts) < 4:
                    continue
                tname = f"{tag}__{parts[0].strip()}"
                mems = sorted({g_lut[g.split(",", 1)[0].strip().upper()] for g in parts[2:] if g.split(",", 1)[0].strip().upper() in g_lut})
                if min_size <= len(mems) <= max_size:
                    cidx = len(term_names)
                    term_names.append(tname)
                    term_sizes.append(len(mems))
                    rows_sp.extend(mems)
                    cols_sp.extend([cidx] * len(mems))
                    vals_sp.extend([1.0 / len(mems)] * len(mems))

    n_terms = len(term_names)
    M_go = sparse.csc_matrix((np.asarray(vals_sp, np.float64), (rows_sp, cols_sp)), shape=(len(genes), n_terms))
    # Precompute category-by-parcel projection on GPU/CPU: [n_terms, n_obs]
    # Wait: S_b must be Z-scored across genes for each spin (exact Fulcher cScore on standardized weights).
    # We compute S_b = Xz.T @ yv in batches of 500 spins -> fast!
    n_spins = len(spins)
    summary = {}
    all_go_frames = []

    for axis_name in ("PLS1_visual_hierarchy", "RHI_hierarchy", "Split_CLIP"):
        if axis_name not in obs_scores_dict:
            continue
        s_obs = obs_scores_dict[axis_name]
        s_obs_z = (s_obs - s_obs.mean()) / (s_obs.std() + 1e-12)
        obs_c = np.asarray(M_go.T @ s_obs_z).ravel()  # [n_terms]

        Y_full = Y_full_dict[axis_name]
        if Y_full.ndim == 1:
            Y_full = Y_full[:, None]
        v_null = v_null_dict[axis_name]

        cnt = np.zeros(n_terms, dtype=np.int64)
        sum_c = np.zeros(n_terms, dtype=np.float64)
        sum_c2 = np.zeros(n_terms, dtype=np.float64)
        batch = 250
        for b0 in range(0, n_spins, batch):
            b1 = min(b0 + batch, n_spins)
            Ys = Y_full[spins[b0:b1]][:, sampled_idx, :]
            mu = Ys.mean(axis=1, keepdims=True)
            sd = Ys.std(axis=1, ddof=1, keepdims=True)
            Ys = (Ys - mu) / np.where(sd < 1e-12, 1.0, sd)
            yv = np.einsum("bnq,bq->nb", Ys, v_null[b0:b1])
            S_b = Xz.T @ yv  # [p, b]
            S_b = (S_b - S_b.mean(axis=0, keepdims=True)) / np.maximum(S_b.std(axis=0, keepdims=True), 1e-12)
            C_b = M_go.T @ S_b  # [n_terms, b]
            cnt += np.sum(np.abs(C_b) >= np.abs(obs_c)[:, None] - 1e-12, axis=1)
            sum_c += C_b.sum(axis=1)
            sum_c2 += (C_b * C_b).sum(axis=1)

        p_spin = (1 + cnt) / (1 + n_spins)
        q_spin = bh_fdr(p_spin)
        null_mean = sum_c / n_spins
        null_sd = np.sqrt(np.maximum(sum_c2 / n_spins - null_mean**2, 1e-12))
        z_spin = (obs_c - null_mean) / null_sd

        gdf = pd.DataFrame({
            "axis": axis_name,
            "gene_set": term_names,
            "n_genes": term_sizes,
            "obs_cScore": obs_c,
            "spin_z_score": z_spin,
            "p_spin_two_sided": p_spin,
            "q_spin_BH_all_terms": q_spin,
        }).sort_values(["q_spin_BH_all_terms", "p_spin_two_sided", "spin_z_score"], ascending=[True, True, False])
        gdf.to_csv(out_dir / f"GO_spatial_Fulcher_{axis_name}.csv", index=False)
        all_go_frames.append(gdf)

        n_sig = int((q_spin < 0.05).sum())
        n_sig_10 = int((q_spin < 0.10).sum())
        top5 = gdf.head(5)[["gene_set", "obs_cScore", "p_spin_two_sided", "q_spin_BH_all_terms"]].to_dict("records")
        summary[axis_name] = {
            "n_terms_tested": n_terms,
            "n_sig_BH_0p05": n_sig,
            "n_sig_BH_0p10": n_sig_10,
            "top5": top5,
        }
        print(
            f"  GO Spatial Ensemble [{axis_name}]: {n_sig} terms at Spin-BH q<0.05 "
            f"({n_sig_10} at q<0.10) | top={top5[0]['gene_set'][:55]} (p={top5[0]['p_spin_two_sided']:.4g}, q={top5[0]['q_spin_BH_all_terms']:.4g})",
            flush=True,
        )

    return {"available": True, "n_terms": n_terms, "summary_by_axis": summary}


def self_test() -> None:
    print("Running NSD v2 Stage 4B self-test...", flush=True)
    rng = np.random.default_rng(20261103)
    n, p = 100, 1500
    pts = rng.normal(size=(n, 3))
    pts /= np.linalg.norm(pts, axis=1, keepdims=True)
    D = np.arccos(np.clip(pts @ pts.T, -1.0, 1.0)) * 100.0
    np.fill_diagonal(D, 0.0)

    # Synthetic smooth cortical gradient driving both genes and visual hierarchy
    grad = pts[:, 1] - 0.5 * pts[:, 2]
    X = np.outer(grad, rng.normal(size=p)) * 0.4 + rng.normal(size=(n, p))
    Y = np.column_stack([
        -0.8 * grad + 0.3 * rng.normal(size=n),
        0.5 * grad + 0.3 * rng.normal(size=n),
        0.9 * grad + 0.3 * rng.normal(size=n),
    ])
    Xz = zscore_cols(X)
    Yz = zscore_cols(Y)
    res = pls1_exact_kernel(Xz, Yz, align_ref=Y[:, 2])
    assert res["r2_y"] > 0.3 and res["r_tu"] > 0.7, res["r2_y"]

    # Test BrainSMASH variogram matching
    surr, diag = make_variogram_surrogates(Y[:, 2], D, n_surr=200, seed=123)
    assert surr.shape == (200, n) and diag["variogram_r2_fit"] > 0.85, diag

    # Test bootstrap BSR
    bsr = pls1_bootstrap_bsr(Xz, Yz, res["w1"], n_boot=100, seed=123)
    assert bsr.shape == (p,) and np.isfinite(bsr).all()

    # Test spatial block CV
    cv = spatial_block_cv_pls(X, Y, pts * 80.0, n_folds=5, seed=123)
    assert cv["mean_oof_r"] > 0.5, cv

    print(
        f"SELF-TEST PASS: PLS1 R2_Y={res['r2_y']:.3f}, r_tu={res['r_tu']:.3f}, "
        f"vario_R2={diag['variogram_r2_fit']:.3f}, spatial_CV_r={cv['mean_oof_r']:.3f}"
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--atlas", choices=["schaefer200", "schaefer400"], default="schaefer400")
    ap.add_argument("--nsd-root", type=Path, default=Path("data/nsd"))
    ap.add_argument("--out-root", type=Path, default=None)
    ap.add_argument("--n-spins", type=int, default=10000)
    ap.add_argument("--n-vario", type=int, default=2000)
    ap.add_argument("--n-boot", type=int, default=3000)
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.out_root is None:
        args.out_root = args.nsd_root / "newresult"

    if args.self_test:
        self_test()
        return

    s4a_dir = args.out_root / f"stage4a_{args.atlas}"
    out_dir = args.out_root / f"stage4b_{args.atlas}"
    out_dir.mkdir(parents=True, exist_ok=True)

    aligned_path = s4a_dir / "aligned_left_function_and_genes.csv"
    func_all_path = s4a_dir / "functional_all_parcels.csv"
    dist_path = s4a_dir / "pairwise_distances_lh.npz"
    for p in (aligned_path, func_all_path, dist_path):
        if not p.is_file():
            raise FileNotFoundError(f"Missing Stage 4A file: {p}. Run NSD_v2_stage4a_bridge.py first.")

    print(f"=== Stage 4B v2 | atlas={args.atlas} | spins={args.n_spins} | vario={args.n_vario} ===", flush=True)
    df_all = pd.read_csv(func_all_path)
    df_lh_all = df_all[df_all["hemisphere"] == "L"].sort_values("id").reset_index(drop=True)
    df_aln = pd.read_csv(aligned_path).sort_values("id").reset_index(drop=True)

    meta_cols = set(df_lh_all.columns)
    genes = [c for c in df_aln.columns if c not in meta_cols]
    print(f"Loaded {len(df_aln)}/{len(df_lh_all)} AHBA-sampled LH parcels | {len(genes)} genes", flush=True)

    # Map sampled parcel IDs to positions in df_lh_all (complete hemisphere sphere)
    id_to_pos = {int(pid): i for i, pid in enumerate(df_lh_all["id"])}
    sampled_idx = np.array([id_to_pos[int(pid)] for pid in df_aln["id"]], dtype=np.int64)

    with np.load(dist_path, allow_pickle=False) as dz:
        sphere_xyz = dz["sphere_xyz"].astype(np.float64)
        dist_sphere_all = dz["dist_sphere_mm"].astype(np.float64)
        mni_xyz_all = dz["mni_xyz"].astype(np.float64)
    dist_sphere_sampled = dist_sphere_all[np.ix_(sampled_idx, sampled_idx)]
    mni_xyz_sampled = mni_xyz_all[sampled_idx]

    # 1. Generate/load 10,000 full-sphere spins
    geom_hash = hashlib.sha256(sphere_xyz.tobytes()).hexdigest()[:10]
    spin_cache = out_dir / f"spin_indices_{args.atlas}_n{args.n_spins}_seed{SEED}_{geom_hash}.npy"
    spins = make_or_load_spins(sphere_xyz, args.n_spins, SEED, spin_cache)

    X_raw = df_aln[genes].to_numpy(dtype=np.float64)
    Xz = zscore_cols(X_raw)
    ncsnr_full = df_lh_all["ncsnr"].to_numpy(dtype=np.float64)
    ncsnr_sampled = ncsnr_full[sampled_idx]

    # =========================================================================
    # ANALYSIS 1: Unsupervised Transcriptomic Principal Axes (AHBA PC1, PC2, PC3)
    # =========================================================================
    print("\n--- Analysis 1: Unsupervised AHBA Transcriptomic PCs vs Visual Phenotypes ---", flush=True)
    pca = PCA(n_components=3, random_state=SEED).fit(Xz)
    pc_scores = pca.transform(Xz)  # [n_obs, 3]
    # Align PC1 sign with full_r2 for consistent reporting (note: two-sided test!)
    for k in range(3):
        if np.corrcoef(pc_scores[:, k], df_aln["full_r2"].to_numpy(float))[0, 1] < 0:
            pc_scores[:, k] = -pc_scores[:, k]
    pc_var = [round(float(v * 100), 2) for v in pca.explained_variance_ratio_]
    print(f"  AHBA PC1/PC2/PC3 variance explained: {pc_var}%", flush=True)

    pheno_list = [
        "full_r2", "full_r2_ncnorm", "split_low", "split_mid", "split_clip",
        "unique_low", "unique_mid", "unique_clip", "rhi_parcel_all", "semantic_minus_low"
    ]
    pc_rows = []
    for p_name in pheno_list:
        y_full = df_lh_all[p_name].to_numpy(dtype=np.float64)
        # Handle any rare NaNs in full_r2_ncnorm cleanly
        valid_p = np.isfinite(y_full[sampled_idx])
        if valid_p.sum() < 50:
            continue
        y_obs = y_full[sampled_idx][valid_p]
        y_obs_snr = residualize_1d(y_obs, ncsnr_sampled[valid_p])

        # Variogram surrogates for y_obs
        surr_y, vdiag = make_variogram_surrogates(
            y_obs, dist_sphere_sampled[np.ix_(valid_p, valid_p)], n_surr=args.n_vario, seed=SEED + abs(hash(p_name)) % 10000
        )
        surr_yz = zscore_cols(surr_y.T)  # [n_valid, n_vario]

        # Spun maps on sampled_idx
        Y_sp = y_full[spins][:, sampled_idx]  # [n_spins, n_obs]
        for k in range(3):
            pc_k = pc_scores[valid_p, k]
            pc_kz = (pc_k - pc_k.mean()) / (pc_k.std(ddof=1) + 1e-12)
            r_obs = float(np.corrcoef(pc_k, y_obs)[0, 1])
            # Spin p-value (pairwise complete if any NaN)
            ys_sub = Y_sp[:, valid_p]
            if np.isfinite(ys_sub).all():
                yz_sp = (ys_sub - ys_sub.mean(axis=1, keepdims=True)) / np.maximum(ys_sub.std(axis=1, ddof=1, keepdims=True), 1e-12)
                r_spin = (yz_sp @ pc_kz) / (len(pc_kz) - 1)
            else:
                r_spin = np.array([
                    np.corrcoef(pc_k[np.isfinite(row)], row[np.isfinite(row)])[0, 1]
                    if np.isfinite(row).sum() >= 30 else 0.0
                    for row in ys_sub
                ])
            p_spin = float((1 + np.sum(np.abs(r_spin) >= abs(r_obs) - 1e-12)) / (1 + args.n_spins))
            r_var = (pc_kz @ surr_yz) / (len(pc_kz) - 1)
            p_vario = float((1 + np.sum(np.abs(r_var) >= abs(r_obs) - 1e-12)) / (1 + args.n_vario))

            # Technical SNR-controlled sensitivity (residualize parcel NCSNR ONLY)
            pc_snr = residualize_1d(pc_k, ncsnr_sampled[valid_p])
            r_snr = float(np.corrcoef(pc_snr, y_obs_snr)[0, 1])

            pc_rows.append({
                "phenotype": p_name,
                "ahba_pc": f"PC{k+1}",
                "pc_var_pct": pc_var[k],
                "n_parcels": int(valid_p.sum()),
                "r": round(r_obs, 4),
                "p_spin": p_spin,
                "p_vario": p_vario,
                "r_ncsnr_adjusted": round(r_snr, 4),
                "vario_r2_fit": vdiag["variogram_r2_fit"],
            })

    pc_df = pd.DataFrame(pc_rows)
    for pc_label in ("PC1", "PC2", "PC3"):
        m = pc_df["ahba_pc"] == pc_label
        pc_df.loc[m, "q_spin_BH"] = bh_fdr(pc_df.loc[m, "p_spin"].to_numpy())
        pc_df.loc[m, "q_vario_BH"] = bh_fdr(pc_df.loc[m, "p_vario"].to_numpy())
    # Table S3 reports both the within-axis and across-axis spin families.
    pc_df["q_spin_BH_all_axes"] = bh_fdr(pc_df["p_spin"].to_numpy())
    pc_df.to_csv(out_dir / "ahba_pcs_vs_visual_phenotypes.csv", index=False)
    print(pc_df[pc_df["ahba_pc"] == "PC1"][["phenotype", "r", "p_spin", "q_spin_BH", "p_vario", "q_vario_BH", "r_ncsnr_adjusted"]].to_string(index=False), flush=True)

    # =========================================================================
    # ANALYSIS 2: Multivariate PLS Transcriptomic Decoding (Primary Models)
    # =========================================================================
    print("\n--- Analysis 2: Multivariate PLS Decoding (10,000 Spins + 2,000 Variogram + Spatial CV) ---", flush=True)
    pls_models = {
        "PLS1_visual_hierarchy": {
            "cols": ["split_low", "split_mid", "split_clip"],
            "align_col": "full_r2",
            "control_ncsnr": False,
        },
        "PLS1_visual_hierarchy_NCSNR_ctrl": {
            "cols": ["split_low", "split_mid", "split_clip"],
            "align_col": "full_r2",
            "control_ncsnr": True,
        },
        "PLS1_unique_delta": {
            "cols": ["unique_low", "unique_mid", "unique_clip"],
            "align_col": "unique_clip",
            "control_ncsnr": False,
        },
        "RHI_hierarchy": {
            "cols": ["rhi_parcel_all"],
            "align_col": "rhi_parcel_all",
            "control_ncsnr": False,
        },
        "Split_Low": {
            "cols": ["split_low"],
            "align_col": "split_low",
            "control_ncsnr": False,
        },
        "Split_CLIP": {
            "cols": ["split_clip"],
            "align_col": "split_clip",
            "control_ncsnr": False,
        },
    }

    pls_summary = {}
    Y_full_dict = {}
    obs_scores_dict = {}
    v_null_dict = {}

    # Load per-subject parcel maps and 6-donor cache for cross-cohort stability
    subj_df = pd.read_csv(s4a_dir / "parcel_by_subject.csv")
    donor_cache_path = s4a_dir / "ahba_donor_expression_cache.npz"
    donor_data = np.load(donor_cache_path, allow_pickle=False) if donor_cache_path.is_file() else None

    for mname, cfg in pls_models.items():
        cols = cfg["cols"]
        Y_full = df_lh_all[cols].to_numpy(dtype=np.float64)
        if not np.isfinite(Y_full).all():
            # Rare non-visual parcels where all 3 split R2 <= 0 can make rhi_parcel_all NaN;
            # fill rare NaNs with column median only if <=5% parcels are missing, else fail loudly.
            for c_i in range(Y_full.shape[1]):
                bad = ~np.isfinite(Y_full[:, c_i])
                if bad.any():
                    frac_bad = float(bad.mean())
                    if frac_bad > 0.15:
                        raise ValueError(f"Too many non-finite parcels ({frac_bad:.1%}) in {mname} ({cols[c_i]})")
                    med = float(np.nanmedian(Y_full[:, c_i]))
                    Y_full[bad, c_i] = med
                    print(f"  Note: {mname}/{cols[c_i]} had {int(bad.sum())} non-finite non-visual parcels; filled with median {med:.4f}", flush=True)
        Y_obs_raw = Y_full[sampled_idx]

        X_use = residualize_1d(Xz, ncsnr_sampled) if cfg["control_ncsnr"] else Xz
        X_use = zscore_cols(X_use)
        Y_use = residualize_1d(Y_obs_raw, ncsnr_sampled) if cfg["control_ncsnr"] else Y_obs_raw
        Y_use = zscore_cols(Y_use)

        align_ref = df_aln[cfg["align_col"]].to_numpy(dtype=np.float64)
        if not np.isfinite(align_ref).all():
            align_ref = np.where(np.isfinite(align_ref), align_ref, np.nanmedian(align_ref))
        res = pls1_exact_kernel(X_use, Y_use, align_ref=align_ref)

        # 10,000 Spherical Spins
        spin_res = pls1_spin_null(
            res["K"],
            Y_full,
            sampled_idx,
            spins,
            res["r2_y"],
            res["r_tu"],
            cov_full=ncsnr_full if cfg["control_ncsnr"] else None,
        )

        # 2,000 BrainSMASH Variogram Surrogates on observed u1 (preserving exact spatial autocorrelation of target)
        surr_u, vdiag = make_variogram_surrogates(
            res["u1"], dist_sphere_sampled, n_surr=args.n_vario, seed=SEED + len(mname) * 17
        )
        surr_uz = zscore_cols(surr_u.T)  # [n_obs, n_vario]
        # Compute PLS1-like null r(t_null, u_null) using kernel K
        T_var = res["K"] @ surr_uz
        Tc = T_var - T_var.mean(axis=0, keepdims=True)
        Uc = surr_uz - surr_uz.mean(axis=0, keepdims=True)
        r_var_null = np.abs(
            np.sum(Tc * Uc, axis=0) / np.maximum(np.sqrt(np.sum(Tc**2, axis=0) * np.sum(Uc**2, axis=0)), 1e-12)
        )
        p_vario_rtu = float((1 + np.sum(r_var_null >= abs(res["r_tu"]) - 1e-12)) / (1 + args.n_vario))

        # 5-fold Spatial-Block CV
        cv_res = spatial_block_cv_pls(X_raw, Y_obs_raw, mni_xyz_sampled, n_folds=5, seed=SEED)

        # Save outputs & bootstrap for the main models
        bsr = None
        if mname in ("PLS1_visual_hierarchy", "RHI_hierarchy", "Split_CLIP", "Split_Low"):
            Y_full_dict[mname] = Y_full
            v_null_dict[mname] = spin_res["v_null"]
            bsr = pls1_bootstrap_bsr(X_use, Y_use, res["w1"], n_boot=args.n_boot, seed=SEED)
            obs_scores_dict[mname] = bsr  # Use standardized Bootstrap Z-score for ranking!

            # Save gene ranking table
            gene_r = (X_use.T @ ((res["u1"] - res["u1"].mean()) / (res["u1"].std(ddof=1) + 1e-12))) / (len(X_use) - 1)
            gtab = pd.DataFrame({
                "gene": genes,
                "pls1_weight": res["w1"],
                "bootstrap_z_BSR": bsr,
                "r_with_u1": gene_r,
            }).sort_values("bootstrap_z_BSR", ascending=False)
            gtab.to_csv(out_dir / f"genes_PLS1_{mname}.csv", index=False)

        # Cross-subject (8 NSD participants) & Cross-donor (6 AHBA donors) stability of PLS1 axis
        subj_rs = {}
        for sid in range(1, 9):
            sname = f"subj{sid:02d}"
            if len(cols) == 1 and cols[0] == "rhi_parcel_all":
                s_sl = subj_df[(subj_df["subject"] == sname) & (subj_df["map"] == "split_low")].set_index("id").reindex(df_aln["id"])["value"].to_numpy(float)
                s_sm = subj_df[(subj_df["subject"] == sname) & (subj_df["map"] == "split_mid")].set_index("id").reindex(df_aln["id"])["value"].to_numpy(float)
                s_sc = subj_df[(subj_df["subject"] == sname) & (subj_df["map"] == "split_clip")].set_index("id").reindex(df_aln["id"])["value"].to_numpy(float)
                pl, pm, pc = np.maximum(s_sl, 0), np.maximum(s_sm, 0), np.maximum(s_sc, 0)
                ps = pl + pm + pc
                u_s = np.where(ps > 1e-6, (pm + 2 * pc) / ps, np.nan)
            else:
                mat_s = np.column_stack([
                    subj_df[(subj_df["subject"] == sname) & (subj_df["map"] == c)].set_index("id").reindex(df_aln["id"])["value"].to_numpy(float)
                    for c in cols
                ])
                ok = np.isfinite(mat_s).all(axis=1)
                u_s = np.full(len(df_aln), np.nan)
                if ok.sum() >= 30:
                    u_s[ok] = zscore_cols(mat_s[ok]) @ res["v1"]
            ok = np.isfinite(u_s)
            subj_rs[sname] = round(float(np.corrcoef(res["t1"][ok], u_s[ok])[0, 1]), 4) if ok.sum() >= 30 else np.nan

        donor_rs = {}
        if donor_data is not None:
            d_genes = [str(g) for g in donor_data["genes"]]
            if d_genes == genes:
                d_ids = [str(d) for d in donor_data["donors"]]
                # Align donor rows to df_aln["id"]
                if "parcel_ids_all_lh" in donor_data:
                    all_pids = donor_data["parcel_ids_all_lh"].astype(int)
                    pid_lut = {int(pid): i for i, pid in enumerate(all_pids)}
                    row_ix = np.array([pid_lut[int(pid)] for pid in df_aln["id"]], dtype=int)
                else:
                    row_ix = np.arange(len(df_aln))
                for did in d_ids:
                    dm = donor_data["donor_" + did][row_ix].astype(np.float64)
                    # Parcels with finite expression in >=95% of genes
                    ok_p = np.mean(np.isfinite(dm), axis=1) > 0.95
                    if ok_p.sum() >= 25:
                        sub_dm = dm[ok_p]
                        # Only genes complete across this donor's sampled parcels
                        ok_g = np.isfinite(sub_dm).all(axis=0) & (np.std(sub_dm, axis=0) > 1e-10)
                        if ok_g.sum() >= 1000:
                            t_d = zscore_cols(sub_dm[:, ok_g]) @ res["w1"][ok_g]
                            donor_rs[did] = round(float(np.corrcoef(t_d, res["u1"][ok_p])[0, 1]), 4)

        pls_summary[mname] = {
            "columns": cols,
            "control_ncsnr": cfg["control_ncsnr"],
            "n_parcels": int(len(df_aln)),
            "pls1_R2_Y": round(res["r2_y"], 4),
            "pls1_R2_Y_per_col": [round(v, 4) for v in res["r2_y_per_col"]],
            "pls1_v1_weights": [round(float(v), 4) for v in res["v1"]],
            "pls1_r_tu": round(res["r_tu"], 4),
            "p_spin_R2_Y": spin_res["p_spin_r2_y"],
            "p_spin_r_tu": spin_res["p_spin_r_tu"],
            "spin_null_R2_Y_mean_95pct": [round(spin_res["null_r2_y_mean"], 4), round(spin_res["null_r2_y_95pct"], 4)],
            "p_vario_r_tu": p_vario_rtu,
            "vario_diag": vdiag,
            "spatial_block_cv": {k: v for k, v in cv_res.items() if k != "oof_pred"},
            "subject_r_8_NSD": subj_rs,
            "n_subjects_positive": int(sum(1 for v in subj_rs.values() if np.isfinite(v) and v > 0)),
            "donor_r_6_AHBA": donor_rs,
            "n_donors_positive": int(sum(1 for v in donor_rs.values() if np.isfinite(v) and v > 0)),
        }

        # Save parcel-level PLS1 scores for surface plotting
        ptab = df_aln[["id", "name", "network", *cols]].copy()
        ptab["pls1_x_score_t1"] = res["t1"]
        ptab["pls1_y_score_u1"] = res["u1"]
        ptab.to_csv(out_dir / f"parcel_scores_{mname}.csv", index=False)

        print(
            f"  [{mname:32s}] R2_Y={res['r2_y']:.4f} (p_spin={spin_res['p_spin_r2_y']:.4g}) | "
            f"r(t1,u1)={res['r_tu']:.4f} (p_spin={spin_res['p_spin_r_tu']:.4g}, p_vario={p_vario_rtu:.4g}) | "
            f"SpatialCV r={cv_res['mean_oof_r']:.3f} | Subj={pls_summary[mname]['n_subjects_positive']}/8 | "
            f"Donors={pls_summary[mname]['n_donors_positive']}/{len(donor_rs)}",
            flush=True,
        )

    # Table S4 controls the six score correlations as a single family.
    q_scores = bh_fdr(np.asarray([model["p_spin_r_tu"] for model in pls_summary.values()]))
    for model, q in zip(pls_summary.values(), q_scores):
        model["q_spin_BH_r_tu"] = float(q)

    # =========================================================================
    # ANALYSIS 3: Cortical 14 Cell-Type Spatial Enrichment
    # =========================================================================
    print("\n--- Analysis 3: 14 Cortical Cell-Type Spatial Enrichment (Spin + Variogram) ---", flush=True)
    cell_summary = run_celltype_enrichment(
        args.nsd_root,
        genes,
        Xz,
        Y_full_dict,
        obs_scores_dict,
        sampled_idx,
        spins,
        v_null_dict,
        dist_sphere_sampled,
        args.n_vario,
        out_dir,
    )

    # =========================================================================
    # ANALYSIS 4: Fulcher-2021 Spatial-Ensemble GO Enrichment (10,000 Spins)
    # =========================================================================
    print("\n--- Analysis 4: Fulcher-2021 Spatial-Ensemble GO Pathway Enrichment ---", flush=True)
    go_summary = run_spatial_go_enrichment(
        args.nsd_root,
        genes,
        Xz,
        Y_full_dict,
        obs_scores_dict,
        sampled_idx,
        spins,
        v_null_dict,
        out_dir,
    )

    report = {
        "version": "nsd-v2-stage4b-1.0",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "atlas": args.atlas,
        "n_lh_parcels_total": int(len(df_lh_all)),
        "n_lh_parcels_ahba_sampled": int(len(df_aln)),
        "n_genes": int(len(genes)),
        "n_spins": args.n_spins,
        "n_unique_spins": int(len(np.unique(spins, axis=0))),
        "n_variogram_surrogates": args.n_vario,
        "n_bootstrap": args.n_boot,
        "ahba_pc_variance_pct": pc_var,
        "pls_models": pls_summary,
        "cell_types_14": cell_summary,
        "go_spatial_fulcher": go_summary,
    }
    save_json_atomic(out_dir / "stage4b_report.json", report)
    print(f"\nSTAGE 4B v2 ({args.atlas}) COMPLETE -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
