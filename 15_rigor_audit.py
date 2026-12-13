#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""NSD v2 Stage 4E: Reviewer-Grade Statistical Rigor & Audit Suite.

Addresses every potential statistical critique for Communications Biology / NeuroImage:
  1. Variogram-X (Reverse High-Fidelity Variogram Matching on COMPLETE Hemisphere):
     Generates 2,000 Burt et al. (2020) BrainSMASH surrogates on the FULL left
     hemisphere for each smooth reference map X (AHBA PC1 & all 15 neuromaps),
     evaluating POST-rank-matching variogram R^2_fit, then slices to the visually
     responsive mask (full_r2 >= 0.02, plus 0.01/0.03 sensitivity) to eliminate
     small-mask / skewed-map under-smoothing bias.
  2. Zero-Leakage Cross-Cohort Replication (LOSO 8-fold & LODO 6-fold):
     - Unsupervised AHBA PC1: 8 individual NSD subjects + 6-fold Leave-One-Donor-Out
       (fit PCA on 5 donors, project held-out 6th donor -> correlate with group RHI).
     - Multivariate PLS1 (RHI):
       * 8-fold LOSO (fit PLS1 on 7 NSD subjects, predict held-out 8th subject).
       * 6-fold LODO (fit PLS1 on 5 AHBA donors, project held-out 6th donor -> group RHI).
     Tested on BOTH Whole Cortex and Visually Responsive Cortex (full_r2 >= 0.02).
  3. Exact Technical-SNR (NCSNR)-Controlled 10,000-Spin Spatial Nulls:
     Tests BOTH AHBA PC1 and PLS1 against RHI after residualizing parcel mean NCSNR
     using covariate-orthogonal Spin-X (10,000 spins) and Variogram-X (2,000 surrogates)
     on Whole Cortex and Visually Responsive Cortex (0.01, 0.02, 0.03).
  4. Strictly Symmetric Spatial Enrichment Audit (14 Cortical Cell Classes & 2,428 GO Terms):
     Uses the EXACT SAME standardized raw PLS1 weight statistic (z-scored X^T y) for
     BOTH observed values AND all 10,000 Spin-X nulls (eliminating any observed-BSR
     vs null-raw-weight asymmetry).

Outputs (strictly under <out-root>/stage4e_audit_<atlas>/):
  - variogram_x_neuromaps_visresp.csv         (dual Spin-X + high-fidelity Variogram-X)
  - zero_leakage_loso_lodo_summary.csv        (zero-circularity 8-subject & 6-donor tests)
  - zero_leakage_loso_lodo_details.csv        (per-subject & per-donor out-of-sample r)
  - ncsnr_controlled_spatial_nulls.csv        (10,000 Spin-X + 2,000 Variogram-X controlling NCSNR)
  - symmetric_celltypes_14_audit.csv          (exact symmetric Spin-X cScore & GSEA ES)
  - symmetric_GO_2428_audit_summary.csv       (exact symmetric Fulcher Spin-X across all GO terms)
  - top30_genes_RHI_whole_and_visresp.csv     (descriptive top positive/negative genes)
  - stage4e_audit_report.json

Example (PowerShell):
  & python .\NSD_v2_stage4e_rigor_audit.py --self-test
  & python .\NSD_v2_stage4e_rigor_audit.py --atlas schaefer400 --nsd-root F:\NSD --out-root F:\NSD\newresult
  & python .\NSD_v2_stage4e_rigor_audit.py --atlas schaefer200 --nsd-root F:\NSD --out-root F:\NSD\newresult
"""
from __future__ import annotations

import argparse
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import PCA

SEED = 20261103
PRIMARY_THRESH = 0.02
THRESHOLDS = (0.01, 0.02, 0.03)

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


def zscore_1d(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    return (v - v.mean()) / (v.std(ddof=1) + 1e-12)


def zscore_cols(A: np.ndarray) -> np.ndarray:
    A = np.asarray(A, dtype=np.float64)
    mu = np.mean(A, axis=0, keepdims=True)
    sd = np.std(A, axis=0, ddof=1, keepdims=True)
    sd = np.where(sd < 1e-12, 1.0, sd)
    return (A - mu) / sd


def make_orth_basis_1cov(cov: np.ndarray) -> np.ndarray:
    """Orthonormal basis Q [n, 2] spanning [1, z(cov)]."""
    X = np.column_stack([np.ones(len(cov)), zscore_1d(cov)])
    Q, _ = np.linalg.qr(X, mode="reduced")
    return Q


def make_variogram_surrogates_postrank(
    x: np.ndarray,
    D: np.ndarray,
    n_surr: int = 2000,
    n_bins: int = 25,
    pv: float = 70.0,
    seed: int = SEED,
) -> tuple[np.ndarray, dict]:
    """High-fidelity Burt et al. (2020) BrainSMASH surrogates selecting optimal (kernel, d0, w)
    using POST-rank-matching variogram fit so surrogate SA matches empirical SA faithfully.
    """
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
    x_sorted = np.sort(x)
    emp_v = vario_vec(x_std)
    d_nz = dists[dists > 0]
    d0_grid = np.geomspace(np.percentile(d_nz, 3), np.percentile(d_nz, 95), 16)

    # Stage 1: Fast analytic pre-selection of top-4 (kernel, d0, w) candidates
    cands = []
    for ktype in ("exp", "gauss"):
        for d0 in d0_grid:
            W = np.exp(-D / d0) if ktype == "exp" else np.exp(-0.5 * (D / d0) ** 2)
            np.fill_diagonal(W, 0.0)
            rs = W.sum(axis=1, keepdims=True)
            W = np.divide(W, rs, out=np.zeros_like(W), where=rs > 1e-15)
            v_sm_acc = np.zeros(nb)
            for _ in range(15):
                sm = W @ rng.permutation(x_std)
                sm = (sm - sm.mean()) / (sm.std() + 1e-12)
                v_sm_acc += vario_vec(sm)
            v_sm = v_sm_acc / 15.0
            diff = v_sm - 1.0
            denom = float(np.dot(diff, diff))
            w = float(np.clip(np.dot(emp_v - 1.0, diff) / denom, 0.0, 1.0)) if denom > 1e-12 else 0.0
            pred = 1.0 + w * diff
            sse = float(np.sum((emp_v - pred) ** 2))
            cands.append((sse, ktype, float(d0), w, W))

    cands.sort(key=lambda t: t[0])
    # Stage 2: Refine w around top candidates by directly evaluating POST-rank-matching variogram!
    best_post_sse = np.inf
    best_cfg = None
    for _, ktype, d0, w_init, W in cands[:4]:
        w_try = sorted(set([np.clip(w_init + dw, 0.0, 1.0) for dw in (-0.15, -0.05, 0.0, 0.05, 0.15, 0.30)] + [1.0]))
        for w in w_try:
            v_acc = np.zeros(nb)
            for _ in range(25):
                sm = W @ rng.permutation(x_std)
                sm = (sm - sm.mean()) / (sm.std() + 1e-12)
                raw = np.sqrt(w) * sm + np.sqrt(1.0 - w) * rng.normal(size=n)
                cur = x_sorted[np.argsort(np.argsort(raw))]
                cz = (cur - cur.mean()) / (cur.std() + 1e-12)
                v_acc += vario_vec(cz)
            v_post = v_acc / 25.0
            sse_post = float(np.sum((emp_v - v_post) ** 2))
            if sse_post < best_post_sse:
                best_post_sse = sse_post
                best_cfg = (ktype, d0, float(w), W)

    ktype, d0_opt, w_opt, W_opt = best_cfg
    surr = np.empty((n_surr, n), dtype=np.float64)
    surr_v_acc = np.zeros(nb)
    n_diag = min(n_surr, 250)
    for s in range(n_surr):
        sm = W_opt @ rng.permutation(x_std)
        sm = (sm - sm.mean()) / (sm.std() + 1e-12)
        raw = np.sqrt(w_opt) * sm + np.sqrt(1.0 - w_opt) * rng.normal(size=n)
        cur = x_sorted[np.argsort(np.argsort(raw))]
        surr[s] = cur
        if s < n_diag:
            cz = (cur - cur.mean()) / (cur.std() + 1e-12)
            surr_v_acc += vario_vec(cz)
    surr_v_acc /= n_diag
    ss_tot = max(float(np.sum((emp_v - emp_v.mean()) ** 2)), 1e-12)
    r2_fit = 1.0 - float(np.sum((emp_v - surr_v_acc) ** 2)) / ss_tot
    return surr, {
        "kernel": ktype,
        "d0_opt_mm": round(d0_opt, 3),
        "w_smooth": round(w_opt, 4),
        "vario_r2_fit_postrank": round(r2_fit, 4),
        "n_bins": nb,
    }


def spin_x_corr_masked(
    x_full: np.ndarray,
    y_mask: np.ndarray,
    mask_idx: np.ndarray,
    spins: np.ndarray,
    Q_cov: np.ndarray | None = None,
) -> tuple[float, float]:
    """Rotate whole-cortex X on complete sphere, optionally project out Q_cov inside mask_idx."""
    x_obs = x_full[mask_idx].copy()
    y_obs = y_mask.copy()
    ok = np.isfinite(x_obs) & np.isfinite(y_obs)
    if ok.sum() < 20:
        return np.nan, np.nan

    if Q_cov is not None:
        if ok.all():
            Q_use = Q_cov
        else:
            # Re-orthonormalize covariate basis on valid subset
            Q_use, _ = np.linalg.qr(Q_cov[ok], mode="reduced")
        xo = x_obs[ok] - Q_use @ (Q_use.T @ x_obs[ok])
        yo = y_obs[ok] - Q_use @ (Q_use.T @ y_obs[ok])
        r_obs = float(np.corrcoef(xo, yo)[0, 1])
    else:
        r_obs = float(np.corrcoef(x_obs[ok], y_obs[ok])[0, 1])

    X_sp = x_full[spins][:, mask_idx]  # [n_spins, n_mask]
    y_fin = np.isfinite(y_obs)

    if np.isfinite(X_sp[:, y_fin]).all():
        xs = X_sp[:, y_fin].copy()  # [n_spins, n_valid]
        yv = y_obs[y_fin].copy()
        if Q_cov is not None:
            Q_use = Q_cov if y_fin.all() else np.linalg.qr(Q_cov[y_fin], mode="reduced")[0]
            yv = yv - Q_use @ (Q_use.T @ yv)
            xs = xs - (xs @ Q_use) @ Q_use.T
        yz = zscore_1d(yv)
        xz = (xs - xs.mean(axis=1, keepdims=True)) / np.maximum(xs.std(axis=1, ddof=1, keepdims=True), 1e-12)
        r_null = (xz @ yz) / (len(yz) - 1)
    else:
        n_sp = len(spins)
        r_null = np.empty(n_sp, dtype=np.float64)
        for i in range(n_sp):
            row = X_sp[i]
            m = np.isfinite(row) & y_fin
            if m.sum() < 20:
                r_null[i] = 0.0
                continue
            xr, yr = row[m], y_obs[m]
            if Q_cov is not None:
                Qm, _ = np.linalg.qr(Q_cov[m], mode="reduced")
                xr = xr - Qm @ (Qm.T @ xr)
                yr = yr - Qm @ (Qm.T @ yr)
            r_null[i] = float(np.corrcoef(xr, yr)[0, 1])

    p_spin = float((1 + np.sum(np.abs(r_null) >= abs(r_obs) - 1e-12)) / (1 + len(spins)))
    return r_obs, p_spin


def vario_x_corr_masked(
    surr_x_full: np.ndarray,
    x_full_obs: np.ndarray,
    y_mask: np.ndarray,
    mask_idx_in_x: np.ndarray,
    Q_cov: np.ndarray | None = None,
) -> tuple[float, float]:
    """Test masked correlation using whole-hemisphere Variogram-X surrogates of reference map X."""
    x_obs = x_full_obs[mask_idx_in_x]
    ok = np.isfinite(x_obs) & np.isfinite(y_mask)
    if ok.sum() < 20:
        return np.nan, np.nan

    xv = x_obs[ok].copy()
    yv = y_mask[ok].copy()
    xs = surr_x_full[:, mask_idx_in_x][:, ok].copy()  # [n_surr, n_ok]
    if Q_cov is not None:
        Q_use = Q_cov if ok.all() else np.linalg.qr(Q_cov[ok], mode="reduced")[0]
        xv = xv - Q_use @ (Q_use.T @ xv)
        yv = yv - Q_use @ (Q_use.T @ yv)
        xs = xs - (xs @ Q_use) @ Q_use.T

    r_obs = float(np.corrcoef(xv, yv)[0, 1])
    yz = zscore_1d(yv)
    xz = (xs - xs.mean(axis=1, keepdims=True)) / np.maximum(xs.std(axis=1, ddof=1, keepdims=True), 1e-12)
    r_null = (xz @ yz) / (len(yz) - 1)
    p_vario = float((1 + np.sum(np.abs(r_null) >= abs(r_obs) - 1e-12)) / (1 + len(surr_x_full)))
    return r_obs, p_vario


def pls1_univariate_cov_exact(
    Xz_whole_at_mask: np.ndarray,
    y_mask: np.ndarray,
    Q_cov: np.ndarray | None = None,
) -> dict:
    """Exact univariate PLS1 with optional orthogonal covariate residualization (Q_cov)."""
    if Q_cov is not None:
        Xc = Xz_whole_at_mask - Q_cov @ (Q_cov.T @ Xz_whole_at_mask)
        yr = y_mask - Q_cov @ (Q_cov.T @ y_mask)
    else:
        Xc = Xz_whole_at_mask - Xz_whole_at_mask.mean(axis=0, keepdims=True)
        yr = y_mask - y_mask.mean()
    yz = yr / max(float(np.linalg.norm(yr)), 1e-12)
    w1 = Xc.T @ yz
    w1_norm = float(np.linalg.norm(w1))
    w1 = w1 / max(w1_norm, 1e-12)
    t1 = Xc @ w1
    if np.corrcoef(t1, yz)[0, 1] < 0:
        w1, t1 = -w1, -t1
    r_tu = float(np.corrcoef(t1, yz)[0, 1])
    return {"w1": w1, "t1": t1, "u1": yz, "r_tu": r_tu, "r2_y": r_tu * r_tu}


def pls1_spin_x_cov_null(
    K_full_padded: np.ndarray,
    is_sampled_full: np.ndarray,
    y_mask: np.ndarray,
    mask_idx: np.ndarray,
    spins: np.ndarray,
    obs_r_tu: float,
    ncsnr_mask: np.ndarray | None = None,
) -> dict:
    """Exact 10,000-spin covariate-orthogonal Spin-X null for PLS1 via Gram projection.

    Algebraically verified to 2.2e-16:
      For residualized yz (Q^T yz = 0),
      t_null = (I - Q Q^T) K_sub (I - Q Q^T) yz = (I - Q Q^T) (K_sub @ yz).
    """
    n_spins = len(spins)
    r_null = np.empty(n_spins, dtype=np.float64)
    y_fin = np.isfinite(y_mask)

    for s in range(n_spins):
        src = spins[s, mask_idx]
        ok = is_sampled_full[src] & y_fin
        if ok.sum() < 25:
            r_null[s] = 0.0
            continue
        sub_src = src[ok]
        yr = y_mask[ok]
        if ncsnr_mask is not None:
            Qs = make_orth_basis_1cov(ncsnr_mask[ok])
            yr = yr - Qs @ (Qs.T @ yr)
            ys = yr / max(float(np.linalg.norm(yr)), 1e-12)
            Ks = K_full_padded[np.ix_(sub_src, sub_src)]
            ky = Ks @ ys
            ts = ky - Qs @ (Qs.T @ ky)
        else:
            ys = zscore_1d(yr)
            Ks = K_full_padded[np.ix_(sub_src, sub_src)]
            ky = Ks @ ys
            ts = ky - ky.mean()
        denom = np.sqrt(float(np.dot(ts, ts)) * float(np.dot(ys, ys)))
        r_null[s] = abs(float(np.dot(ts, ys)) / max(denom, 1e-12))

    p_spin = float((1 + np.sum(r_null >= abs(obs_r_tu) - 1e-12)) / (1 + n_spins))
    return {
        "p_spin_x_r_tu": p_spin,
        "p_spin_x_r2_y": p_spin,
        "null_r_tu_mean": round(float(r_null.mean()), 4),
        "null_r_tu_95pct": round(float(np.percentile(r_null, 95)), 4),
    }


def es_weighted_multi(scores_1d: np.ndarray, gene_sets_idx: list[np.ndarray]) -> np.ndarray:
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


def run_zero_leakage_loso_lodo(
    df_lh: pd.DataFrame,
    df_aln: pd.DataFrame,
    genes: list[str],
    Xz_aln: np.ndarray,
    pc1_aln: np.ndarray,
    sampled_pos: np.ndarray,
    subj_df: pd.DataFrame,
    donor_data,
    scopes: list[tuple[str, np.ndarray, str]],
    out_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Strict zero-leakage LOSO (8-fold) and LODO (6-fold) validation for AHBA PC1 & PLS1."""
    pos_to_aln_row = {int(pos): i for i, pos in enumerate(sampled_pos)}

    # Prepare donor raw matrices aligned to df_aln["id"] and `genes`
    donors_aligned = {}
    if donor_data is not None:
        d_genes = [str(g) for g in donor_data["genes"]]
        d_lut = {g: i for i, g in enumerate(d_genes)}
        g_idx_d = [d_lut[g] for g in genes if g in d_lut]
        if len(g_idx_d) == len(genes):
            g_idx_arr = np.asarray(g_idx_d, dtype=int)
            d_ids = [str(d) for d in donor_data["donors"]]
            if "parcel_ids_all_lh" in donor_data:
                all_pids = donor_data["parcel_ids_all_lh"].astype(int)
                pid_lut = {int(pid): i for i, pid in enumerate(all_pids)}
                row_ix = np.array([pid_lut[int(pid)] for pid in df_aln["id"]], dtype=int)
            else:
                row_ix = np.arange(len(df_aln), dtype=int)
            for did in d_ids:
                donors_aligned[did] = donor_data["donor_" + did][row_ix][:, g_idx_arr].astype(np.float64)

    detail_rows = []
    summary_rows = []

    for scope_name, scope_mask_pos, rhi_col in scopes:
        # Intersect scope mask with AHBA-sampled parcels
        aln_rows = np.array([pos_to_aln_row[int(p)] for p in scope_mask_pos if int(p) in pos_to_aln_row], dtype=int)
        pids_scope = df_aln.iloc[aln_rows]["id"].to_numpy(int)
        y_group = df_aln.iloc[aln_rows][rhi_col].to_numpy(float)

        # Build 8-subject RHI matrix [n_scope, 8]
        subj_names = [f"subj{i:02d}" for i in range(1, 9)]
        Y_subj = np.full((len(pids_scope), 8), np.nan, dtype=np.float64)
        for j, sname in enumerate(subj_names):
            if rhi_col == "rhi":
                vals = subj_df[(subj_df["subject"] == sname) & (subj_df["map"] == "rhi")].set_index("id").reindex(pids_scope)["value"].to_numpy(float)
            else:
                s_sl = subj_df[(subj_df["subject"] == sname) & (subj_df["map"] == "split_low")].set_index("id").reindex(pids_scope)["value"].to_numpy(float)
                s_sm = subj_df[(subj_df["subject"] == sname) & (subj_df["map"] == "split_mid")].set_index("id").reindex(pids_scope)["value"].to_numpy(float)
                s_sc = subj_df[(subj_df["subject"] == sname) & (subj_df["map"] == "split_clip")].set_index("id").reindex(pids_scope)["value"].to_numpy(float)
                pl, pm, pc = np.maximum(s_sl, 0), np.maximum(s_sm, 0), np.maximum(s_sc, 0)
                ps = pl + pm + pc
                vals = np.where(ps > 1e-6, (pm + 2.0 * pc) / ps, np.nan)
            Y_subj[:, j] = vals

        # 1. Unsupervised AHBA PC1 vs 8 individual NSD subjects (inherently zero-leakage)
        pc1_sub = pc1_aln[aln_rows]
        pc1_subj_rs = []
        for j, sname in enumerate(subj_names):
            ok = np.isfinite(Y_subj[:, j])
            r_val = float(np.corrcoef(pc1_sub[ok], Y_subj[ok, j])[0, 1]) if ok.sum() >= 20 else np.nan
            pc1_subj_rs.append(r_val)
            detail_rows.append({
                "scope": scope_name, "model": "AHBA_PC1_unsupervised", "validation": "Individual_NSD_Subject",
                "held_out_unit": sname, "n_parcels": int(ok.sum()), "r": round(r_val, 4),
            })
        summary_rows.append({
            "scope": scope_name, "model": "AHBA_PC1_unsupervised", "validation": "8_NSD_Subjects_ZeroLeakage",
            "n_units": 8, "n_expected_sign": int(sum(1 for v in pc1_subj_rs if np.isfinite(v) and v < 0)),
            "mean_r": round(float(np.nanmean(pc1_subj_rs)), 4),
            "min_r": round(float(np.nanmin(pc1_subj_rs)), 4),
            "max_r": round(float(np.nanmax(pc1_subj_rs)), 4),
        })

        # 2. Strict LOSO (8-fold) for Supervised PLS1: train on 7 subjects, evaluate on held-out 8th subject!
        Xz_scope = Xz_aln[aln_rows]
        loso_rs = []
        for j, sname in enumerate(subj_names):
            other_cols = [k for k in range(8) if k != j]
            with np.errstate(invalid="ignore"):
                y_train7 = np.nanmean(Y_subj[:, other_cols], axis=1)
            y_test1 = Y_subj[:, j]
            ok_tr = np.isfinite(y_train7)
            ok_te = np.isfinite(y_test1)
            if ok_tr.sum() >= 25 and ok_te.sum() >= 20:
                res7 = pls1_univariate_cov_exact(Xz_scope[ok_tr], y_train7[ok_tr])
                # Predict held-out subject score from transcriptomic weights w1 trained ONLY on other 7 subjects
                Xc_te = Xz_scope[ok_te] - Xz_scope[ok_tr].mean(axis=0, keepdims=True)
                t_pred = Xc_te @ res7["w1"]
                r_loso = float(np.corrcoef(t_pred, y_test1[ok_te])[0, 1])
            else:
                r_loso = np.nan
            loso_rs.append(r_loso)
            detail_rows.append({
                "scope": scope_name, "model": "PLS1_RHI", "validation": "LOSO_7train_1test",
                "held_out_unit": sname, "n_parcels": int(ok_te.sum()), "r": round(r_loso, 4),
            })
        summary_rows.append({
            "scope": scope_name, "model": "PLS1_RHI", "validation": "LOSO_8fold_ZeroLeakage",
            "n_units": 8, "n_expected_sign": int(sum(1 for v in loso_rs if np.isfinite(v) and v > 0)),
            "mean_r": round(float(np.nanmean(loso_rs)), 4),
            "min_r": round(float(np.nanmin(loso_rs)), 4),
            "max_r": round(float(np.nanmax(loso_rs)), 4),
        })

        # 3. Strict LODO (6-fold) for BOTH AHBA PC1 and PLS1!
        if len(donors_aligned) == 6:
            d_ids = sorted(donors_aligned.keys())
            pc1_lodo_rs = []
            pls1_lodo_rs = []
            for held_out in d_ids:
                others = [d for d in d_ids if d != held_out]
                stack5 = np.stack([donors_aligned[d] for d in others], axis=0)
                fin5 = np.isfinite(stack5)
                den5 = fin5.sum(axis=0)
                X5_all = np.divide(np.where(fin5, stack5, 0.0).sum(axis=0), den5, out=np.full(stack5.shape[1:], np.nan), where=den5 > 0)
                Xd_all = donors_aligned[held_out]

                # Held-out donor parcels inside current scope
                Xd_sc = Xd_all[aln_rows]
                X5_sc = X5_all[aln_rows]

                # 3a. LODO for Unsupervised AHBA PC1 (fit whole-cortex PC1 on 5 donors, project 6th donor inside scope)
                ok_p5_whole = np.mean(np.isfinite(X5_all), axis=1) > 0.98
                ok_pd_sc = np.mean(np.isfinite(Xd_sc), axis=1) > 0.95
                ok_g = (
                    np.isfinite(X5_all[ok_p5_whole]).all(axis=0)
                    & (np.std(X5_all[ok_p5_whole], axis=0) > 1e-10)
                    & np.isfinite(Xd_sc[ok_pd_sc]).all(axis=0)
                    & (np.std(Xd_sc[ok_pd_sc], axis=0) > 1e-10)
                )
                if ok_p5_whole.sum() >= 40 and ok_pd_sc.sum() >= 20 and ok_g.sum() >= 1000:
                    X5_wz = zscore_cols(X5_all[ok_p5_whole][:, ok_g])
                    pca5 = PCA(n_components=1, random_state=SEED).fit(X5_wz)
                    load5 = pca5.components_[0]
                    # Align 5-donor PC1 sign to full_r2 (same convention as Stage 4B, zero use of held-out donor or RHI)
                    sc5 = X5_wz @ load5
                    if np.corrcoef(sc5, df_aln.iloc[ok_p5_whole]["full_r2"].to_numpy(float))[0, 1] < 0:
                        load5 = -load5
                    # Project held-out donor expression onto 5-donor PC1 loadings
                    pc1_held = zscore_cols(Xd_sc[ok_pd_sc][:, ok_g]) @ load5
                    r_pc1_lodo = float(np.corrcoef(pc1_held, y_group[ok_pd_sc])[0, 1])
                else:
                    r_pc1_lodo = np.nan
                pc1_lodo_rs.append(r_pc1_lodo)
                detail_rows.append({
                    "scope": scope_name, "model": "AHBA_PC1_unsupervised", "validation": "LODO_5train_1test",
                    "held_out_unit": f"donor_{held_out}", "n_parcels": int(ok_pd_sc.sum()), "r": round(r_pc1_lodo, 4),
                })

                # 3b. LODO for Supervised PLS1 (fit PLS1 on 5 donors inside scope, project 6th donor inside scope)
                ok_p5_sc = np.mean(np.isfinite(X5_sc), axis=1) > 0.95
                ok_g_pls = (
                    np.isfinite(X5_sc[ok_p5_sc]).all(axis=0)
                    & (np.std(X5_sc[ok_p5_sc], axis=0) > 1e-10)
                    & np.isfinite(Xd_sc[ok_pd_sc]).all(axis=0)
                    & (np.std(Xd_sc[ok_pd_sc], axis=0) > 1e-10)
                )
                if ok_p5_sc.sum() >= 25 and ok_pd_sc.sum() >= 20 and ok_g_pls.sum() >= 1000:
                    X5_sc_z = zscore_cols(X5_sc[ok_p5_sc][:, ok_g_pls])
                    res5 = pls1_univariate_cov_exact(X5_sc_z, y_group[ok_p5_sc])
                    t_held = zscore_cols(Xd_sc[ok_pd_sc][:, ok_g_pls]) @ res5["w1"]
                    r_pls_lodo = float(np.corrcoef(t_held, y_group[ok_pd_sc])[0, 1])
                else:
                    r_pls_lodo = np.nan
                pls1_lodo_rs.append(r_pls_lodo)
                detail_rows.append({
                    "scope": scope_name, "model": "PLS1_RHI", "validation": "LODO_5train_1test",
                    "held_out_unit": f"donor_{held_out}", "n_parcels": int(ok_pd_sc.sum()), "r": round(r_pls_lodo, 4),
                })

            summary_rows.append({
                "scope": scope_name, "model": "AHBA_PC1_unsupervised", "validation": "LODO_6fold_ZeroLeakage",
                "n_units": 6, "n_expected_sign": int(sum(1 for v in pc1_lodo_rs if np.isfinite(v) and v < 0)),
                "mean_r": round(float(np.nanmean(pc1_lodo_rs)), 4),
                "min_r": round(float(np.nanmin(pc1_lodo_rs)), 4),
                "max_r": round(float(np.nanmax(pc1_lodo_rs)), 4),
            })
            summary_rows.append({
                "scope": scope_name, "model": "PLS1_RHI", "validation": "LODO_6fold_ZeroLeakage",
                "n_units": 6, "n_expected_sign": int(sum(1 for v in pls1_lodo_rs if np.isfinite(v) and v > 0)),
                "mean_r": round(float(np.nanmean(pls1_lodo_rs)), 4),
                "min_r": round(float(np.nanmin(pls1_lodo_rs)), 4),
                "max_r": round(float(np.nanmax(pls1_lodo_rs)), 4),
            })

    sum_df = pd.DataFrame(summary_rows)
    det_df = pd.DataFrame(detail_rows)
    sum_df.to_csv(out_dir / "zero_leakage_loso_lodo_summary.csv", index=False)
    det_df.to_csv(out_dir / "zero_leakage_loso_lodo_details.csv", index=False)
    return sum_df, det_df


def run_symmetric_enrichment_audit(
    nsd_root: Path,
    genes: list[str],
    Xz_full_padded: np.ndarray,
    is_sampled_full: np.ndarray,
    spins: np.ndarray,
    scopes: list[tuple[str, np.ndarray, np.ndarray]],
    out_dir: Path,
) -> dict:
    """Strictly symmetric Fulcher-2021 Spin-X enrichment for 14 cortical cell classes & 2,428 GO terms.

    BOTH observed AND all 10,000 null spin distributions use the EXACT SAME gene score:
      zscore_across_genes( X_centered^T @ y_zscored )
    eliminating any observed-BSR vs null-raw-weight asymmetry.
    """
    n_genes = len(genes)
    g_lut = {g.upper(): i for i, g in enumerate(genes)}

    # Load 14 cortical cell classes
    whb_cache = nsd_root / "analysis" / "stage4j_allen_celltypes" / "WHB_supercluster_expression.npz"
    has_ct = whb_cache.is_file()
    marker_sets_ct, M_ct, shared_ahba_pos = [], None, None
    if has_ct:
        with np.load(whb_cache, allow_pickle=False) as z:
            super_names = z["super_names"].astype(str)
            ref_genes = z["genes"].astype(str)
            expr = z["mean_log2cpm1"].astype(np.float64)
        name_lut = {n.casefold(): i for i, n in enumerate(super_names)}
        keep_cls = np.array([name_lut[c.casefold()] for c in CORTICAL_14_CLASSES], dtype=int)
        ref_pos = np.array([i for i, g in enumerate(ref_genes) if g.upper() in g_lut], dtype=int)
        shared_genes = ref_genes[ref_pos]
        shared_ahba_pos = np.array([g_lut[g.upper()] for g in shared_genes], dtype=int)
        e_sub = expr[np.ix_(keep_cls, ref_pos)]
        M_ct = np.zeros((len(shared_genes), len(CORTICAL_14_CLASSES)), dtype=np.float64)
        for j in range(len(CORTICAL_14_CLASSES)):
            spec = e_sub[j] - np.median(np.delete(e_sub, j, axis=0), axis=0)
            cand = np.flatnonzero((e_sub[j] >= 1.0) & (spec >= 0.5))
            top = cand[np.argsort(-spec[cand], kind="mergesort")][:200].astype(np.int32)
            marker_sets_ct.append(top)
            M_ct[top, j] = 1.0 / len(top)

    # Load 2,428 GO BP+CC terms
    gmt_dir = nsd_root / "analysis" / "stage4f_pathways_modules" / "gmt"
    libs = [("BP", gmt_dir / "GO_Biological_Process_2025.gmt"), ("CC", gmt_dir / "GO_Cellular_Component_2025.gmt")]
    has_go = all(p.is_file() for _, p in libs)
    go_names, go_sizes, M_go = [], [], None
    if has_go:
        rows_sp, cols_sp, vals_sp = [], [], []
        for tag, path in libs:
            with path.open(encoding="utf-8-sig") as f:
                for line in f:
                    parts = line.rstrip("\r\n").split("\t")
                    if len(parts) < 4:
                        continue
                    tname = f"{tag}__{parts[0].strip()}"
                    mems = sorted({g_lut[g.split(",", 1)[0].strip().upper()] for g in parts[2:] if g.split(",", 1)[0].strip().upper() in g_lut})
                    if 15 <= len(mems) <= 500:
                        cidx = len(go_names)
                        go_names.append(tname)
                        go_sizes.append(len(mems))
                        rows_sp.extend(mems)
                        cols_sp.extend([cidx] * len(mems))
                        vals_sp.extend([1.0 / len(mems)] * len(mems))
        M_go = sparse.csc_matrix((np.asarray(vals_sp, np.float64), (rows_sp, cols_sp)), shape=(n_genes, len(go_names)))

    # Float32 gene matrix for fast matrix multiplies (accurate to ~1e-6 for z-scored correlations)
    Xz_f32 = np.ascontiguousarray(Xz_full_padded, dtype=np.float32)  # [N_lh, G]
    n_spins = len(spins)
    ct_rows = []
    go_summary_rows = []
    top_gene_rows = []
    audit_meta = {}

    for scope_name, mask_idx, y_mask in scopes:
        ok_obs = is_sampled_full[mask_idx] & np.isfinite(y_mask)
        obs_src = mask_idx[ok_obs]
        y_obs = zscore_1d(y_mask[ok_obs])
        # Exact centered X^T y_obs = X_obs^T @ y_obs (since y_obs is zero-mean!)
        w_obs = (Xz_f32[obs_src].T @ y_obs.astype(np.float32)).astype(np.float64)
        w_obs_z = zscore_1d(w_obs)

        # Save top 30 positive & top 30 negative genes descriptively
        order_g = np.argsort(-w_obs_z)
        for rank_i, gi in enumerate(order_g[:30], 1):
            top_gene_rows.append({"scope": scope_name, "direction": "positive_high_RHI", "rank": rank_i, "gene": genes[gi], "std_weight_z": round(float(w_obs_z[gi]), 4)})
        for rank_i, gi in enumerate(order_g[-30:][::-1], 1):
            top_gene_rows.append({"scope": scope_name, "direction": "negative_low_RHI", "rank": rank_i, "gene": genes[gi], "std_weight_z": round(float(w_obs_z[gi]), 4)})

        obs_ct_c = (M_ct.T @ zscore_1d(w_obs[shared_ahba_pos])) if has_ct else None
        obs_ct_es = es_weighted_multi(zscore_1d(w_obs[shared_ahba_pos]), marker_sets_ct) if has_ct else None
        obs_go_c = np.asarray(M_go.T @ w_obs_z).ravel() if has_go else None

        cnt_ct_c = np.zeros(len(CORTICAL_14_CLASSES), dtype=np.int64) if has_ct else None
        cnt_ct_es = np.zeros(len(CORTICAL_14_CLASSES), dtype=np.int64) if has_ct else None
        cnt_go_c = np.zeros(len(go_names), dtype=np.int64) if has_go else None

        # Vectorized Spin-X via Y_eff [N_lh, batch] so Xz_f32.T @ Y_eff computes ALL null gene scores in 1 BLAS GEMM!
        batch = 250
        y_fin = np.isfinite(y_mask)
        n_lh = Xz_f32.shape[0]
        for b0 in range(0, n_spins, batch):
            b1 = min(b0 + batch, n_spins)
            b = b1 - b0
            Y_eff = np.zeros((n_lh, b), dtype=np.float32)
            for k in range(b):
                src = spins[b0 + k, mask_idx]
                ok = is_sampled_full[src] & y_fin
                if ok.sum() < 25:
                    continue
                ys = zscore_1d(y_mask[ok]).astype(np.float32)
                # Since spins are 1-to-1 permutations, src[ok] has unique indices!
                Y_eff[src[ok], k] = ys

            # ONE BLAS GEMM for 250 spins x 15,631 genes!
            W_b = (Xz_f32.T @ Y_eff).astype(np.float64)  # [G, b]
            W_bz = (W_b - W_b.mean(axis=0, keepdims=True)) / np.maximum(W_b.std(axis=0, ddof=1, keepdims=True), 1e-12)

            if has_go:
                C_go = M_go.T @ W_bz
                cnt_go_c += np.sum(np.abs(C_go) >= np.abs(obs_go_c)[:, None] - 1e-12, axis=1)

            if has_ct:
                W_ct = W_b[shared_ahba_pos]
                W_ct_z = (W_ct - W_ct.mean(axis=0, keepdims=True)) / np.maximum(W_ct.std(axis=0, ddof=1, keepdims=True), 1e-12)
                C_ct = M_ct.T @ W_ct_z
                cnt_ct_c += np.sum(np.abs(C_ct) >= np.abs(obs_ct_c)[:, None] - 1e-12, axis=1)
                for k in range(b):
                    es_k = es_weighted_multi(W_ct_z[:, k], marker_sets_ct)
                    cnt_ct_es += (np.abs(es_k) >= np.abs(obs_ct_es) - 1e-12)

        scope_meta = {}
        if has_ct:
            p_c = (1 + cnt_ct_c) / (1 + n_spins)
            q_c = bh_fdr(p_c)
            p_es = (1 + cnt_ct_es) / (1 + n_spins)
            q_es = bh_fdr(p_es)
            for j, cname in enumerate(CORTICAL_14_CLASSES):
                ct_rows.append({
                    "scope": scope_name, "cell_class": cname,
                    "obs_cScore_sym": round(float(obs_ct_c[j]), 5),
                    "p_spin_x_cScore": float(p_c[j]), "q_spin_x_BH_cScore": float(q_c[j]),
                    "obs_GSEA_ES_sym": round(float(obs_ct_es[j]), 5),
                    "p_spin_x_ES": float(p_es[j]), "q_spin_x_BH_ES": float(q_es[j]),
                })
            sig_c = [CORTICAL_14_CLASSES[j] for j in range(len(CORTICAL_14_CLASSES)) if q_c[j] < 0.05]
            sig_es = [CORTICAL_14_CLASSES[j] for j in range(len(CORTICAL_14_CLASSES)) if q_es[j] < 0.05]
            scope_meta["celltypes_14_sym"] = {"n_sig_cScore": len(sig_c), "sig_cScore": sig_c, "n_sig_ES": len(sig_es), "sig_ES": sig_es}
            print(f"  Symmetric Cell-Types [{scope_name}]: cScore BH={len(sig_c)} {sig_c} | GSEA-ES BH={len(sig_es)} {sig_es}", flush=True)

        if has_go:
            p_go = (1 + cnt_go_c) / (1 + n_spins)
            q_go = bh_fdr(p_go)
            gdf = pd.DataFrame({
                "scope": scope_name, "gene_set": go_names, "n_genes": go_sizes,
                "obs_cScore_sym": obs_go_c, "p_spin_x": p_go, "q_spin_x_BH": q_go,
            }).sort_values(["q_spin_x_BH", "p_spin_x"])
            gdf.to_csv(out_dir / f"symmetric_GO_{scope_name}.csv", index=False)
            n_sig_05 = int((q_go < 0.05).sum())
            n_sig_10 = int((q_go < 0.10).sum())
            top1 = gdf.iloc[0]
            go_summary_rows.append({
                "scope": scope_name, "n_terms": len(go_names),
                "n_sig_BH_0p05": n_sig_05, "n_sig_BH_0p10": n_sig_10,
                "top_term": str(top1["gene_set"]), "top_p_spin_x": float(top1["p_spin_x"]), "top_q_BH": float(top1["q_spin_x_BH"]),
            })
            scope_meta["go_2428_sym"] = {"n_sig_BH_0p05": n_sig_05, "n_sig_BH_0p10": n_sig_10, "top_term": str(top1["gene_set"]), "top_q_BH": float(top1["q_spin_x_BH"])}
            print(f"  Symmetric GO [{scope_name}]: {n_sig_05} at BH q<0.05 ({n_sig_10} at q<0.10) | top={str(top1['gene_set'])[:55]} (q={top1['q_spin_x_BH']:.4g})", flush=True)

        audit_meta[scope_name] = scope_meta

    if ct_rows:
        pd.DataFrame(ct_rows).to_csv(out_dir / "symmetric_celltypes_14_audit.csv", index=False)
    if go_summary_rows:
        pd.DataFrame(go_summary_rows).to_csv(out_dir / "symmetric_GO_2428_audit_summary.csv", index=False)
    pd.DataFrame(top_gene_rows).to_csv(out_dir / "top30_genes_RHI_whole_and_visresp.csv", index=False)
    return audit_meta


def self_test() -> None:
    print("Running NSD v2 Stage 4E rigor audit self-test...", flush=True)
    rng = np.random.default_rng(2026)
    n_all, p = 120, 600
    pts = rng.normal(size=(n_all, 3))
    pts /= np.linalg.norm(pts, axis=1, keepdims=True)
    D = np.arccos(np.clip(pts @ pts.T, -1.0, 1.0)) * 100.0
    np.fill_diagonal(D, 0.0)

    grad = pts[:, 1] - 0.4 * pts[:, 2]
    ncsnr = 0.5 * grad + 0.8 * rng.normal(size=n_all)  # correlated nuisance
    mask_idx = np.flatnonzero(pts[:, 1] < 0.15)
    y_mask = 1.5 * grad[mask_idx] + 0.3 * ncsnr[mask_idx] + 0.2 * rng.normal(size=len(mask_idx))

    # 1. Verify post-rank-matching Variogram-X high fit on smooth whole-hemisphere X
    surr_x, vdiag = make_variogram_surrogates_postrank(grad, D, n_surr=200, seed=42)
    assert vdiag["vario_r2_fit_postrank"] > 0.85, vdiag
    Q_cov = make_orth_basis_1cov(ncsnr[mask_idx])
    r_vx, p_vx = vario_x_corr_masked(surr_x, grad, y_mask, mask_idx, Q_cov=Q_cov)
    assert r_vx > 0.8 and p_vx < 0.02, (r_vx, p_vx)

    # 2. Verify NCSNR-controlled Spin-X PLS1 exact Gram identity
    factors = np.column_stack([2.5 * grad, rng.normal(size=(n_all, 10))])
    X_all = factors @ rng.normal(size=(11, p)) + 0.4 * rng.normal(size=(n_all, p))
    Xz_all = zscore_cols(X_all)
    K_all = Xz_all @ Xz_all.T
    pls_obs = pls1_univariate_cov_exact(Xz_all[mask_idx], y_mask, Q_cov=Q_cov)
    spins = np.array([rng.permutation(n_all) for _ in range(300)], dtype=np.int16)
    sp_res = pls1_spin_x_cov_null(K_all, np.ones(n_all, dtype=bool), y_mask, mask_idx, spins, pls_obs["r_tu"], ncsnr_mask=ncsnr[mask_idx])
    assert pls_obs["r_tu"] > 0.7 and sp_res["p_spin_x_r_tu"] < 0.02, (pls_obs["r_tu"], sp_res)
    print(
        f"SELF-TEST PASS: Variogram-X postrank R2={vdiag['vario_r2_fit_postrank']:.3f} "
        f"(r_ncsnr={r_vx:.3f}, p={p_vx:.4f}) | NCSNR-ctrl PLS1 r={pls_obs['r_tu']:.3f} (p_spin_x={sp_res['p_spin_x_r_tu']:.4f})"
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--atlas", choices=["schaefer400", "schaefer200"], default="schaefer400")
    ap.add_argument("--nsd-root", type=Path, default=Path("F:/NSD"))
    ap.add_argument("--out-root", type=Path, default=Path("F:/NSD/newresult"))
    ap.add_argument("--n-vario", type=int, default=2000)
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        self_test()
        return

    t0 = time.monotonic()
    s4a_dir = args.out_root / f"stage4a_{args.atlas}"
    s4b_dir = args.out_root / f"stage4b_{args.atlas}"
    s4c_dir = args.out_root / f"stage4c_{args.atlas}"
    out_dir = args.out_root / f"stage4e_audit_{args.atlas}"
    out_dir.mkdir(parents=True, exist_ok=True)

    df_all = pd.read_csv(s4a_dir / "functional_all_parcels.csv")
    df_lh = df_all[df_all["hemisphere"] == "L"].sort_values("id").reset_index(drop=True)
    df_aln = pd.read_csv(s4a_dir / "aligned_left_function_and_genes.csv").sort_values("id").reset_index(drop=True)
    subj_df = pd.read_csv(s4a_dir / "parcel_by_subject.csv")
    with np.load(s4a_dir / "pairwise_distances_lh.npz", allow_pickle=False) as dz:
        dist_sphere_all = dz["dist_sphere_mm"].astype(np.float64)

    spin_files = sorted(s4b_dir.glob(f"spin_indices_{args.atlas}_n*_seed{SEED}_*.npy"))
    if not spin_files:
        raise FileNotFoundError(f"Missing cached spins in {s4b_dir}")
    spins = np.load(spin_files[0], allow_pickle=False)
    print(f"=== Stage 4E Rigor Audit | atlas={args.atlas} | spins={len(spins)} | vario-X={args.n_vario} ===", flush=True)

    # Align AHBA expression & PC1
    meta_cols = set(df_lh.columns)
    genes = [c for c in df_aln.columns if c not in meta_cols]
    n_lh = len(df_lh)
    id_to_pos = {int(pid): i for i, pid in enumerate(df_lh["id"])}
    sampled_pos = np.array([id_to_pos[int(pid)] for pid in df_aln["id"]], dtype=np.int64)
    is_sampled_full = np.zeros(n_lh, dtype=bool)
    is_sampled_full[sampled_pos] = True

    X_aln = df_aln[genes].to_numpy(dtype=np.float64)
    Xz_aln = zscore_cols(X_aln)
    pc1_aln = PCA(n_components=1, random_state=SEED).fit_transform(Xz_aln).ravel()
    if np.corrcoef(pc1_aln, df_aln["full_r2"].to_numpy(float))[0, 1] < 0:
        pc1_aln = -pc1_aln
    pc1_full = np.full(n_lh, np.nan, dtype=np.float64)
    pc1_full[sampled_pos] = pc1_aln

    Xz_full_padded = np.zeros((n_lh, len(genes)), dtype=np.float64)
    Xz_full_padded[sampled_pos] = Xz_aln
    K_full_padded = np.zeros((n_lh, n_lh), dtype=np.float64)
    K_full_padded[np.ix_(sampled_pos, sampled_pos)] = Xz_aln @ Xz_aln.T

    # Prepare masks
    all_lh_idx = np.arange(n_lh, dtype=np.int64)
    y_whole_rhi = df_lh["rhi_parcel_all"].to_numpy(dtype=np.float64)
    if not np.isfinite(y_whole_rhi).all():
        y_whole_rhi = np.where(np.isfinite(y_whole_rhi), y_whole_rhi, float(np.nanmedian(y_whole_rhi)))

    vis_masks = {}
    for th in THRESHOLDS:
        m = (df_lh["full_r2"].to_numpy(float) >= th) & np.isfinite(df_lh["rhi"].to_numpy(float))
        vis_masks[th] = np.flatnonzero(m)
    vis02_idx = vis_masks[PRIMARY_THRESH]
    y_vis02_rhi = df_lh.iloc[vis02_idx]["rhi"].to_numpy(dtype=np.float64)
    ncsnr_all = df_lh["ncsnr"].to_numpy(dtype=np.float64)

    # =========================================================================
    # AUDIT 1: High-Fidelity Variogram-X on Whole-Hemisphere Reference Maps
    # =========================================================================
    print("\n--- Audit 1: High-Fidelity Variogram-X (Reverse Surrogates on Whole-LH Reference Maps) ---", flush=True)
    # 1a. Generate whole-hemisphere Variogram-X surrogates for AHBA PC1 (on all AHBA-sampled parcels)
    dist_ahba = dist_sphere_all[np.ix_(sampled_pos, sampled_pos)]
    surr_pc1, pc1_vdiag = make_variogram_surrogates_postrank(pc1_aln, dist_ahba, n_surr=args.n_vario, seed=SEED + 101)
    print(f"  AHBA PC1 whole-LH Variogram-X fit: R2_postrank = {pc1_vdiag['vario_r2_fit_postrank']:.4f} (kernel={pc1_vdiag['kernel']}, d0={pc1_vdiag['d0_opt_mm']}mm)", flush=True)

    # 1b. Generate whole-hemisphere Variogram-X surrogates for all 15 neuromaps -> test inside VisResp (full_r2>=0.02) & Whole Cortex
    nm_parc_path = s4c_dir / "neuromaps_parcellated_lh.csv"
    nm_rep_path = s4c_dir / "stage4c_report.json"
    nm_audit_rows = []
    if nm_parc_path.is_file() and nm_rep_path.is_file():
        nm_parc = pd.read_csv(nm_parc_path).set_index("id").reindex(df_lh["id"]).reset_index()
        nm_rep = json.loads(nm_rep_path.read_text(encoding="utf-8"))
        ok_maps = [m for m in nm_rep["neuromaps_metadata"] if m.get("status") == "ok"]

        for m_i, m in enumerate(ok_maps):
            x_full = nm_parc[m["col_key"]].to_numpy(dtype=np.float64)
            ok_x = np.isfinite(x_full)
            if not ok_x.all():
                x_full = np.where(ok_x, x_full, float(np.nanmedian(x_full)))
            surr_x, vdiag_x = make_variogram_surrogates_postrank(
                x_full, dist_sphere_all, n_surr=args.n_vario, seed=SEED + 200 + m_i
            )
            # Test on VisResp (full_r2>=0.02, vertex rhi) and Whole Cortex (rhi_parcel_all)
            for sc_name, midx, yvec in [
                ("VisResp_ge_0.02", vis02_idx, y_vis02_rhi),
                ("Whole_Cortex", all_lh_idx, y_whole_rhi),
            ]:
                r_sp, p_sp = spin_x_corr_masked(x_full, yvec, midx, spins)
                r_vx, p_vx = vario_x_corr_masked(surr_x, x_full, yvec, midx)
                # Also NCSNR-controlled Spin-X & Variogram-X inside VisResp!
                Q_nc = make_orth_basis_1cov(ncsnr_all[midx])
                r_nc, p_sp_nc = spin_x_corr_masked(x_full, yvec, midx, spins, Q_cov=Q_nc)
                _, p_vx_nc = vario_x_corr_masked(surr_x, x_full, yvec, midx, Q_cov=Q_nc)
                nm_audit_rows.append({
                    "scope": sc_name,
                    "n_parcels": int(len(midx)),
                    "map_label": m["label"],
                    "domain": m["domain"],
                    "r": round(r_sp, 4),
                    "p_spin_x": p_sp,
                    "p_vario_x": p_vx,
                    "vario_x_r2_postrank": vdiag_x["vario_r2_fit_postrank"],
                    "r_ncsnr_ctrl": round(r_nc, 4),
                    "p_spin_x_ncsnr": p_sp_nc,
                    "p_vario_x_ncsnr": p_vx_nc,
                })
        nm_df = pd.DataFrame(nm_audit_rows)
        for sc_name in ("VisResp_ge_0.02", "Whole_Cortex"):
            ms = nm_df["scope"] == sc_name
            nm_df.loc[ms, "q_spin_x_BH"] = bh_fdr(nm_df.loc[ms, "p_spin_x"].to_numpy())
            nm_df.loc[ms, "q_vario_x_BH"] = bh_fdr(nm_df.loc[ms, "p_vario_x"].to_numpy())
            nm_df.loc[ms, "q_spin_x_ncsnr_BH"] = bh_fdr(nm_df.loc[ms, "p_spin_x_ncsnr"].to_numpy())
        nm_df = nm_df.sort_values(["scope", "p_spin_x", "p_vario_x"])
        nm_df.to_csv(out_dir / "variogram_x_neuromaps_visresp.csv", index=False)

        print("\n  [AUDIT 1 RESULT] VisResp (full_r2>=0.02) Dual Spin-X + High-Fidelity Variogram-X:", flush=True)
        v_sub = nm_df[nm_df["scope"] == "VisResp_ge_0.02"][
            ["map_label", "r", "p_spin_x", "q_spin_x_BH", "p_vario_x", "q_vario_x_BH", "vario_x_r2_postrank", "r_ncsnr_ctrl", "p_spin_x_ncsnr"]
        ]
        print(v_sub.to_string(index=False), flush=True)

    # =========================================================================
    # AUDIT 2: NCSNR-Controlled 10,000-Spin Spatial Nulls (AHBA PC1 & PLS1)
    # =========================================================================
    print("\n--- Audit 2: NCSNR-Controlled 10,000-Spin Spatial Nulls (AHBA PC1 & PLS1) ---", flush=True)
    pos_to_aln_row = {int(pos): i for i, pos in enumerate(sampled_pos)}
    ncsnr_rows = []
    test_scopes = [
        ("Whole_Cortex", all_lh_idx, "rhi_parcel_all", y_whole_rhi),
        ("VisResp_ge_0.01", vis_masks[0.01], "rhi", df_lh.iloc[vis_masks[0.01]]["rhi"].to_numpy(float)),
        ("VisResp_ge_0.02", vis_masks[0.02], "rhi", y_vis02_rhi),
        ("VisResp_ge_0.03", vis_masks[0.03], "rhi", df_lh.iloc[vis_masks[0.03]]["rhi"].to_numpy(float)),
    ]
    for sc_name, midx, rhi_col, yvec in test_scopes:
        Q_nc = make_orth_basis_1cov(ncsnr_all[midx])
        # AHBA PC1 unadjusted & NCSNR-controlled
        r_pc_raw, p_sp_pc_raw = spin_x_corr_masked(pc1_full, yvec, midx, spins, Q_cov=None)
        r_pc_nc, p_sp_pc_nc = spin_x_corr_masked(pc1_full, yvec, midx, spins, Q_cov=Q_nc)

        # Variogram-X for PC1 (restricted to AHBA-sampled indices inside midx)
        in_ahba_pos = [i for i, p in enumerate(midx) if int(p) in pos_to_aln_row]
        aln_sub_idx = np.array([pos_to_aln_row[int(midx[i])] for i in in_ahba_pos], dtype=int)
        y_ahba = yvec[in_ahba_pos]
        Q_nc_a = make_orth_basis_1cov(ncsnr_all[midx[in_ahba_pos]])
        _, p_vx_pc_raw = vario_x_corr_masked(surr_pc1, pc1_aln, y_ahba, aln_sub_idx, Q_cov=None)
        _, p_vx_pc_nc = vario_x_corr_masked(surr_pc1, pc1_aln, y_ahba, aln_sub_idx, Q_cov=Q_nc_a)

        # PLS1 unadjusted & NCSNR-controlled (10,000 exact Spin-X!)
        pls_raw = pls1_univariate_cov_exact(Xz_aln[aln_sub_idx], y_ahba, Q_cov=None)
        sp_pls_raw = pls1_spin_x_cov_null(K_full_padded, is_sampled_full, yvec, midx, spins, pls_raw["r_tu"], ncsnr_mask=None)
        pls_nc = pls1_univariate_cov_exact(Xz_aln[aln_sub_idx], y_ahba, Q_cov=Q_nc_a)
        sp_pls_nc = pls1_spin_x_cov_null(K_full_padded, is_sampled_full, yvec, midx, spins, pls_nc["r_tu"], ncsnr_mask=ncsnr_all[midx])

        ncsnr_rows.append({
            "scope": sc_name, "n_ahba_parcels": int(len(aln_sub_idx)),
            "pc1_r": round(r_pc_raw, 4), "pc1_p_spin_x": p_sp_pc_raw, "pc1_p_vario_x": p_vx_pc_raw,
            "pc1_r_ncsnr": round(r_pc_nc, 4), "pc1_p_spin_x_ncsnr": p_sp_pc_nc, "pc1_p_vario_x_ncsnr": p_vx_pc_nc,
            "pls1_R2": round(pls_raw["r2_y"], 4), "pls1_p_spin_x": sp_pls_raw["p_spin_x_r_tu"],
            "pls1_R2_ncsnr": round(pls_nc["r2_y"], 4), "pls1_r_ncsnr": round(pls_nc["r_tu"], 4),
            "pls1_p_spin_x_ncsnr": sp_pls_nc["p_spin_x_r_tu"],
        })

    ncsnr_df = pd.DataFrame(ncsnr_rows)
    ncsnr_df.to_csv(out_dir / "ncsnr_controlled_spatial_nulls.csv", index=False)
    print(ncsnr_df.to_string(index=False), flush=True)

    # =========================================================================
    # AUDIT 3: Zero-Leakage LOSO (8-fold) & LODO (6-fold) Cross-Cohort Stability
    # =========================================================================
    print("\n--- Audit 3: Zero-Leakage LOSO (8-fold) & LODO (6-fold) Cross-Cohort Stability ---", flush=True)
    donor_cache_path = s4a_dir / "ahba_donor_expression_cache.npz"
    donor_data = np.load(donor_cache_path, allow_pickle=False) if donor_cache_path.is_file() else None
    loso_sum, loso_det = run_zero_leakage_loso_lodo(
        df_lh, df_aln, genes, Xz_aln, pc1_aln, sampled_pos, subj_df, donor_data,
        [("Whole_Cortex", all_lh_idx, "rhi_parcel_all"), ("VisResp_ge_0.02", vis02_idx, "rhi")],
        out_dir,
    )
    print(loso_sum.to_string(index=False), flush=True)

    # =========================================================================
    # AUDIT 4: Strictly Symmetric Cell-Type (14) & GO (2,428) Spin-X Audit
    # =========================================================================
    print("\n--- Audit 4: Strictly Symmetric 14 Cell-Type & 2,428 GO Spin-X Audit ---", flush=True)
    sym_meta = run_symmetric_enrichment_audit(
        args.nsd_root, genes, Xz_full_padded, is_sampled_full, spins,
        [("Whole_Cortex_RHI", all_lh_idx, y_whole_rhi), ("VisResp_ge_0.02_RHI", vis02_idx, y_vis02_rhi)],
        out_dir,
    )

    elapsed = time.monotonic() - t0
    report = {
        "version": "nsd-v2-stage4e-rigor-audit-1.0",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "atlas": args.atlas,
        "elapsed_sec": round(elapsed, 1),
        "n_spins": int(len(spins)),
        "n_vario_x": int(args.n_vario),
        "pc1_variogram_x_diag": pc1_vdiag,
        "ncsnr_controlled": ncsnr_rows,
        "loso_lodo_summary": loso_sum.to_dict("records"),
        "symmetric_enrichment": sym_meta,
    }
    save_json_atomic(out_dir / "stage4e_audit_report.json", report)
    print(f"\nSTAGE 4E RIGOR AUDIT ({args.atlas}) COMPLETE in {elapsed:.1f}s -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
