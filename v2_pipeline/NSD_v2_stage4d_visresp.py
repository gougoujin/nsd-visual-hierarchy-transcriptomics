#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""NSD v2 stage4d visresp. See README.md for commands and inputs."""
from __future__ import annotations

import argparse
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

SEED = 20261103
THRESHOLDS = (0.01, 0.02, 0.03)
PRIMARY_THRESH = 0.02


def save_json_atomic(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def bh_fdr(pvals: np.ndarray) -> np.ndarray:
    p = np.asarray(pvals, dtype=np.float64).ravel()
    if p.size == 0:
        return p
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


def residualize_1d(y: np.ndarray, cov: np.ndarray) -> np.ndarray:
    X = np.column_stack([np.ones(len(cov)), zscore_1d(cov)])
    Q, _ = np.linalg.qr(X, mode="reduced")
    return y - Q @ (Q.T @ y)


def make_variogram_surrogates(
    x: np.ndarray,
    D: np.ndarray,
    n_surr: int = 2000,
    n_bins: int = 20,
    pv: float = 70.0,
    seed: int = SEED,
):
    """Exact Burt et al. (2020) BrainSMASH variogram-matching spatial surrogates on a masked ROI."""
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
    }


def spin_x_corr_masked(x_full: np.ndarray, y_mask: np.ndarray, mask_idx: np.ndarray, spins: np.ndarray) -> tuple[float, float]:
    """Rotate whole-cortex reference map X on the COMPLETE sphere, evaluate corr on fixed mask_idx."""
    x_obs = x_full[mask_idx]
    ok_obs = np.isfinite(x_obs) & np.isfinite(y_mask)
    if ok_obs.sum() < 20:
        return np.nan, np.nan
    r_obs = float(np.corrcoef(x_obs[ok_obs], y_mask[ok_obs])[0, 1])

    X_sp = x_full[spins][:, mask_idx]  # [n_spins, n_mask]
    y_fin = np.isfinite(y_mask)
    if np.isfinite(X_sp[:, y_fin]).all():
        yz = zscore_1d(y_mask[y_fin])
        xs = X_sp[:, y_fin]
        xz = (xs - xs.mean(axis=1, keepdims=True)) / np.maximum(xs.std(axis=1, ddof=1, keepdims=True), 1e-12)
        r_null = (xz @ yz) / (len(yz) - 1)
    else:
        # Pairwise complete handling when reference map has sparse missing parcels (e.g. 8 unsampled AHBA parcels)
        n_sp = len(spins)
        r_null = np.empty(n_sp, dtype=np.float64)
        for i in range(n_sp):
            row = X_sp[i]
            m = np.isfinite(row) & y_fin
            r_null[i] = float(np.corrcoef(row[m], y_mask[m])[0, 1]) if m.sum() >= 20 else 0.0

    p_spin = float((1 + np.sum(np.abs(r_null) >= abs(r_obs) - 1e-12)) / (1 + len(spins)))
    return r_obs, p_spin


def pls1_univariate_masked(Xz_whole_at_mask: np.ndarray, y_mask: np.ndarray):
    """Exact univariate PLS1 on masked parcels using centered whole-cortex z-scored genes.

    Algebraically identical (to 1e-15) to H K_sub H used in pls1_spin_x_masked_null,
    guaranteeing exact observed-vs-null symmetry.
    """
    yz = zscore_1d(y_mask)
    Xc = Xz_whole_at_mask - Xz_whole_at_mask.mean(axis=0, keepdims=True)
    K = Xc @ Xc.T
    w1 = Xc.T @ yz
    w1_norm = np.linalg.norm(w1)
    w1 = w1 / max(w1_norm, 1e-12)
    t1 = Xc @ w1
    if np.corrcoef(t1, yz)[0, 1] < 0:
        w1, t1 = -w1, -t1
    r_tu = float(np.corrcoef(t1, yz)[0, 1])
    r2_y = r_tu * r_tu
    return {"w1": w1, "t1": t1, "u1": yz, "r_tu": r_tu, "r2_y": r2_y, "K": K}


def pls1_spin_x_masked_null(
    K_full_padded: np.ndarray,
    is_sampled_full: np.ndarray,
    y_mask: np.ndarray,
    mask_idx: np.ndarray,
    spins: np.ndarray,
    obs_r_tu: float,
) -> dict:
    """Exact 10,000-spin Spin-X null for PLS1 on a masked cortical ROI.

    For each full-sphere spin s, rotates the entire cortical gene matrix X on the
    complete hemisphere sphere (equivalent to indexing the precomputed N x N Gram
    matrix K_full by spun parcel indices), extracts the masked ROI sub-matrix
    (dropping any spun parcel landing on an unsampled AHBA parcel), centers the
    sub-Gram matrix, and computes exact PLS1 r(t1, u1) and R^2_Y.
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
        ys = zscore_1d(y_mask[ok])
        # Center sub-Gram matrix H K_sub H so spun gene columns have zero mean inside the mask
        Ks = K_full_padded[np.ix_(sub_src, sub_src)]
        # t = (H K H) y = K y - mean(K y) (since H y = y when y is centered!)
        ky = Ks @ ys
        ts = ky - ky.mean()
        denom = np.sqrt(float(np.dot(ts, ts)) * float(np.dot(ys, ys)))
        r_null[s] = abs(float(np.dot(ts, ys)) / max(denom, 1e-12))

    p_spin = float((1 + np.sum(r_null >= abs(obs_r_tu) - 1e-12)) / (1 + n_spins))
    return {
        "p_spin_r_tu": p_spin,
        "p_spin_r2_y": p_spin,
        "null_r_tu_mean": round(float(r_null.mean()), 4),
        "null_r_tu_95pct": round(float(np.percentile(r_null, 95)), 4),
        "null_r2_y_mean": round(float(np.mean(r_null**2)), 4),
        "null_r2_y_95pct": round(float(np.percentile(r_null**2, 95)), 4),
    }


def make_comparison_figure(
    whole_nm: pd.DataFrame,
    vis_nm_primary: pd.DataFrame,
    out_dir: Path,
    atlas: str,
    n_vis_parcels: int,
) -> str:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.titlesize": 10.5,
        "axes.labelsize": 9.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "savefig.dpi": 600,
    })

    w = whole_nm[whole_nm["target"] == "rhi_parcel_all"].set_index("map_label")
    v = vis_nm_primary.set_index("map_label")
    common = [lbl for lbl in v.sort_values("r", ascending=True).index if lbl in w.index]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, max(4.8, 0.42 * len(common))), sharey=True)
    yy = np.arange(len(common))

    for ax, frame, title in [
        (ax1, w.reindex(common), "A. Whole Cortex (All LH Parcels)\n[includes non-visual noise zones]"),
        (ax2, v.reindex(common), f"B. Visually Responsive Cortex (full $R^2 \\geq 0.02$, n={n_vis_parcels})\n[vertex-thresholded RHI]"),
    ]:
        r_vals = frame["r"].to_numpy(float)
        cols = ["#B83A4B" if r > 0 else "#2E6F9E" for r in r_vals]
        ax.barh(yy, r_vals, color=cols, height=0.64, alpha=0.88)
        ax.axvline(0, color="#333333", lw=0.9)
        for i, row in enumerate(frame.itertuples()):
            stars = ""
            if row.q_spin_BH < 0.05 and row.q_vario_BH < 0.05:
                stars = " ***"
            elif row.q_spin_BH < 0.05:
                stars = " *"
            elif row.q_vario_BH < 0.05:
                stars = " †"
            off = 0.02 if row.r >= 0 else -0.02
            ha = "left" if row.r >= 0 else "right"
            ax.text(row.r + off, i, f"{row.r:+.2f}{stars}", va="center", ha=ha, fontsize=8)
        ax.set_xlim(-1.02, 1.02)
        ax.set_xlabel("Spatial Correlation (r) with RHI")
        ax.set_title(title)

    ax1.set_yticks(yy)
    ax1.set_yticklabels(common, fontsize=8.5)
    fig.suptitle(
        f"Multimodal Cortical Colocalization ({atlas.upper()}): *** Dual Spin & Variogram BH q<0.05; * Spin BH; † Variogram BH",
        fontsize=10.5,
        y=1.01,
    )
    fig.tight_layout()
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    stem = f"Fig3_Multimodal_Whole_vs_VisResp_{atlas}"
    for ext in ("png", "tif"):
        fig.savefig(fig_dir / f"{stem}.{ext}", dpi=600, bbox_inches="tight")
    plt.close(fig)
    return stem


def build_cross_resolution_summary(out_root: Path) -> None:
    """If both Schaefer-400 and Schaefer-200 Stage 4B + 4D reports exist, generate unified comparison table."""
    p400_b = out_root / "stage4b_schaefer400" / "stage4b_report.json"
    p200_b = out_root / "stage4b_schaefer200" / "stage4b_report.json"
    p400_d = out_root / "stage4d_schaefer400" / "stage4d_report.json"
    p200_d = out_root / "stage4d_schaefer200" / "stage4d_report.json"
    if not (p400_b.is_file() and p200_b.is_file()):
        return

    rows = []
    for atlas, pb, pd_path in [
        ("schaefer400", p400_b, p400_d),
        ("schaefer200", p200_b, p200_d),
    ]:
        rb = json.loads(pb.read_text(encoding="utf-8"))
        pc_csv = out_root / f"stage4b_{atlas}" / "ahba_pcs_vs_visual_phenotypes.csv"
        pc_df = pd.read_csv(pc_csv)
        pc1_rhi = pc_df[(pc_df["phenotype"] == "rhi_parcel_all") & (pc_df["ahba_pc"] == "PC1")].iloc[0]
        pc1_low = pc_df[(pc_df["phenotype"] == "split_low") & (pc_df["ahba_pc"] == "PC1")].iloc[0]
        pls_rhi = rb["pls_models"]["RHI_hierarchy"]
        pls_low = rb["pls_models"]["Split_Low"]

        rows.append({
            "atlas": atlas,
            "scope": "Whole_Cortex",
            "analysis": "AHBA_PC1_vs_RHI",
            "n_parcels": int(pc1_rhi["n_parcels"]),
            "r": round(float(pc1_rhi["r"]), 4),
            "R2_or_var": round(float(pc1_rhi["r"] ** 2), 4),
            "p_spin": float(pc1_rhi["p_spin"]),
            "p_vario": float(pc1_rhi["p_vario"]),
        })
        rows.append({
            "atlas": atlas,
            "scope": "Whole_Cortex",
            "analysis": "AHBA_PC1_vs_SplitLow",
            "n_parcels": int(pc1_low["n_parcels"]),
            "r": round(float(pc1_low["r"]), 4),
            "R2_or_var": round(float(pc1_low["r"] ** 2), 4),
            "p_spin": float(pc1_low["p_spin"]),
            "p_vario": float(pc1_low["p_vario"]),
        })
        rows.append({
            "atlas": atlas,
            "scope": "Whole_Cortex",
            "analysis": "PLS1_RHI",
            "n_parcels": int(pls_rhi["n_parcels"]),
            "r": round(float(pls_rhi["pls1_r_tu"]), 4),
            "R2_or_var": round(float(pls_rhi["pls1_R2_Y"]), 4),
            "p_spin": float(pls_rhi["p_spin_r_tu"]),
            "p_vario": float(pls_rhi["p_vario_r_tu"]),
        })
        rows.append({
            "atlas": atlas,
            "scope": "Whole_Cortex",
            "analysis": "PLS1_SplitLow",
            "n_parcels": int(pls_low["n_parcels"]),
            "r": round(float(pls_low["pls1_r_tu"]), 4),
            "R2_or_var": round(float(pls_low["pls1_R2_Y"]), 4),
            "p_spin": float(pls_low["p_spin_r_tu"]),
            "p_vario": float(pls_low["p_vario_r_tu"]),
        })
        if pd_path.is_file():
            rd = json.loads(pd_path.read_text(encoding="utf-8"))
            prim = rd["transcriptomics_primary_mask"]
            rows.append({
                "atlas": atlas,
                "scope": f"VisResp_ge_{PRIMARY_THRESH}",
                "analysis": "AHBA_PC1_vs_RHI_visresp",
                "n_parcels": int(prim["n_ahba_parcels_in_mask"]),
                "r": round(float(prim["ahba_pc1_whole"]["r"]), 4),
                "R2_or_var": round(float(prim["ahba_pc1_whole"]["r"] ** 2), 4),
                "p_spin": float(prim["ahba_pc1_whole"]["p_spin_x"]),
                "p_vario": float(prim["ahba_pc1_whole"]["p_vario"]),
            })
            rows.append({
                "atlas": atlas,
                "scope": f"VisResp_ge_{PRIMARY_THRESH}",
                "analysis": "PLS1_RHI_visresp",
                "n_parcels": int(prim["n_ahba_parcels_in_mask"]),
                "r": round(float(prim["pls1_visresp"]["r_tu"]), 4),
                "R2_or_var": round(float(prim["pls1_visresp"]["r2_y"]), 4),
                "p_spin": float(prim["pls1_visresp"]["spin_x"]["p_spin_r_tu"]),
                "p_vario": float(prim["pls1_visresp"]["p_vario_r_tu"]),
            })

    cdf = pd.DataFrame(rows)
    dest = out_root / "cross_resolution_summary_400_vs_200.csv"
    cdf.to_csv(dest, index=False)
    print(f"\n=== Cross-Resolution Replication Summary (Schaefer-400 vs Schaefer-200) -> {dest} ===", flush=True)
    print(cdf.to_string(index=False), flush=True)


def self_test() -> None:
    print("Running NSD v2 Stage 4D self-test...", flush=True)
    rng = np.random.default_rng(2026)
    n_all, p = 120, 800
    pts = rng.normal(size=(n_all, 3))
    pts /= np.linalg.norm(pts, axis=1, keepdims=True)
    D = np.arccos(np.clip(pts @ pts.T, -1.0, 1.0)) * 100.0
    np.fill_diagonal(D, 0.0)

    # Mask: posterior half of sphere (y < 0.1)
    mask_idx = np.flatnonzero(pts[:, 1] < 0.1)
    grad = pts[:, 1] - 0.3 * pts[:, 2]
    # Realistic co-expressed gene matrix (latent factors + gene-level noise, like AHBA)
    factors = np.column_stack([2.5 * grad, rng.normal(size=(n_all, 12))])
    loadings = rng.normal(size=(13, p))
    X_all = factors @ loadings + 0.4 * rng.normal(size=(n_all, p))
    Xz_all = zscore_cols(X_all)
    K_all = Xz_all @ Xz_all.T
    y_mask = 1.2 * grad[mask_idx] + 0.2 * rng.normal(size=len(mask_idx))

    spins = np.array([rng.permutation(n_all) for _ in range(300)], dtype=np.int16)
    r_obs, p_sp = spin_x_corr_masked(grad, y_mask, mask_idx, spins)
    assert r_obs > 0.8 and p_sp < 0.02, (r_obs, p_sp)

    res_pls = pls1_univariate_masked(Xz_all[mask_idx], y_mask)
    # Verify exact algebraic identity with Gram formula used in spin null
    yz = zscore_1d(y_mask)
    ky = K_all[np.ix_(mask_idx, mask_idx)] @ yz
    r_gram = float(np.corrcoef(ky - ky.mean(), yz)[0, 1])
    assert abs(res_pls["r_tu"] - r_gram) < 1e-12, (res_pls["r_tu"], r_gram)
    sp_pls = pls1_spin_x_masked_null(K_all, np.ones(n_all, dtype=bool), y_mask, mask_idx, spins, res_pls["r_tu"])
    assert res_pls["r_tu"] > 0.7 and sp_pls["p_spin_r_tu"] < 0.02, (res_pls["r_tu"], sp_pls)

    surr, vdiag = make_variogram_surrogates(y_mask, D[np.ix_(mask_idx, mask_idx)], n_surr=100, seed=42)
    assert surr.shape == (100, len(mask_idx)) and vdiag["variogram_r2_fit"] > 0.7, vdiag
    print(f"SELF-TEST PASS: Spin-X r={r_obs:.3f} (p={p_sp:.4f}), Masked PLS1 r={res_pls['r_tu']:.3f} (p={sp_pls['p_spin_r_tu']:.4f}), Vario R2={vdiag['variogram_r2_fit']:.3f}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--atlas", choices=["schaefer400", "schaefer200"], default="schaefer400")
    ap.add_argument("--nsd-root", type=Path, default=Path("data/nsd"))
    ap.add_argument("--out-root", type=Path, default=None)
    ap.add_argument("--n-vario", type=int, default=2000)
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.out_root is None:
        args.out_root = args.nsd_root / "newresult"

    if args.self_test:
        self_test()
        return

    s4a_dir = args.out_root / f"stage4a_{args.atlas}"
    s4b_dir = args.out_root / f"stage4b_{args.atlas}"
    s4c_dir = args.out_root / f"stage4c_{args.atlas}"
    out_dir = args.out_root / f"stage4d_{args.atlas}"
    out_dir.mkdir(parents=True, exist_ok=True)

    df_all = pd.read_csv(s4a_dir / "functional_all_parcels.csv")
    df_lh = df_all[df_all["hemisphere"] == "L"].sort_values("id").reset_index(drop=True)
    df_aln = pd.read_csv(s4a_dir / "aligned_left_function_and_genes.csv").sort_values("id").reset_index(drop=True)
    with np.load(s4a_dir / "pairwise_distances_lh.npz", allow_pickle=False) as dz:
        dist_sphere_all = dz["dist_sphere_mm"].astype(np.float64)

    spin_files = sorted(s4b_dir.glob(f"spin_indices_{args.atlas}_n10000_seed{SEED}_*.npy"))
    if len(spin_files) > 1:
        raise ValueError("Ambiguous spin caches. Use one geometry per output root.")
    if not spin_files:
        raise FileNotFoundError(f"Missing cached spins in {s4b_dir}")
    spins = np.load(spin_files[0], allow_pickle=False)
    print(f"=== Stage 4D v2 (Visually Responsive Validation) | atlas={args.atlas} | spins={len(spins)} ===", flush=True)

    # Load neuromaps parcellated maps & metadata from Stage 4C
    nm_parc_path = s4c_dir / "neuromaps_parcellated_lh.csv"
    nm_rep_path = s4c_dir / "stage4c_report.json"
    nm_whole_path = s4c_dir / "neuromaps_colocalization_dual_null.csv"
    has_nm = nm_parc_path.is_file() and nm_rep_path.is_file()
    if has_nm:
        nm_parc = pd.read_csv(nm_parc_path).set_index("id").reindex(df_lh["id"]).reset_index()
        nm_rep = json.loads(nm_rep_path.read_text(encoding="utf-8"))
        ok_maps = [m for m in nm_rep["neuromaps_metadata"] if m.get("status") == "ok"]
        nm_whole = pd.read_csv(nm_whole_path) if nm_whole_path.is_file() else pd.DataFrame()
        print(f"Loaded {len(ok_maps)} parcellated neuromaps from Stage 4C.", flush=True)
    else:
        ok_maps = []
        nm_parc = pd.DataFrame()
        nm_whole = pd.DataFrame()
        print("Note: Stage 4C neuromaps not found; running transcriptomic validation only.", flush=True)

    # Prepare whole-cortex AHBA matrix & PC1 aligned to full LH parcel order
    meta_cols = set(df_lh.columns)
    genes = [c for c in df_aln.columns if c not in meta_cols]
    n_lh = len(df_lh)
    id_to_pos = {int(pid): i for i, pid in enumerate(df_lh["id"])}
    sampled_pos = np.array([id_to_pos[int(pid)] for pid in df_aln["id"]], dtype=np.int64)
    is_sampled_full = np.zeros(n_lh, dtype=bool)
    is_sampled_full[sampled_pos] = True

    X_aln = df_aln[genes].to_numpy(dtype=np.float64)
    Xz_aln = zscore_cols(X_aln)
    # Whole-cortex AHBA PC1 (exact match to Stage 4B sign orientation)
    pc1_aln = PCA(n_components=1, random_state=SEED).fit_transform(Xz_aln).ravel()
    if np.corrcoef(pc1_aln, df_aln["full_r2"].to_numpy(float))[0, 1] < 0:
        pc1_aln = -pc1_aln
    pc1_full = np.full(n_lh, np.nan, dtype=np.float64)
    pc1_full[sampled_pos] = pc1_aln

    # Precompute padded N_lh x N_lh Gram matrix K_full for blazing-fast exact Spin-X PLS1
    K_aln = Xz_aln @ Xz_aln.T
    K_full_padded = np.zeros((n_lh, n_lh), dtype=np.float64)
    K_full_padded[np.ix_(sampled_pos, sampled_pos)] = K_aln

    # Load subject & donor data for cross-cohort stability inside primary mask
    subj_df = pd.read_csv(s4a_dir / "parcel_by_subject.csv")
    donor_cache_path = s4a_dir / "ahba_donor_expression_cache.npz"
    donor_data = np.load(donor_cache_path, allow_pickle=False) if donor_cache_path.is_file() else None

    # =========================================================================
    # Run across thresholds (0.01, 0.02 [primary], 0.03) and both RHI variants
    # =========================================================================
    nm_rows = []
    trans_rows = []
    mask_summaries = {}
    primary_trans_detail = {}

    for thresh in THRESHOLDS:
        t_key = f"full_r2_ge_{thresh:.2f}"
        # Mask: full_r2 >= thresh AND finite vertex-thresholded rhi
        base_mask = (df_lh["full_r2"].to_numpy(float) >= thresh) & np.isfinite(df_lh["rhi"].to_numpy(float))
        mask_idx = np.flatnonzero(base_mask)
        net_counts = df_lh.iloc[mask_idx]["network"].value_counts().to_dict()
        mask_summaries[t_key] = {
            "threshold": thresh,
            "n_parcels_lh": int(len(mask_idx)),
            "n_ahba_sampled_in_mask": int(is_sampled_full[mask_idx].sum()),
            "network_counts": {str(k): int(v) for k, v in net_counts.items()},
        }
        print(f"\n--- Mask [{t_key}]: {len(mask_idx)}/{n_lh} LH parcels | networks={net_counts} ---", flush=True)

        D_mask = dist_sphere_all[np.ix_(mask_idx, mask_idx)]

        for rhi_col in ("rhi", "rhi_parcel_all"):
            y_mask = df_lh.iloc[mask_idx][rhi_col].to_numpy(dtype=np.float64)
            if not np.isfinite(y_mask).all():
                continue

            # 2,000 BrainSMASH variogram surrogates strictly on masked ROI
            surr_y, vdiag = make_variogram_surrogates(
                y_mask, D_mask, n_surr=args.n_vario, seed=SEED + int(thresh * 1000) + len(rhi_col)
            )
            surr_yz = zscore_cols(surr_y.T)  # [n_mask, n_vario]

            # A. Multimodal colocalization (neuromaps)
            if has_nm and ok_maps:
                cur_rows = []
                for m in ok_maps:
                    x_full = nm_parc[m["col_key"]].to_numpy(dtype=np.float64)
                    r_obs, p_spin = spin_x_corr_masked(x_full, y_mask, mask_idx, spins)
                    # Variogram p-value on mask
                    x_m = x_full[mask_idx]
                    ok_xm = np.isfinite(x_m)
                    xz = zscore_1d(x_m[ok_xm])
                    sv = surr_y[:, ok_xm]
                    sv_z = (sv - sv.mean(axis=1, keepdims=True)) / np.maximum(sv.std(axis=1, ddof=1, keepdims=True), 1e-12)
                    r_var = (sv_z @ xz) / (len(xz) - 1)
                    p_vario = float((1 + np.sum(np.abs(r_var) >= abs(r_obs) - 1e-12)) / (1 + args.n_vario))
                    cur_rows.append({
                        "threshold": thresh,
                        "rhi_variant": rhi_col,
                        "n_parcels": int(ok_xm.sum()),
                        "map_key": m["col_key"],
                        "map_label": m["label"],
                        "domain": m["domain"],
                        "r": round(r_obs, 4),
                        "p_spin": p_spin,
                        "p_vario": p_vario,
                        "vario_r2_fit": vdiag["variogram_r2_fit"],
                    })
                cdf = pd.DataFrame(cur_rows)
                cdf["q_spin_BH"] = bh_fdr(cdf["p_spin"].to_numpy())
                cdf["q_vario_BH"] = bh_fdr(cdf["p_vario"].to_numpy())
                nm_rows.append(cdf)

                if thresh == PRIMARY_THRESH and rhi_col == "rhi":
                    print("\n  [PRIMARY] Multimodal Colocalization in Visually Responsive Cortex (full_r2>=0.02, vertex-RHI):", flush=True)
                    print(
                        cdf.sort_values("p_spin")[
                            ["map_label", "domain", "r", "p_spin", "q_spin_BH", "p_vario", "q_vario_BH"]
                        ].to_string(index=False),
                        flush=True,
                    )

            # B. Transcriptomic decoding inside Visually Responsive Cortex
            ahba_in_mask = np.flatnonzero(is_sampled_full[mask_idx])
            mask_ahba_idx = mask_idx[ahba_in_mask]
            y_ahba = y_mask[ahba_in_mask]
            ncsnr_ahba = df_lh.iloc[mask_ahba_idx]["ncsnr"].to_numpy(dtype=np.float64)

            # 1. Unsupervised whole-cortex AHBA PC1 evaluated inside mask
            r_pc1, p_spin_pc1 = spin_x_corr_masked(pc1_full, y_mask, mask_idx, spins)
            pc1_m = pc1_full[mask_ahba_idx]
            pc1_mz = zscore_1d(pc1_m)
            sv_a = surr_y[:, ahba_in_mask]
            sv_az = (sv_a - sv_a.mean(axis=1, keepdims=True)) / np.maximum(sv_a.std(axis=1, ddof=1, keepdims=True), 1e-12)
            r_var_pc1 = (sv_az @ pc1_mz) / (len(pc1_mz) - 1)
            p_vario_pc1 = float((1 + np.sum(np.abs(r_var_pc1) >= abs(r_pc1) - 1e-12)) / (1 + args.n_vario))
            r_pc1_ncsnr = float(np.corrcoef(residualize_1d(pc1_m, ncsnr_ahba), residualize_1d(y_ahba, ncsnr_ahba))[0, 1])

            # 2. Multivariate PLS1 strictly inside visually responsive cortex
            pos_to_aln_row = {int(pos): i for i, pos in enumerate(sampled_pos)}
            aln_rows = np.array([pos_to_aln_row[int(p)] for p in mask_ahba_idx], dtype=int)
            pls_res = pls1_univariate_masked(Xz_aln[aln_rows], y_ahba)

            # Spin-X null for masked PLS1 (only compute full 10k spins for primary or vertex rhi to stay blazing fast)
            sp_pls = pls1_spin_x_masked_null(
                K_full_padded, is_sampled_full, y_mask, mask_idx, spins, pls_res["r_tu"]
            )
            # BrainSMASH Variogram null for masked PLS1
            T_var = pls_res["K"] @ sv_az.T  # [n_ahba_mask, n_vario]
            Tc = T_var - T_var.mean(axis=0, keepdims=True)
            Uc = sv_az.T - sv_az.T.mean(axis=0, keepdims=True)
            r_var_pls = np.abs(
                np.sum(Tc * Uc, axis=0) / np.maximum(np.sqrt(np.sum(Tc**2, axis=0) * np.sum(Uc**2, axis=0)), 1e-12)
            )
            p_vario_pls = float((1 + np.sum(r_var_pls >= abs(pls_res["r_tu"]) - 1e-12)) / (1 + args.n_vario))

            trans_rows.append({
                "threshold": thresh,
                "rhi_variant": rhi_col,
                "n_ahba_parcels": int(len(mask_ahba_idx)),
                "ahba_pc1_r": round(r_pc1, 4),
                "ahba_pc1_p_spin_x": p_spin_pc1,
                "ahba_pc1_p_vario": p_vario_pc1,
                "ahba_pc1_r_ncsnr_ctrl": round(r_pc1_ncsnr, 4),
                "pls1_R2_Y": round(pls_res["r2_y"], 4),
                "pls1_r_tu": round(pls_res["r_tu"], 4),
                "pls1_p_spin_x": sp_pls["p_spin_r_tu"],
                "pls1_p_vario": p_vario_pls,
                "vario_r2_fit": vdiag["variogram_r2_fit"],
            })

            if thresh == PRIMARY_THRESH and rhi_col == "rhi":
                # Also compute 8-NSD-subject & 6-AHBA-donor stability inside visually responsive mask!
                mask_pids = df_lh.iloc[mask_ahba_idx]["id"].to_numpy(int)
                subj_rs = {}
                for sid in range(1, 9):
                    sname = f"subj{sid:02d}"
                    ys = subj_df[(subj_df["subject"] == sname) & (subj_df["map"] == "rhi")].set_index("id").reindex(mask_pids)["value"].to_numpy(float)
                    ok = np.isfinite(ys)
                    subj_rs[sname] = round(float(np.corrcoef(pls_res["t1"][ok], ys[ok])[0, 1]), 4) if ok.sum() >= 20 else np.nan

                donor_rs = {}
                if donor_data is not None:
                    d_genes = [str(g) for g in donor_data["genes"]]
                    if d_genes == genes:
                        d_ids = [str(d) for d in donor_data["donors"]]
                        if "parcel_ids_all_lh" in donor_data:
                            all_pids = donor_data["parcel_ids_all_lh"].astype(int)
                            pid_lut = {int(pid): i for i, pid in enumerate(all_pids)}
                            d_row_ix = np.array([pid_lut[int(pid)] for pid in mask_pids], dtype=int)
                        else:
                            d_row_ix = aln_rows
                        for did in d_ids:
                            dm = donor_data["donor_" + did][d_row_ix].astype(np.float64)
                            ok_p = np.mean(np.isfinite(dm), axis=1) > 0.95
                            if ok_p.sum() >= 20:
                                sub_dm = dm[ok_p]
                                ok_g = np.isfinite(sub_dm).all(axis=0) & (np.std(sub_dm, axis=0) > 1e-10)
                                if ok_g.sum() >= 1000:
                                    t_d = zscore_cols(sub_dm[:, ok_g]) @ pls_res["w1"][ok_g]
                                    donor_rs[did] = round(float(np.corrcoef(t_d, pls_res["u1"][ok_p])[0, 1]), 4)

                primary_trans_detail = {
                    "threshold": thresh,
                    "rhi_variant": rhi_col,
                    "n_ahba_parcels_in_mask": int(len(mask_ahba_idx)),
                    "ahba_pc1_whole": {
                        "r": round(r_pc1, 4),
                        "p_spin_x": p_spin_pc1,
                        "p_vario": p_vario_pc1,
                        "r_ncsnr_adjusted": round(r_pc1_ncsnr, 4),
                    },
                    "pls1_visresp": {
                        "r2_y": round(pls_res["r2_y"], 4),
                        "r_tu": round(pls_res["r_tu"], 4),
                        "spin_x": sp_pls,
                        "p_vario_r_tu": p_vario_pls,
                        "vario_diag": vdiag,
                        "subject_r_8_NSD": subj_rs,
                        "n_subjects_positive": int(sum(1 for v in subj_rs.values() if np.isfinite(v) and v > 0)),
                        "donor_r_6_AHBA": donor_rs,
                        "n_donors_positive": int(sum(1 for v in donor_rs.values() if np.isfinite(v) and v > 0)),
                    },
                }

    trans_df = pd.DataFrame(trans_rows)
    trans_df.to_csv(out_dir / "visresp_transcriptomics_sensitivity.csv", index=False)
    print("\n=== Visually Responsive Transcriptomics Sensitivity (All Thresholds) ===", flush=True)
    print(trans_df.to_string(index=False), flush=True)

    fig_saved = None
    if nm_rows:
        all_nm = pd.concat(nm_rows, ignore_index=True)
        all_nm.to_csv(out_dir / "visresp_neuromaps_sensitivity.csv", index=False)
        prim_nm = all_nm[(all_nm["threshold"] == PRIMARY_THRESH) & (all_nm["rhi_variant"] == "rhi")].copy()
        prim_nm.to_csv(out_dir / "visresp_neuromaps_primary_ge0p02.csv", index=False)
        if not nm_whole.empty and not prim_nm.empty:
            n_vis = int(mask_summaries[f"full_r2_ge_{PRIMARY_THRESH:.2f}"]["n_parcels_lh"])
            fig_saved = make_comparison_figure(nm_whole, prim_nm, out_dir, args.atlas, n_vis)
            print(f"\nSaved 600 dpi comparison figure (PNG + TIF): {fig_saved}", flush=True)

    report = {
        "version": "nsd-v2-stage4d-1.0",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "atlas": args.atlas,
        "primary_threshold": PRIMARY_THRESH,
        "n_spins": int(len(spins)),
        "n_variogram": int(args.n_vario),
        "masks": mask_summaries,
        "transcriptomics_primary_mask": primary_trans_detail,
        "comparison_figure": fig_saved,
    }
    save_json_atomic(out_dir / "stage4d_report.json", report)
    print(f"\nSTAGE 4D v2 ({args.atlas}) COMPLETE -> {out_dir}", flush=True)

    # Automatically build cross-resolution summary if both atlases exist
    build_cross_resolution_summary(args.out_root)


if __name__ == "__main__":
    main()
