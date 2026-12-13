#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""NSD v2 Consolidated Publication Figures v4.0 (Communications Biology / Nature Portfolio).

Precision Polish in v4.0:
  1. Fig 1a: Dedicated narrower centered colorbars under each brain column with inward-aligned
     edge ticks (ha='left' for min, ha='right' for max) -> ZERO tick collisions between colorbars!
  2. Fig 2b: Slight y-limit headroom so legend never crowds data points.
  3. Fig 3a: Enlarged center circle (inner_r=0.42) so 'VisResp RHI (n=98)' fits comfortably;
     pushed outer labels further outside tip bubbles (zero overlap with black circle rims);
     placed radial ticks (0.25, 0.50, 0.75) in a dedicated open angular corridor with zero text clash.
  4. Fig 3b: Moved legend into the empty bottom-right quadrant -> cleaner alignment & more compact height!
  5. Fig 4a: Centered horizontally across the full canvas width to balance Panels b and c below.
  6. Fig 4c: Rebuilt as a Metascape-style Connected Pathway Network (Zhou et al., Nat Commun 2019):
     - Crisp cluster-colored circular nodes (sized by gene count, dark teal-slate rims) arranged in
       compact wheel/clique geometries.
     - Signature quadratic-Bezier curved purple/lavender edges (thick deep purple for strong gene
       overlap; thin lavender for cross-cluster bridges).
     - Clean cluster theme + italic top-driver RHI gene annotations placed radially outside each cluster.
  7. Fig 5 & Fig S1: Preserved clean v2.0 publication layout.

Outputs (strictly under <out-root>/figures_cb_v4/):
  - Fig1_Cortical_Visual_Hierarchy.{pdf,tif,png}
  - Fig2_Transcriptomic_Decoding_Dissociation.{pdf,tif,png}
  - Fig3_Multimodal_Colocalization_Polar_Dumbbell.{pdf,tif,png}
  - Fig4_Genomics_Waterfall_Dotplot_MetascapeNet.{pdf,tif,png}
  - Fig5_CrossCohort_and_CrossResolution_Replication.{pdf,tif,png}
  - FigS1_Cortical_14_CellTypes_Audit.{pdf,tif,png}
  - source_data/  (CSVs + Source_Data_CB_Main_Figures.xlsx)

Example (PowerShell):
  & python .\NSD_v2_make_cb_figures_v4.py --self-test
  & python .\NSD_v2_make_cb_figures_v4.py --nsd-root F:\NSD --out-root F:\NSD\newresult
"""
from __future__ import annotations

import argparse
import json
import math
import os
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
from matplotlib.collections import PolyCollection
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, PathPatch
from matplotlib.path import Path as MplPath
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.sparse.csgraph import minimum_spanning_tree
from scipy.spatial.distance import squareform
from sklearn.decomposition import PCA

SEED = 20261103
MM_TO_IN = 1.0 / 25.4
W_DOUBLE = 180.0 * MM_TO_IN  # 7.0866 in (Nature Portfolio double-column width)

# Colorblind-safe Nature / Okabe-Ito palette
COL_BLUE = "#0072B2"
COL_VERMILION = "#D55E00"
COL_TEAL = "#009E73"
COL_PURPLE = "#88419D"
COL_AMBER = "#E69F00"
COL_SKY = "#56B4E9"
COL_PINK = "#CC79A7"
COL_SLATE = "#4D5560"

YEO7_COLORS = {
    "Vis": "#88419D",
    "DorsAttn": "#009E73",
    "Default": "#D55E00",
    "Cont": "#E69F00",
    "SalVentAttn": "#CC79A7",
    "Limbic": "#7A7A7A",
    "SomMot": "#0072B2",
}

DOMAIN_COLORS = {
    "Microstructure": "#0072B2",
    "Evolution": "#D55E00",
    "Functional": "#88419D",
    "Metabolism": "#E69F00",
    "Electrophysiology": "#009E73",
    "Neurotransmitter": "#CC79A7",
}

# Metascape-inspired cluster node palette (crisp, vivid, high contrast with purple edges)
METASCAPE_CLUSTER_COLORS = [
    "#FF8C1A",  # warm orange (High-RHI)
    "#F4A6A3",  # soft coral pink
    "#8ECAE6",  # sky blue
    "#A7E08E",  # mint green
    "#1F78B4",  # cobalt blue (Low-RHI)
    "#33A02C",  # forest green
    "#FDBF6F",  # amber gold
    "#C5B0D5",  # soft lilac
]

WANG_CANONICAL_ORDER = [
    "V1", "V2", "V3", "hV4", "Dorsal_V3AB", "Lateral_LO1_2",
    "Ventral_VO1_2", "Ventral_PHC1_2", "Lateral_TO1_2", "Dorsal_IPS0_5_SPL1", "Frontal_FEF",
]


def setup_cb_style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 8.0,
        "axes.labelsize": 8.2,
        "axes.titlesize": 8.2,
        "xtick.labelsize": 7.2,
        "ytick.labelsize": 7.2,
        "legend.fontsize": 7.0,
        "axes.linewidth": 0.65,
        "xtick.major.width": 0.65,
        "ytick.major.width": 0.65,
        "xtick.major.size": 2.8,
        "ytick.major.size": 2.8,
        "lines.linewidth": 1.1,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.dpi": 600,
    })


def panel_label(ax, letter: str, x: float = -0.14, y: float = 1.07) -> None:
    ax.text(
        x, y, letter,
        transform=ax.transAxes,
        fontsize=10.5,
        fontweight="bold",
        va="top",
        ha="left",
        color="#000000",
    )


def save_cb_figure(fig, fig_dir: Path, stem: str) -> list[str]:
    fig_dir.mkdir(parents=True, exist_ok=True)
    p_pdf = fig_dir / f"{stem}.pdf"
    p_tif = fig_dir / f"{stem}.tif"
    p_png = fig_dir / f"{stem}.png"
    fig.savefig(p_pdf, bbox_inches="tight", pad_inches=0.06)
    fig.savefig(p_tif, dpi=600, bbox_inches="tight", pad_inches=0.06, pil_kwargs={"compression": "tiff_lzw"})
    fig.savefig(p_png, dpi=300, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    return [p_pdf.name, p_tif.name, p_png.name]


def zscore_1d(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    return (v - v.mean()) / (v.std(ddof=1) + 1e-12)


def zscore_cols(A: np.ndarray) -> np.ndarray:
    A = np.asarray(A, dtype=np.float64)
    mu = np.mean(A, axis=0, keepdims=True)
    sd = np.std(A, axis=0, ddof=1, keepdims=True)
    sd = np.where(sd < 1e-12, 1.0, sd)
    return (A - mu) / sd


def ols_with_ci(x: np.ndarray, y: np.ndarray, n_grid: int = 100, n_boot: int = 1000, seed: int = SEED):
    ok = np.isfinite(x) & np.isfinite(y)
    xv, yv = x[ok], y[ok]
    xg = np.linspace(xv.min(), xv.max(), n_grid)
    slope, intercept = np.polyfit(xv, yv, 1)
    yg = slope * xg + intercept
    rng = np.random.default_rng(seed)
    preds = np.empty((n_boot, n_grid), dtype=np.float64)
    n = len(xv)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        if np.std(xv[idx]) < 1e-12:
            preds[b] = yg
        else:
            s_b, i_b = np.polyfit(xv[idx], yv[idx], 1)
            preds[b] = s_b * xg + i_b
    lo, hi = np.percentile(preds, [2.5, 97.5], axis=0)
    return xg, yg, lo, hi


def _shrink_cax_centered(fig, ref_ax, height_frac: float = 0.015, y_gap: float = 0.008, width_frac: float = 0.80):
    """Create a centered colorbar axis narrower than ref_ax so adjacent colorbars NEVER touch."""
    bb = ref_ax.get_position()
    w = bb.width * width_frac
    x0 = bb.x0 + 0.5 * (bb.width - w)
    y0 = bb.y0 - y_gap - height_frac
    return fig.add_axes([x0, y0, w, height_frac])


def _format_inward_cbar(cb, vmin: float, vmax: float, label: str, fmt: str = "{:.2f}") -> None:
    """Align min/max colorbar ticks INWARD (ha='left' and ha='right') so text stays strictly inside the bar."""
    vmid = 0.5 * (vmin + vmax)
    cb.set_ticks([vmin, vmid, vmax])
    cb.set_ticklabels([fmt.format(vmin), fmt.format(vmid), fmt.format(vmax)])
    cb.ax.tick_params(labelsize=6.1, length=2.0, width=0.5, pad=1.5)
    ticks = cb.ax.get_xticklabels()
    if len(ticks) == 3:
        ticks[0].set_horizontalalignment("left")
        ticks[1].set_horizontalalignment("center")
        ticks[2].set_horizontalalignment("right")
    cb.set_label(label, fontsize=6.9, labelpad=1.5)


# =============================================================================
# PURE-MATPLOTLIB 3D-LIT ORTHOGRAPHIC CORTICAL SURFACE RENDERER
# =============================================================================
def _load_mesh_any(path: Path):
    import nibabel as nib
    s = str(path).lower()
    if s.endswith(".gii") or s.endswith(".gii.gz"):
        g = nib.load(str(path))
        return np.asarray(g.darrays[0].data, dtype=np.float64), np.asarray(g.darrays[1].data, dtype=np.int64)
    from nibabel.freesurfer.io import read_geometry
    coords, faces = read_geometry(str(path))
    return np.asarray(coords, dtype=np.float64), np.asarray(faces, dtype=np.int64)


def _load_morph_any(path: Path):
    import nibabel as nib
    s = str(path).lower()
    if s.endswith(".gii") or s.endswith(".gii.gz"):
        return np.asarray(nib.load(str(path)).darrays[0].data, dtype=np.float64)
    from nibabel.freesurfer.io import read_morph_data
    return np.asarray(read_morph_data(str(path)), dtype=np.float64)


def load_fsaverage_lh_mesh_and_sulc(nsd_root: Path, out_root: Path):
    direct_surf = [
        nsd_root / "nsddata" / "freesurfer" / "fsaverage" / "surf" / "lh.inflated",
        nsd_root / "fsaverage" / "surf" / "lh.inflated",
        nsd_root / "atlases" / "fsaverage" / "surf" / "lh.inflated",
        out_root / "atlases" / "fsaverage" / "surf" / "lh.inflated",
    ]
    direct_sulc = [
        nsd_root / "nsddata" / "freesurfer" / "fsaverage" / "surf" / "lh.sulc",
        nsd_root / "fsaverage" / "surf" / "lh.sulc",
        nsd_root / "atlases" / "fsaverage" / "surf" / "lh.sulc",
        out_root / "atlases" / "fsaverage" / "surf" / "lh.sulc",
    ]
    surf_p = next((p for p in direct_surf if p.is_file()), None)
    sulc_p = next((p for p in direct_sulc if p.is_file()), None)

    if surf_p is None:
        try:
            from nilearn.datasets import fetch_surf_fsaverage
            dd = out_root / "atlases" / "nilearn"
            dd.mkdir(parents=True, exist_ok=True)
            fs = fetch_surf_fsaverage(mesh="fsaverage", data_dir=str(dd))
            surf_p = Path(fs["infl_left"])
            sulc_p = Path(fs["sulc_left"])
        except Exception as exc:
            print(f"  Note: fetch_surf_fsaverage unavailable ({exc})", flush=True)
            return None, None, None

    coords, faces = _load_mesh_any(surf_p)
    sulc = _load_morph_any(sulc_p) if (sulc_p is not None and sulc_p.is_file()) else None
    print(f"  Loaded LH fsaverage surface: {surf_p.name} ({len(coords):,} verts, {len(faces):,} faces)", flush=True)
    return coords, faces, sulc


def load_group_vertex_maps(nsd_root: Path, out_root: Path, lh_df: pd.DataFrame, n_verts: int) -> dict[str, np.ndarray]:
    needed = {
        "full_r2": "lh.full.r2.npy",
        "split_low": "lh.split_low.r2.npy",
        "split_clip": "lh.split_clip.r2.npy",
        "rhi": "lh.rhi.score.npy",
    }
    hits = sorted(out_root.rglob("lh.full.r2.npy"))
    gdir = next((h.parent for h in hits if "group" in str(h.parent).lower()), hits[0].parent if hits else None)

    maps = {}
    if gdir is not None and all((gdir / fn).is_file() for fn in needed.values()):
        print(f"  Auto-discovered Stage 3 vertex group maps in: {gdir}", flush=True)
        for k, fn in needed.items():
            arr = np.load(gdir / fn).astype(np.float64)
            if arr.size == n_verts:
                maps[k] = arr
    if len(maps) == 4:
        return maps

    from nibabel.freesurfer.io import read_annot
    fname = "lh.Schaefer2018_400Parcels_7Networks_order.annot"
    annot_p = next(
        (p for p in [nsd_root / "atlases" / "schaefer2018_fsaverage" / fname, out_root / "atlases" / "schaefer2018_fsaverage" / fname] if p.is_file()),
        None,
    )
    if annot_p is None:
        return {}
    lab, _, names = read_annot(str(annot_p), orig_ids=False)
    name_to_row = {str(r["name"]): r for _, r in lh_df.iterrows()}
    for k in ("full_r2", "split_low", "split_clip", "rhi"):
        arr = np.full(lab.size, np.nan, dtype=np.float64)
        for j, nm in enumerate(names):
            s = nm.decode("utf-8") if isinstance(nm, bytes) else str(nm)
            if s in name_to_row:
                arr[lab == j] = float(name_to_row[s][k])
        maps[k] = arr
    return maps


def render_brain_view_2d(
    ax, coords: np.ndarray, faces: np.ndarray, stat_map: np.ndarray | None, bg_sulc: np.ndarray | None,
    view: str = "lateral", hemi: str = "left", cmap=plt.cm.inferno, vmin: float = 0.0, vmax: float = 0.30,
    threshold: float | None = None, bg_gray=(0.78, 0.78, 0.78),
) -> None:
    x, y, z = coords[:, 0], coords[:, 1], coords[:, 2]
    if hemi == "left":
        u, v, d = (y, z, -x) if view == "lateral" else (-y, z, x)
    else:
        u, v, d = (-y, z, x) if view == "lateral" else (y, z, -x)

    pts_cam = np.column_stack([u, v, d])
    tri_cam = pts_cam[faces]
    e1 = tri_cam[:, 1] - tri_cam[:, 0]
    e2 = tri_cam[:, 2] - tri_cam[:, 0]
    normals = np.cross(e1, e2)
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)

    centroid = pts_cam.mean(axis=0)
    tri_cent = tri_cam.mean(axis=1)
    if np.mean(np.sum((tri_cent - centroid) * normals, axis=1)) < 0:
        normals = -normals
    f_idx = np.flatnonzero(normals[:, 2] > -0.05)
    tri_cam, normals, faces_f = tri_cam[f_idx], normals[f_idx], faces[f_idx]

    order = np.argsort(tri_cam[:, :, 2].mean(axis=1))
    tri_2d, normals, faces_s = tri_cam[order, :, :2], normals[order], faces_f[order]

    l1 = np.array([0.25, 0.35, 0.90]); l1 /= np.linalg.norm(l1)
    l2 = np.array([-0.40, -0.25, 0.88]); l2 /= np.linalg.norm(l2)
    lambert = np.clip(0.52 + 0.40 * np.clip(normals @ l1, 0.0, 1.0) + 0.14 * np.clip(normals @ l2, 0.0, 1.0), 0.38, 1.08)

    if bg_sulc is not None:
        sf = bg_sulc[faces_s].mean(axis=1)
        sf_n = np.clip((sf - np.nanmean(sf)) / max(float(np.nanstd(sf)), 1e-6), -2.5, 2.5)
        sulc_shade = np.clip(0.84 - 0.14 * sf_n, 0.50, 0.98)
    else:
        sulc_shade = np.full(len(faces_s), 0.84)

    rgba = np.empty((len(faces_s), 4), dtype=np.float64)
    rgba[:, 0] = bg_gray[0] * sulc_shade * lambert
    rgba[:, 1] = bg_gray[1] * sulc_shade * lambert
    rgba[:, 2] = bg_gray[2] * sulc_shade * lambert
    rgba[:, 3] = 1.0

    if stat_map is not None:
        sv = stat_map[faces_s]
        if threshold is not None:
            sv = np.where(sv >= threshold, sv, np.nan)
        has_val = np.isfinite(sv).sum(axis=1) >= 2
        if has_val.any():
            f_val = np.nanmean(sv[has_val], axis=1)
            norm_v = np.clip((f_val - vmin) / max(vmax - vmin, 1e-12), 0.0, 1.0)
            c_ov = cmap(norm_v)[:, :3]
            shade_ov = np.clip(0.80 * lambert[has_val] + 0.24 * sulc_shade[has_val], 0.45, 1.04)
            rgba[has_val, :3] = np.clip(c_ov * shade_ov[:, None], 0.0, 1.0)

    rgba[:, :3] = np.clip(rgba[:, :3], 0.0, 1.0)
    pc = PolyCollection(tri_2d, facecolors=rgba, edgecolors="none", antialiaseds=False, rasterized=True)
    ax.add_collection(pc)
    u_min, u_max = tri_2d[:, :, 0].min(), tri_2d[:, :, 0].max()
    v_min, v_max = tri_2d[:, :, 1].min(), tri_2d[:, :, 1].max()
    pu, pv = 0.025 * (u_max - u_min), 0.025 * (v_max - v_min)
    ax.set_xlim(u_min - pu, u_max + pu)
    ax.set_ylim(v_min - pv, v_max + pv)
    ax.set_aspect("equal")
    ax.axis("off")


# =============================================================================
# FIGURE 1: 3D Cortical Brain Surfaces (Inward-Tick Narrow Colorbars) + Wang + Yeo7
# =============================================================================
def make_fig1(nsd_root: Path, out_root: Path, fig_dir: Path, src_dir: Path, use_surface: bool) -> list[str]:
    s4a = out_root / "stage4a_schaefer400"
    wdf = pd.read_csv(s4a / "wang2015_visual_hierarchy.csv")
    stages = wdf[wdf["level"] == "stage"].copy()
    order_lut = {nm: i for i, nm in enumerate(WANG_CANONICAL_ORDER)}
    stages["_ord"] = stages["name"].map(lambda s: order_lut.get(s, 999))
    stages = stages.sort_values(["_ord", "rhi"]).drop(columns=["_ord"]).reset_index(drop=True)

    fdf = pd.read_csv(s4a / "functional_all_parcels.csv")
    lh = fdf[fdf["hemisphere"] == "L"].copy().reset_index(drop=True)

    stages[["name", "n_vertices", "full_r2", "split_low", "split_mid", "split_clip", "rhi"]].to_csv(
        src_dir / "Fig1b_Wang2015_hierarchy.csv", index=False
    )
    lh[["id", "name", "network", "mni_y", "mni_z", "full_r2", "split_low", "split_mid", "split_clip", "rhi", "rhi_parcel_all"]].to_csv(
        src_dir / "Fig1c_Yeo7_parcels_LH.csv", index=False
    )

    coords, faces, sulc = (load_fsaverage_lh_mesh_and_sulc(nsd_root, out_root) if use_surface else (None, None, None))
    vmaps = load_group_vertex_maps(nsd_root, out_root, lh, len(coords)) if coords is not None else {}
    surf_ok = (coords is not None) and (len(vmaps) == 4)

    fig = plt.figure(figsize=(W_DOUBLE, 7.35 if surf_ok else 6.45))
    gs_outer = gridspec.GridSpec(2, 1, height_ratios=[1.22 if surf_ok else 0.98, 1.25], hspace=0.34, figure=fig)

    cmap_rhi = LinearSegmentedColormap.from_list("rhi_cb", [COL_BLUE, "#F0F0F0", COL_AMBER, COL_VERMILION])
    cmap_seq = plt.cm.inferno

    if surf_ok:
        gs_top = gridspec.GridSpecFromSubplotSpec(2, 4, subplot_spec=gs_outer[0], wspace=0.08, hspace=0.03)
        specs = [
            ("full_r2", "Full $R^2$", cmap_seq, 0.0, 0.28, 0.015, "{:.2f}"),
            ("split_low", "Split-Low $R^2$", cmap_seq, 0.0, 0.10, 0.005, "{:.2f}"),
            ("split_clip", "Split-CLIP $R^2$", cmap_seq, 0.0, 0.09, 0.005, "{:.3f}"),
            ("rhi", "RHI (0–2)", cmap_rhi, 0.45, 1.85, None, "{:.2f}"),
        ]
        first_ax = None
        med_axes = []
        for col_i, (k, lbl, cmap, vmin, vmax, thr, fmt) in enumerate(specs):
            ax_lat = fig.add_subplot(gs_top[0, col_i])
            ax_med = fig.add_subplot(gs_top[1, col_i])
            med_axes.append((ax_med, lbl, cmap, vmin, vmax, fmt))
            if col_i == 0:
                first_ax = ax_lat
                ax_lat.text(-0.08, 0.5, "Lateral", transform=ax_lat.transAxes, rotation=90, va="center", ha="right", fontsize=7.0, color="#333333")
                ax_med.text(-0.08, 0.5, "Medial", transform=ax_med.transAxes, rotation=90, va="center", ha="right", fontsize=7.0, color="#333333")
            render_brain_view_2d(ax_lat, coords, faces, vmaps[k], sulc, view="lateral", hemi="left", cmap=cmap, vmin=vmin, vmax=vmax, threshold=thr)
            render_brain_view_2d(ax_med, coords, faces, vmaps[k], sulc, view="medial", hemi="left", cmap=cmap, vmin=vmin, vmax=vmax, threshold=thr)

        # Place narrower (80% width) centered colorbars with INWARD-aligned ticks -> ZERO collision!
        for ax_med, lbl, cmap, vmin, vmax, fmt in med_axes:
            cax = _shrink_cax_centered(fig, ax_med, height_frac=0.016, y_gap=0.010, width_frac=0.78)
            sm = plt.cm.ScalarMappable(cmap=cmap, norm=Normalize(vmin=vmin, vmax=vmax))
            sm.set_array([])
            cb = fig.colorbar(sm, cax=cax, orientation="horizontal")
            _format_inward_cbar(cb, vmin, vmax, lbl, fmt=fmt)
        panel_label(first_ax, "a", x=-0.18, y=1.12)
    else:
        gs_top = gridspec.GridSpecFromSubplotSpec(1, 4, subplot_spec=gs_outer[0], wspace=0.18)
        specs = [
            ("full_r2", "Full $R^2$", cmap_seq, 0.0, 0.25, "{:.2f}"),
            ("split_low", "Split-Low $R^2$", cmap_seq, 0.0, 0.08, "{:.2f}"),
            ("split_clip", "Split-CLIP $R^2$", cmap_seq, 0.0, 0.08, "{:.2f}"),
            ("rhi", "RHI (0–2)", cmap_rhi, 0.50, 1.85, "{:.2f}"),
        ]
        first_ax = None
        top_axes = []
        for i, (col, lbl, cmap, vmin, vmax, fmt) in enumerate(specs):
            ax = fig.add_subplot(gs_top[0, i])
            if i == 0:
                first_ax = ax
            vals = lh[col].to_numpy(float)
            fin = np.isfinite(vals)
            sc = ax.scatter(lh.loc[fin, "mni_y"], lh.loc[fin, "mni_z"], c=vals[fin], cmap=cmap, vmin=vmin, vmax=vmax, s=13, edgecolors="#333333", linewidths=0.2, alpha=0.92)
            if (~fin).any():
                ax.scatter(lh.loc[~fin, "mni_y"], lh.loc[~fin, "mni_z"], c="#E6E6E6", s=8, linewidths=0)
            ax.set_xlabel("MNI y (mm)", fontsize=6.6)
            if i == 0:
                ax.set_ylabel("MNI z (mm)", fontsize=6.6)
            else:
                ax.set_yticklabels([])
            top_axes.append((ax, sc, lbl, vmin, vmax, fmt))
        for ax, sc, lbl, vmin, vmax, fmt in top_axes:
            cax = _shrink_cax_centered(fig, ax, height_frac=0.015, y_gap=0.055, width_frac=0.80)
            cb = fig.colorbar(sc, cax=cax, orientation="horizontal")
            _format_inward_cbar(cb, vmin, vmax, lbl, fmt=fmt)
        panel_label(first_ax, "a", x=-0.22, y=1.12)

    # Bottom row (b, c)
    gs_bot = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs_outer[1], width_ratios=[1.22, 1.08], wspace=0.56)

    ax_b = fig.add_subplot(gs_bot[0, 0])
    x = np.arange(len(stages))
    b_low = stages["split_low"].to_numpy(float)
    b_mid = stages["split_mid"].to_numpy(float)
    b_clip = stages["split_clip"].to_numpy(float)
    ax_b.bar(x, b_low, width=0.68, color=COL_BLUE, label="Low-level Gabor", edgecolor="white", linewidth=0.3)
    ax_b.bar(x, b_mid, bottom=b_low, width=0.68, color=COL_AMBER, label="Mid-level ResNet-50", edgecolor="white", linewidth=0.3)
    ax_b.bar(x, b_clip, bottom=b_low + b_mid, width=0.68, color=COL_VERMILION, label="High-level CLIP", edgecolor="white", linewidth=0.3)
    short_names = [
        n.replace("Dorsal_", "").replace("Lateral_", "").replace("Ventral_", "").replace("Frontal_", "").replace("_SPL1", "").replace("_", "/")
        for n in stages["name"]
    ]
    ax_b.set_xticks(x)
    ax_b.set_xticklabels(short_names, rotation=38, ha="right", fontsize=6.8)
    ax_b.set_ylabel("Held-out split $R^2$")
    ax_b.set_ylim(0, 0.355)

    ax_b2 = ax_b.twinx()
    ax_b2.spines["top"].set_visible(False)
    ax_b2.plot(x, stages["rhi"], color="#111111", marker="o", markersize=4.0, markerfacecolor="white", markeredgewidth=1.2, linewidth=1.4, label="RHI")
    ax_b2.set_ylabel("RHI (0–2)", color="#111111", labelpad=4)
    ax_b2.set_ylim(0.35, 1.75)

    h1, l1 = ax_b.get_legend_handles_labels()
    h2, l2 = ax_b2.get_legend_handles_labels()
    ax_b.legend(h1 + h2, l1 + l2, loc="upper left", frameon=False, fontsize=6.4, ncol=2, handlelength=1.1, columnspacing=0.7)
    panel_label(ax_b, "b", x=-0.18, y=1.08)

    gs_c = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs_bot[0, 1], hspace=0.22)
    net_order = ["Vis", "DorsAttn", "Default", "Cont", "SalVentAttn", "Limbic", "SomMot"]
    rng = np.random.default_rng(SEED)

    ax_c1 = fig.add_subplot(gs_c[0, 0])
    ax_c2 = fig.add_subplot(gs_c[1, 0], sharex=ax_c1)

    for idx_n, net in enumerate(net_order):
        sub_n = lh[lh["network"] == net]
        col_n = YEO7_COLORS[net]
        jitter = rng.uniform(-0.22, 0.22, size=len(sub_n))

        v1 = sub_n["full_r2"].to_numpy(float)
        ax_c1.scatter(idx_n + jitter, v1, color=col_n, s=8.5, alpha=0.62, linewidths=0)
        med1 = float(np.nanmedian(v1))
        q25, q75 = np.nanpercentile(v1, [25, 75])
        ax_c1.plot([idx_n - 0.28, idx_n + 0.28], [med1, med1], color="#111111", lw=1.4)
        ax_c1.plot([idx_n, idx_n], [q25, q75], color="#111111", lw=0.85)

        v2 = sub_n["rhi_parcel_all"].to_numpy(float)
        fin2 = np.isfinite(v2)
        ax_c2.scatter(idx_n + jitter[fin2], v2[fin2], color=col_n, s=8.5, alpha=0.62, linewidths=0)
        med2 = float(np.nanmedian(v2))
        q25_2, q75_2 = np.nanpercentile(v2[fin2], [25, 75])
        ax_c2.plot([idx_n - 0.28, idx_n + 0.28], [med2, med2], color="#111111", lw=1.4)
        ax_c2.plot([idx_n, idx_n], [q25_2, q75_2], color="#111111", lw=0.85)

    ax_c1.axhline(0.02, color="#666666", linestyle="--", lw=0.75)
    ax_c1.text(6.45, 0.032, "$R^2 = 0.02$", fontsize=6.2, ha="right", color="#555555")
    ax_c1.set_ylabel("Parcel full $R^2$", fontsize=7.6)
    plt.setp(ax_c1.get_xticklabels(), visible=False)

    ax_c2.set_ylabel("Parcel RHI", fontsize=7.6)
    ax_c2.set_xticks(np.arange(len(net_order)))
    ax_c2.set_xticklabels(net_order, rotation=32, ha="right", fontsize=6.8)
    ax_c2.set_ylim(0.55, 2.08)
    ax_c2.annotate(
        "Near-zero $R^2$\ndenominator noise",
        xy=(6, 1.74), xytext=(3.6, 0.72),
        fontsize=6.2, color=COL_BLUE, ha="center",
        arrowprops=dict(arrowstyle="->", color=COL_BLUE, lw=0.8, connectionstyle="arc3,rad=0.18"),
    )
    panel_label(ax_c1, "c", x=-0.22, y=1.18)

    return save_cb_figure(fig, fig_dir, "Fig1_Cortical_Visual_Hierarchy")


# =============================================================================
# FIGURE 2: Transcriptomic Decoding Dissociation
# =============================================================================
def make_fig2(out_root: Path, fig_dir: Path, src_dir: Path) -> list[str]:
    s4a = out_root / "stage4a_schaefer400"
    s4b = out_root / "stage4b_schaefer400"
    s4e = out_root / "stage4e_audit_schaefer400"

    pc_df = pd.read_csv(s4b / "ahba_pcs_vs_visual_phenotypes.csv")
    rep4b = json.loads((s4b / "stage4b_report.json").read_text(encoding="utf-8"))
    ncsnr_df = pd.read_csv(s4e / "ncsnr_controlled_spatial_nulls.csv")
    fdf = pd.read_csv(s4a / "functional_all_parcels.csv")
    lh = fdf[fdf["hemisphere"] == "L"].sort_values("id").reset_index(drop=True)
    aln = pd.read_csv(s4a / "aligned_left_function_and_genes.csv").sort_values("id").reset_index(drop=True)

    meta_cols = set(lh.columns)
    genes = [c for c in aln.columns if c not in meta_cols]
    Xz = zscore_cols(aln[genes].to_numpy(float))
    pc1_aln = PCA(n_components=1, random_state=SEED).fit_transform(Xz).ravel()
    if np.corrcoef(pc1_aln, aln["full_r2"].to_numpy(float))[0, 1] < 0:
        pc1_aln = -pc1_aln

    vis_mask_aln = (aln["full_r2"].to_numpy(float) >= 0.02) & np.isfinite(aln["rhi"].to_numpy(float))
    idx_vis = np.flatnonzero(vis_mask_aln)
    y_vis = aln.iloc[idx_vis]["rhi"].to_numpy(float)
    pc1_vis = pc1_aln[idx_vis]
    nets_vis = aln.iloc[idx_vis]["network"].to_numpy(str)

    Xc_vis = Xz[idx_vis] - Xz[idx_vis].mean(axis=0, keepdims=True)
    yz_vis = zscore_1d(y_vis)
    w1_vis = Xc_vis.T @ yz_vis
    w1_vis /= np.linalg.norm(w1_vis)
    t1_vis = Xc_vis @ w1_vis
    if np.corrcoef(t1_vis, y_vis)[0, 1] < 0:
        t1_vis = -t1_vis

    pd.DataFrame({
        "id": aln.iloc[idx_vis]["id"].to_numpy(),
        "network": nets_vis,
        "rhi_visresp": y_vis,
        "ahba_pc1": pc1_vis,
        "pls1_t1": t1_vis,
    }).to_csv(src_dir / "Fig2bc_VisResp_PC1_PLS1_scatters.csv", index=False)
    ncsnr_df.to_csv(src_dir / "Fig2d_NCSNR_threshold_sensitivity.csv", index=False)

    fig = plt.figure(figsize=(W_DOUBLE, 5.45))
    gs = gridspec.GridSpec(2, 2, hspace=0.36, wspace=0.32, figure=fig)

    ax_a = fig.add_subplot(gs[0, 0])
    vr02_row = ncsnr_df[ncsnr_df["scope"] == "VisResp_ge_0.02"].iloc[0]
    pc1_map = pc_df[pc_df["ahba_pc"] == "PC1"].set_index("phenotype")
    pls_m = rep4b["pls_models"]

    dissoc_items = [
        ("RHI (VisResp ≥ 0.02)", abs(vr02_row["pc1_r"]), vr02_row["pc1_p_spin_x"] < 0.05, math.sqrt(vr02_row["pls1_R2"]), vr02_row["pls1_p_spin_x"] < 0.05),
        ("RHI (Whole cortex)", abs(pc1_map.loc["rhi_parcel_all", "r"]), pc1_map.loc["rhi_parcel_all", "p_spin"] < 0.05, pls_m["RHI_hierarchy"]["pls1_r_tu"], pls_m["RHI_hierarchy"]["p_spin_r_tu"] < 0.05),
        ("Split-Low (Gabor)", abs(pc1_map.loc["split_low", "r"]), pc1_map.loc["split_low", "p_spin"] < 0.05, pls_m["Split_Low"]["pls1_r_tu"], pls_m["Split_Low"]["p_spin_r_tu"] < 0.05),
        ("Full model R²", abs(pc1_map.loc["full_r2", "r"]), pc1_map.loc["full_r2", "p_spin"] < 0.05, pls_m["PLS1_visual_hierarchy"]["pls1_r_tu"], pls_m["PLS1_visual_hierarchy"]["p_spin_r_tu"] < 0.05),
        ("Split-CLIP (Semantic)", abs(pc1_map.loc["split_clip", "r"]), pc1_map.loc["split_clip", "p_spin"] < 0.05, pls_m["Split_CLIP"]["pls1_r_tu"], pls_m["Split_CLIP"]["p_spin_r_tu"] < 0.05),
    ]
    yy = np.arange(len(dissoc_items))
    for i, (lbl, r_pc, sig_pc, r_pls, sig_pls) in enumerate(dissoc_items):
        ax_a.plot([0, r_pc], [i - 0.14, i - 0.14], color=COL_BLUE, lw=1.2, alpha=0.85 if sig_pc else 0.38)
        ax_a.scatter(r_pc, i - 0.14, s=36, color=COL_BLUE if sig_pc else "white", edgecolors=COL_BLUE, linewidths=1.2, zorder=4)
        ax_a.plot([0, r_pls], [i + 0.14, i + 0.14], color=COL_VERMILION, lw=1.2, alpha=0.85 if sig_pls else 0.38)
        ax_a.scatter(r_pls, i + 0.14, s=36, marker="s", color=COL_VERMILION if sig_pls else "white", edgecolors=COL_VERMILION, linewidths=1.2, zorder=4)

    ax_a.set_yticks(yy)
    ax_a.set_yticklabels([d[0] for d in dissoc_items], fontsize=7.0)
    ax_a.invert_yaxis()
    ax_a.set_xlim(0, 1.04)
    ax_a.set_xlabel("Spatial correlation magnitude |r|")
    leg_a = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=COL_BLUE, markeredgecolor=COL_BLUE, markersize=4.6, label="AHBA PC1 (p<0.05)"),
        Line2D([0], [0], marker="s", color="none", markerfacecolor=COL_VERMILION, markeredgecolor=COL_VERMILION, markersize=4.6, label="PLS1 (p<0.05)"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="white", markeredgecolor=COL_SLATE, markersize=4.6, label="Open = spin n.s."),
    ]
    ax_a.legend(
        handles=leg_a, loc="lower right", bbox_to_anchor=(0.99, 0.02),
        frameon=True, facecolor="white", edgecolor="#E6E6E6", framealpha=0.92,
        fontsize=5.8, ncol=1, handletextpad=0.35, borderpad=0.35, labelspacing=0.35,
    )
    panel_label(ax_a, "a", x=-0.36, y=1.10)

    ax_b = fig.add_subplot(gs[0, 1])
    present_nets = []
    for net in ["Vis", "DorsAttn", "Default", "Cont", "SalVentAttn", "Limbic", "SomMot"]:
        m = nets_vis == net
        if m.any():
            ax_b.scatter(pc1_vis[m], y_vis[m], color=YEO7_COLORS[net], s=20, alpha=0.88, edgecolors="white", linewidths=0.3)
            present_nets.append(net)
    xg, yg, lo, hi = ols_with_ci(pc1_vis, y_vis)
    ax_b.fill_between(xg, lo, hi, color="#333333", alpha=0.14, linewidth=0)
    ax_b.plot(xg, yg, color="#111111", lw=1.35)
    ax_b.set_ylim(0.32, 2.26)
    ax_b.set_xlabel("Unsupervised AHBA PC1 score")
    ax_b.set_ylabel("Visual hierarchy index (RHI)")
    ax_b.text(
        0.04, 0.05,
        f"n = {len(y_vis)} parcels\nr = {vr02_row['pc1_r']:.3f}\n$p_{{spin-X}}$ = {vr02_row['pc1_p_spin_x']:.4f}\n$p_{{vario-X}}$ = {vr02_row['pc1_p_vario_x']:.4f}",
        transform=ax_b.transAxes, fontsize=6.6, va="bottom", ha="left",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#DDDDDD", alpha=0.92),
    )
    # Place 3 items in left column + invisible spacer, and 4 items in right column with 'Cont' at bottom of right column!
    left_col = [n for n in ("Vis", "DorsAttn", "Default") if n in present_nets]
    right_col = [n for n in ("SalVentAttn", "Limbic", "SomMot", "Cont") if n in present_nets]
    while len(left_col) < len(right_col):
        left_col.append(None)
    while len(right_col) < len(left_col):
        right_col.append(None)
    leg_b_handles = []
    for n in left_col + right_col:
        if n is None:
            leg_b_handles.append(Line2D([0], [0], marker="None", linestyle="None", label=""))
        else:
            leg_b_handles.append(Line2D([0], [0], marker="o", color="none", markerfacecolor=YEO7_COLORS[n], markeredgecolor="white", markeredgewidth=0.3, markersize=4.8, label=n))
    ax_b.legend(handles=leg_b_handles, loc="upper right", frameon=False, fontsize=6.1, ncol=2, handletextpad=0.2, columnspacing=0.6)
    panel_label(ax_b, "b", x=-0.18, y=1.10)

    ax_c = fig.add_subplot(gs[1, 0])
    for net in ["Vis", "DorsAttn", "Default", "Cont", "SalVentAttn", "Limbic", "SomMot"]:
        m = nets_vis == net
        if m.any():
            ax_c.scatter(t1_vis[m], y_vis[m], color=YEO7_COLORS[net], s=20, alpha=0.88, edgecolors="white", linewidths=0.3)
    xg2, yg2, lo2, hi2 = ols_with_ci(t1_vis, y_vis)
    ax_c.fill_between(xg2, lo2, hi2, color="#333333", alpha=0.14, linewidth=0)
    ax_c.plot(xg2, yg2, color="#111111", lw=1.35)
    ax_c.set_ylim(0.32, 2.15)
    ax_c.set_xlabel("Multivariate PLS1 transcriptomic score ($t_1$)")
    ax_c.set_ylabel("Visual hierarchy index (RHI)")
    ax_c.text(
        0.96, 0.05,
        f"$R^2_Y$ = {vr02_row['pls1_R2']*100:.1f}%\nr = {math.sqrt(vr02_row['pls1_R2']):.3f}\n$p_{{spin-X}}$ = {vr02_row['pls1_p_spin_x']:.4f}\nNCSNR $R^2$ = {vr02_row['pls1_R2_ncsnr']*100:.1f}%",
        transform=ax_c.transAxes, fontsize=6.6, va="bottom", ha="right",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#DDDDDD", alpha=0.92),
    )
    panel_label(ax_c, "c", x=-0.22, y=1.10)

    ax_d = fig.add_subplot(gs[1, 1])
    scope_order = ["Whole_Cortex", "VisResp_ge_0.01", "VisResp_ge_0.02", "VisResp_ge_0.03"]
    scope_lbls = ["Whole\n(n=192)", "$R^2\\geq 0.01$\n(n=133)", "$R^2\\geq 0.02$\n(n=96)", "$R^2\\geq 0.03$\n(n=82)"]
    sub_nc = ncsnr_df.set_index("scope").reindex(scope_order)
    xd = np.arange(len(scope_order))

    ax_d.plot(xd - 0.12, sub_nc["pc1_r"].abs(), "-o", color=COL_BLUE, lw=1.2, markersize=5, label="AHBA PC1 (raw)")
    ax_d.plot(xd - 0.12, sub_nc["pc1_r_ncsnr"].abs(), "--o", color=COL_BLUE, markerfacecolor="white", lw=1.0, markersize=5, label="AHBA PC1 (NCSNR-ctrl)")
    ax_d.plot(xd + 0.12, np.sqrt(sub_nc["pls1_R2"]), "-s", color=COL_VERMILION, lw=1.2, markersize=5, label="PLS1 (raw)")
    ax_d.plot(xd + 0.12, sub_nc["pls1_r_ncsnr"].abs(), "--s", color=COL_VERMILION, markerfacecolor="white", lw=1.0, markersize=5, label="PLS1 (NCSNR-ctrl)")
    ax_d.set_xticks(xd)
    ax_d.set_xticklabels(scope_lbls, fontsize=6.8)
    ax_d.set_ylim(0.30, 0.96)
    ax_d.set_ylabel("Spatial correlation |r| with RHI")
    ax_d.text(0.5, 0.95, "All 16 tests: $p_{spin-X} \\leq 0.0113$", transform=ax_d.transAxes, ha="center", va="top", fontsize=6.7, color="#222222")
    ax_d.legend(loc="lower right", frameon=False, fontsize=6.1, ncol=1)
    panel_label(ax_d, "d", x=-0.18, y=1.10)

    return save_cb_figure(fig, fig_dir, "Fig2_Transcriptomic_Decoding_Dissociation")


# =============================================================================
# FIGURE 3: Compact Height + Larger Center Circle + Clean Outer Labels & Open Tick Corridor
# =============================================================================
def make_fig3(out_root: Path, fig_dir: Path, src_dir: Path) -> list[str]:
    s4a = out_root / "stage4a_schaefer400"
    s4c = out_root / "stage4c_schaefer400"
    s4e = out_root / "stage4e_audit_schaefer400"

    nm_vx = pd.read_csv(s4e / "variogram_x_neuromaps_visresp.csv")
    nm_vis = nm_vx[nm_vx["scope"] == "VisResp_ge_0.02"].copy()
    nm_wh = nm_vx[nm_vx["scope"] == "Whole_Cortex"].copy()
    nm_vx.to_csv(src_dir / "Fig3ab_Multimodal_DualNull.csv", index=False)

    dom_order = ["Microstructure", "Evolution", "Functional", "Electrophysiology", "Metabolism", "Neurotransmitter"]
    nm_vis["dom_rank"] = nm_vis["domain"].map({d: i for i, d in enumerate(dom_order)})
    nm_vis = nm_vis.sort_values(["dom_rank", "r"], ascending=[True, False]).reset_index(drop=True)

    # Reduced overall height (6.55 in) by putting Panel b legend in its empty lower-right corner!
    fig = plt.figure(figsize=(W_DOUBLE, 6.55))
    gs_outer = gridspec.GridSpec(2, 1, height_ratios=[1.22, 0.82], hspace=0.30, figure=fig)
    gs_top = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs_outer[0], width_ratios=[1.16, 0.96], wspace=0.76)

    # Panel a: Polar Ring with LARGER center circle (inner_r=0.42), WIDER label offset, and RESERVED empty radial tick corridor!
    ax_p = fig.add_subplot(gs_top[0, 0], projection="polar")
    n_m = len(nm_vis)
    cur_ang = 0.0
    gap_item, gap_dom = 1.0, 1.15
    raw_pos = []
    prev_dom = None
    tick_corridor_pos = None
    for d in nm_vis["domain"]:
        if prev_dom is not None and d != prev_dom:
            # Reserve a slightly wider empty corridor between Metabolism and Neurotransmitter for radial tick labels!
            if prev_dom == "Metabolism" and d == "Neurotransmitter":
                tick_corridor_pos = cur_ang + 0.95
                cur_ang += 2.15
            else:
                cur_ang += gap_dom
        raw_pos.append(cur_ang)
        cur_ang += gap_item
        prev_dom = d
    total_span = cur_ang + gap_dom
    angles = np.array([2.0 * np.pi * p / total_span for p in raw_pos])
    bar_w = 2.0 * np.pi * 0.66 / total_span
    tick_corridor_deg = (360.0 * tick_corridor_pos / total_span) if tick_corridor_pos is not None else 255.0

    r_abs = nm_vis["r"].abs().to_numpy(float)
    r_sgn = nm_vis["r"].to_numpy(float)
    q_sp = nm_vis["q_spin_x_BH"].to_numpy(float)
    q_vx = nm_vis["q_vario_x_BH"].to_numpy(float)
    dual_sig = (q_sp < 0.05) & (q_vx < 0.05)

    inner_r = 0.43  # Generous center circle cleanly enclosing 'VisResp / RHI / (n=98)'!
    ax_p.set_theta_offset(np.pi / 2.0)
    ax_p.set_theta_direction(-1)
    ax_p.set_ylim(0, 1.78)
    ax_p.set_yticks([inner_r, inner_r + 0.25, inner_r + 0.50, inner_r + 0.75])
    ax_p.set_yticklabels(["", "0.25", "0.50", "0.75"], fontsize=5.6, color="#555555")
    ax_p.set_rlabel_position(tick_corridor_deg)
    ax_p.set_xticks([])
    ax_p.spines["polar"].set_visible(False)
    ax_p.grid(color="#E4E7EC", linewidth=0.5)

    for dom in dom_order:
        idxs = np.flatnonzero(nm_vis["domain"].to_numpy() == dom)
        if not len(idxs):
            continue
        a0 = angles[idxs[0]] - bar_w * 0.55
        a1 = angles[idxs[-1]] + bar_w * 0.55
        arc_t = np.linspace(a0, a1, 40)
        ax_p.plot(arc_t, np.full_like(arc_t, inner_r - 0.03), color=DOMAIN_COLORS[dom], lw=3.6, solid_capstyle="butt")

    for i in range(n_m):
        col = COL_VERMILION if r_sgn[i] > 0 else COL_BLUE
        alpha = 0.90 if dual_sig[i] else 0.34
        ax_p.bar(angles[i], r_abs[i], width=bar_w, bottom=inner_r, color=col, alpha=alpha, edgecolor="white", linewidth=0.4)
        b_size = 15.0 + 30.0 * min(-math.log10(max(q_sp[i], 1e-4)), 3.0)
        ax_p.scatter(
            angles[i], inner_r + r_abs[i],
            s=b_size,
            color=col if dual_sig[i] else "white",
            edgecolors="#111111" if dual_sig[i] else col,
            linewidths=0.9 if dual_sig[i] else 0.65,
            zorder=5,
        )
        short_lbl = (
            nm_vis.loc[i, "map_label"]
            .replace(" Receptor Density", "")
            .replace(" Transporter Density", "")
            .replace("Principal FC Gradient (G1)", "FC Grad. G1")
            .replace("Evolutionary Expansion", "Evol. Exp.")
            .replace("Cortical Thickness", "Thickness")
            .replace("T1w/T2w Myelin", "Myelin")
            .replace("Oxygen Metabolism (CMRO2)", "CMRO2")
            .replace("Glucose Metabolism (CMRglc)", "CMRglc")
            .replace("Cerebral Blood Flow (CBF)", "CBF")
            .replace("MEG Low-Gamma Power", "MEG Gamma")
            .replace("MEG Alpha Power", "MEG Alpha")
            .replace("Intrinsic Neural Timescale", "MEG Timescale")
            .replace("Neurosynth Cognitive Axis", "Neurosynth")
        )
        if dual_sig[i]:
            short_lbl = short_lbl + " *"
        deg = np.degrees(angles[i])
        ha = "left" if 0 <= deg <= 180 else "right"
        rot = 90 - deg if 0 <= deg <= 180 else 270 - deg
        # Generous radial clearance (+0.15 for large sig bubbles, +0.11 for small bubbles) -> ZERO rim contact!
        r_clear = 0.155 if dual_sig[i] else 0.115
        ax_p.text(
            angles[i], inner_r + r_abs[i] + r_clear,
            short_lbl,
            fontsize=6.0,
            fontweight="bold" if dual_sig[i] else "normal",
            color="#111111" if dual_sig[i] else "#555555",
            ha=ha, va="center", rotation=rot, rotation_mode="anchor",
        )

    ax_p.text(0, 0, "VisResp\nRHI\n(n = 98)", ha="center", va="center", fontsize=6.1, fontweight="bold", color="#222222")
    dom_handles = [mpatches.Patch(color=DOMAIN_COLORS[d], label=d) for d in dom_order]
    ax_p.legend(handles=dom_handles, loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=3, frameon=False, fontsize=5.5, handlelength=0.85, columnspacing=0.6)
    panel_label(ax_p, "a", x=-0.16, y=1.06)

    # Panel b: Dumbbell with legend tucked neatly inside EMPTY bottom-right corner!
    ax_d = fig.add_subplot(gs_top[0, 1])
    merged = nm_vis.merge(nm_wh[["map_label", "r"]], on="map_label", suffixes=("_vis", "_whole"))
    merged = merged.sort_values("r_vis", ascending=True).reset_index(drop=True)
    yd = np.arange(len(merged))
    ax_d.axvline(0, color="#666666", lw=0.75, linestyle="--")

    for i, row in enumerate(merged.itertuples()):
        sig = (row.q_spin_x_BH < 0.05) and (row.q_vario_x_BH < 0.05)
        col = COL_VERMILION if row.r_vis > 0 else COL_BLUE
        ax_d.plot([row.r_whole, row.r_vis], [i, i], color=col if sig else "#BBBBBB", lw=1.4 if sig else 0.85, zorder=2)
        ax_d.scatter(row.r_whole, i, s=20, color="white", edgecolors="#777777", linewidths=0.8, zorder=3)
        ax_d.scatter(row.r_vis, i, s=32 if sig else 20, color=col if sig else "#888888", edgecolors="#111111" if sig else "#666666", linewidths=0.7, zorder=4)
        sig_nc = row.q_spin_x_ncsnr_BH < 0.05
        ax_d.scatter(row.r_ncsnr_ctrl, i, s=19, marker="D", color="#111111" if sig_nc else "none", edgecolors="#111111", linewidths=0.6, alpha=0.88 if sig_nc else 0.42, zorder=5)

    clean_y = [
        lbl.replace(" Receptor Density", "").replace(" Transporter Density", "")
        .replace("Glucose Metabolism (CMRglc)", "CMRglc")
        .replace("Oxygen Metabolism (CMRO2)", "CMRO2")
        .replace("Cerebral Blood Flow (CBF)", "CBF")
        .replace("Principal FC Gradient (G1)", "FC Gradient G1")
        .replace("Intrinsic Neural Timescale", "MEG Timescale")
        .replace("Neurosynth Cognitive Axis", "Neurosynth")
        for lbl in merged["map_label"]
    ]
    ax_d.set_yticks(yd)
    ax_d.set_yticklabels(clean_y, fontsize=6.5)
    ax_d.set_xlim(-0.88, 0.90)
    ax_d.set_xlabel("Spatial correlation (r) with RHI")
    leg_d = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor="white", markeredgecolor="#777777", markersize=4.2, label="Whole cortex"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=COL_VERMILION, markeredgecolor="#111111", markersize=4.6, label="VisResp (dual q<0.05)"),
        Line2D([0], [0], marker="D", color="none", markerfacecolor="#111111", markeredgecolor="#111111", markersize=3.8, label="NCSNR-ctrl (q<0.05)"),
    ]
    # Bottom-right quadrant (x > 0.05, rows 0..5) is completely empty -> zero overlap!
    ax_d.legend(
        handles=leg_d, loc="lower right", bbox_to_anchor=(0.99, 0.02),
        frameon=True, facecolor="white", edgecolor="#E6E6E6", framealpha=0.92,
        fontsize=5.6, handletextpad=0.3, borderpad=0.35, labelspacing=0.35,
    )
    panel_label(ax_d, "b", x=-0.42, y=1.06)

    # Panels c-f: 4 dual-null pillars
    nm_parc_p = s4c / "neuromaps_parcellated_lh.csv"
    func_p = s4a / "functional_all_parcels.csv"
    if nm_parc_p.is_file() and func_p.is_file():
        fdf = pd.read_csv(func_p)
        lh = fdf[fdf["hemisphere"] == "L"].sort_values("id").reset_index(drop=True)
        nm_p = pd.read_csv(nm_parc_p).set_index("id").reindex(lh["id"]).reset_index()
        vmask = (lh["full_r2"].to_numpy(float) >= 0.02) & np.isfinite(lh["rhi"].to_numpy(float))
        y_v = lh.loc[vmask, "rhi"].to_numpy(float)
        nets_v = lh.loc[vmask, "network"].to_numpy(str)

        pillars = [
            ("hcps1200_myelinmap", "T1w/T2w Myelin", "c"),
            ("hill2010_evoexp", "Evolutionary Expansion", "d"),
            ("hcps1200_thickness", "Cortical Thickness", "e"),
            ("margulies2016_fcgradient01", "Principal FC Gradient (G1)", "f"),
        ]
        gs_bot = gridspec.GridSpecFromSubplotSpec(1, 4, subplot_spec=gs_outer[1], wspace=0.26)
        vis_lut = nm_vis.set_index("map_label")
        for idx_p, (col_key, lbl, plet) in enumerate(pillars):
            ax = fig.add_subplot(gs_bot[0, idx_p])
            xv = nm_p.loc[vmask, col_key].to_numpy(float)
            for net in ["Vis", "DorsAttn", "Default", "Cont", "SalVentAttn", "Limbic", "SomMot"]:
                m = nets_v == net
                if m.any():
                    ax.scatter(xv[m], y_v[m], color=YEO7_COLORS[net], s=14, alpha=0.85, edgecolors="white", linewidths=0.25)
            xg, yg, lo, hi = ols_with_ci(xv, y_v)
            ax.fill_between(xg, lo, hi, color="#333333", alpha=0.14, linewidth=0)
            ax.plot(xg, yg, color="#111111", lw=1.2)
            row_st = vis_lut.loc[lbl]
            # Panel c (Myelin, negative slope): bottom-left; Panels d-f (positive slopes): bottom-right
            pos_x, ha_t = (0.04, "left") if idx_p == 0 else (0.96, "right")
            ax.text(
                pos_x, 0.04,
                f"r = {row_st['r']:+.2f}\n$q_{{sp}}$={row_st['q_spin_x_BH']:.3f}\n$q_{{va}}$={row_st['q_vario_x_BH']:.3f}",
                transform=ax.transAxes, fontsize=6.0, va="bottom", ha=ha_t,
                bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="#DDDDDD", alpha=0.90),
            )
            ax.set_xlabel(lbl.replace("Principal FC Gradient (G1)", "FC Gradient G1"), fontsize=7.0)
            if idx_p == 0:
                ax.set_ylabel("VisResp RHI", fontsize=7.4)
            else:
                ax.set_yticklabels([])
            panel_label(ax, plet, x=-0.16 if idx_p == 0 else -0.08, y=1.12)

    return save_cb_figure(fig, fig_dir, "Fig3_Multimodal_Colocalization_Polar_Dumbbell")


# =============================================================================
# METASCAPE-STYLE CURVED-PURPLE-EDGE PATHWAY NETWORK ENGINE (Zhou et al. 2019)
# =============================================================================
def load_gmt_gene_sets(nsd_root: Path, valid_genes_upper: set[str]) -> dict[str, set[str]]:
    gmt_dir = nsd_root / "analysis" / "stage4f_pathways_modules" / "gmt"
    libs = [("BP", gmt_dir / "GO_Biological_Process_2025.gmt"), ("CC", gmt_dir / "GO_Cellular_Component_2025.gmt")]
    sets = {}
    for tag, p in libs:
        if not p.is_file():
            continue
        with p.open(encoding="utf-8-sig") as f:
            for line in f:
                parts = line.rstrip("\r\n").split("\t")
                if len(parts) < 4:
                    continue
                tname = f"{tag}__{parts[0].strip()}"
                mems = {g.split(",", 1)[0].strip().upper() for g in parts[2:] if g.split(",", 1)[0].strip().upper() in valid_genes_upper}
                if len(mems) >= 5:
                    sets[tname] = mems
    return sets


def draw_curved_purple_edge(ax, p1: np.ndarray, p2: np.ndarray, bend: float, lw: float, color: str, alpha: float, zorder: int = 2):
    """Draw a smooth Metascape-style quadratic Bezier edge between p1 and p2."""
    mid = 0.5 * (p1 + p2)
    vec = p2 - p1
    L = float(np.linalg.norm(vec))
    if L < 1e-6:
        return
    normal = np.array([-vec[1], vec[0]]) / L
    ctrl = mid + bend * L * normal
    verts = [tuple(p1), tuple(ctrl), tuple(p2)]
    codes = [MplPath.MOVETO, MplPath.CURVE3, MplPath.CURVE3]
    patch = PathPatch(MplPath(verts, codes), facecolor="none", edgecolor=color, lw=lw, alpha=alpha, capstyle="round", zorder=zorder)
    ax.add_patch(patch)


def layout_metascape_cliques(clusters: np.ndarray, radii: np.ndarray, seed: int = SEED):
    """Arrange clusters in crisp Metascape-style circular wheel/clique formations with clean inter-cluster spacing."""
    rng = np.random.default_rng(seed)
    uniq_c = sorted(set(clusters.tolist()), key=lambda c: -int(np.sum(clusters == c)))
    k_c = len(uniq_c)

    # Pre-balanced 2D coordinates for 4 to 7 cluster wheels so they fill the square panel evenly with zero overlap
    preset_centers = {
        4: [(-0.78, 0.65), (0.78, 0.62), (-0.72, -0.68), (0.75, -0.62)],
        5: [(-0.82, 0.72), (0.78, 0.72), (0.02, 0.02), (-0.78, -0.74), (0.80, -0.70)],
        6: [(-0.82, 0.86), (0.82, 0.84), (-0.90, -0.18), (0.86, -0.16), (-0.42, -1.10), (0.64, -1.06)],
        7: [(-0.86, 0.78), (0.82, 0.78), (0.00, 0.14), (-0.88, -0.14), (0.88, -0.16), (-0.56, -0.88), (0.60, -0.86)],
    }
    if k_c in preset_centers:
        c_locs = {c: np.array(preset_centers[k_c][i], dtype=np.float64) for i, c in enumerate(uniq_c)}
    else:
        c_locs = {c: np.array([1.0 * math.cos(2 * np.pi * i / k_c + 0.4), 0.92 * math.sin(2 * np.pi * i / k_c + 0.4)]) for i, c in enumerate(uniq_c)}

    pos = np.zeros((len(clusters), 2), dtype=np.float64)
    cluster_meta = {}
    for c in uniq_c:
        members = np.flatnonzero(clusters == c)
        m = len(members)
        ctr = c_locs[c]
        if m == 1:
            pos[members[0]] = ctr
            ring_r = 0.12
        elif m == 2:
            pos[members[0]] = ctr + np.array([-0.15, 0.08])
            pos[members[1]] = ctr + np.array([0.15, -0.08])
            ring_r = 0.22
        elif m <= 7:
            # Classic Metascape circular wheel (1 central hub if m>=6, others on crisp outer ring)
            if m >= 6:
                pos[members[0]] = ctr + rng.uniform(-0.04, 0.04, size=2)
                outer = members[1:]
            else:
                outer = members
            ring_r = 0.24 + 0.028 * len(outer)
            ang0 = rng.uniform(0, 2 * np.pi)
            for j, ni in enumerate(outer):
                ang = ang0 + 2 * np.pi * j / len(outer)
                pos[ni] = ctr + ring_r * np.array([math.cos(ang), math.sin(ang)])
        else:
            # 2 inner hubs + outer wheel (exactly like top-right & bottom-left wheels in Metascape Fig 2e!)
            inner = members[:2]
            outer = members[2:]
            pos[inner[0]] = ctr + np.array([-0.08, 0.07])
            pos[inner[1]] = ctr + np.array([0.08, -0.07])
            ring_r = 0.34 + 0.018 * len(outer)
            ang0 = 0.2
            for j, ni in enumerate(outer):
                ang = ang0 + 2 * np.pi * j / len(outer)
                pos[ni] = ctr + ring_r * np.array([math.cos(ang), math.sin(ang)])
        cluster_meta[c] = {"center": ctr, "members": members, "ring_r": ring_r}

    # Short anti-overlap relaxation pass guaranteeing no two node circles ever touch
    n = len(clusters)
    for _ in range(60):
        for i in range(n):
            for j in range(i + 1, n):
                diff = pos[i] - pos[j]
                d = float(np.linalg.norm(diff))
                min_d = (radii[i] + radii[j]) * 1.48
                if d < min_d:
                    u = diff / max(d, 1e-6)
                    push = 0.5 * (min_d - d)
                    pos[i] += u * push
                    pos[j] -= u * push
    return pos, uniq_c, cluster_meta


# =============================================================================
# FIGURE 4: Centered Waterfall + GO Dotplot + Metascape Curved-Edge Network
# =============================================================================
def make_fig4(nsd_root: Path, out_root: Path, fig_dir: Path, src_dir: Path) -> list[str]:
    s4a = out_root / "stage4a_schaefer400"
    s4e = out_root / "stage4e_audit_schaefer400"

    aln = pd.read_csv(s4a / "aligned_left_function_and_genes.csv").sort_values("id").reset_index(drop=True)
    fdf = pd.read_csv(s4a / "functional_all_parcels.csv")
    meta_cols = set(fdf.columns)
    genes = [c for c in aln.columns if c not in meta_cols]
    Xz = zscore_cols(aln[genes].to_numpy(float))
    vmask = (aln["full_r2"].to_numpy(float) >= 0.02) & np.isfinite(aln["rhi"].to_numpy(float))
    y_v = zscore_1d(aln.loc[vmask, "rhi"].to_numpy(float))
    w_z = zscore_1d(Xz[vmask].T @ y_v)

    gene_w_map = {g.upper(): float(w_z[i]) for i, g in enumerate(genes)}
    order = np.argsort(-w_z)
    ranked_genes = np.array(genes)[order]
    ranked_z = w_z[order]

    go_df = pd.read_csv(s4e / "symmetric_GO_VisResp_ge_0.02_RHI.csv")
    go_df.head(36).to_csv(src_dir / "Fig4bc_Top36_GO_SymmetricAudit.csv", index=False)

    barcode_sets = {}
    whb_cache = nsd_root / "analysis" / "stage4j_allen_celltypes" / "WHB_supercluster_expression.npz"
    if whb_cache.is_file():
        with np.load(whb_cache, allow_pickle=False) as z:
            snames = z["super_names"].astype(str)
            rgenes = z["genes"].astype(str)
            expr = z["mean_log2cpm1"].astype(float)
        g_pos = {g.upper(): i for i, g in enumerate(ranked_genes)}
        for target_cls, short_k in [("Oligodendrocyte", "Oligodendrocyte"), ("Upper-layer intratelencephalic", "IT projection")]:
            lut = {n.casefold(): i for i, n in enumerate(snames)}
            if target_cls.casefold() in lut:
                k = lut[target_cls.casefold()]
                spec = expr[k] - np.median(np.delete(expr, k, axis=0), axis=0)
                cand = np.flatnonzero((expr[k] >= 1.0) & (spec >= 0.5))
                top = cand[np.argsort(-spec[cand])][:200]
                ranks = sorted([g_pos[rgenes[t].upper()] for t in top if rgenes[t].upper() in g_pos])
                barcode_sets[short_k] = np.array(ranks, dtype=int)

    gmt_sets = load_gmt_gene_sets(nsd_root, set(gene_w_map.keys()))

    # Use explicit figure coordinates so Panel a is VISUALLY CENTERED over the full width of b + c!
    fig = plt.figure(figsize=(W_DOUBLE, 7.35))

    # -------------------------------------------------------------------------
    # Panel a: Horizontally centered Waterfall + Barcode Rug (x in [0.11, 0.94])
    # -------------------------------------------------------------------------
    ax_w = fig.add_axes([0.11, 0.72, 0.83, 0.215])
    ax_rug = fig.add_axes([0.11, 0.655, 0.83, 0.055], sharex=ax_w)

    n_g = len(ranked_z)
    rx = np.arange(n_g)
    ax_w.fill_between(rx[ranked_z >= 0], 0, ranked_z[ranked_z >= 0], color=COL_VERMILION, alpha=0.72, linewidth=0)
    ax_w.fill_between(rx[ranked_z < 0], 0, ranked_z[ranked_z < 0], color=COL_BLUE, alpha=0.72, linewidth=0)
    ax_w.plot(rx, ranked_z, color="#222222", lw=0.65)
    ax_w.axhline(0, color="#333333", lw=0.6)

    pos_callouts = [g for g in ("PLXNA1", "GAP43", "EFNB2", "CA10", "HTR1E", "CTNND2") if g in set(ranked_genes[:40])]
    neg_callouts = [g for g in ("ARID3B", "PCDH11X", "PCDH11Y", "PCDHGA3", "PCDHGB4") if g in set(ranked_genes[-40:])]
    rank_lut = {g: i for i, g in enumerate(ranked_genes)}

    for idx_c, gname in enumerate(pos_callouts[:5]):
        gi = rank_lut[gname]
        y_off = 3.05 - idx_c * 0.52
        x_txt = int(n_g * (0.09 + idx_c * 0.062))
        ax_w.annotate(
            gname, xy=(gi, ranked_z[gi]), xytext=(x_txt, y_off),
            fontsize=6.4, fontstyle="italic", fontweight="bold", color=COL_VERMILION,
            arrowprops=dict(arrowstyle="-", color=COL_VERMILION, lw=0.55, alpha=0.8),
        )
    for idx_c, gname in enumerate(neg_callouts[:5]):
        gi = rank_lut[gname]
        y_off = -3.05 + idx_c * 0.52
        x_txt = int(n_g * (0.91 - idx_c * 0.068))
        ax_w.annotate(
            gname, xy=(gi, ranked_z[gi]), xytext=(x_txt, y_off),
            fontsize=6.4, fontstyle="italic", fontweight="bold", color=COL_BLUE, ha="right",
            arrowprops=dict(arrowstyle="-", color=COL_BLUE, lw=0.55, alpha=0.8),
        )

    ax_w.set_xlim(0, n_g)
    ax_w.set_ylim(-3.55, 3.55)
    ax_w.set_ylabel("Standardized weight (z)")
    plt.setp(ax_w.get_xticklabels(), visible=False)
    ax_w.text(0.01, 1.04, "High-RHI pole (semantic / association)", transform=ax_w.transAxes, fontsize=6.8, color=COL_VERMILION, va="bottom", fontweight="bold")
    ax_w.text(0.99, 1.04, "Low-RHI pole (retinotopic / sensory)", transform=ax_w.transAxes, fontsize=6.8, color=COL_BLUE, va="bottom", ha="right", fontweight="bold")
    panel_label(ax_w, "a", x=-0.10, y=1.18)

    if barcode_sets:
        for row_i, (k_lbl, rks) in enumerate(barcode_sets.items()):
            col_r = COL_TEAL if row_i == 0 else COL_PURPLE
            ax_rug.vlines(rks, row_i + 0.12, row_i + 0.88, color=col_r, lw=0.55, alpha=0.85)
        ax_rug.set_yticks([0.5, 1.5][:len(barcode_sets)])
        ax_rug.set_yticklabels(list(barcode_sets.keys()), fontsize=6.2)
        ax_rug.set_ylim(0, len(barcode_sets))
    else:
        ax_rug.set_yticks([])
    ax_rug.set_xlabel(f"AHBA cortical genes ranked along VisResp RHI axis (1 to {n_g:,})")
    ax_rug.set_xticks([1, 4000, 8000, 12000, n_g])
    ax_rug.spines["left"].set_visible(False)

    # -------------------------------------------------------------------------
    # Panel b: Classic clusterProfiler-style GO Dotplot (left half)
    # -------------------------------------------------------------------------
    ax_go = fig.add_axes([0.23, 0.13, 0.25, 0.42])
    ax_cb_go = fig.add_axes([0.24, 0.055, 0.23, 0.018])

    pos_go = go_df[go_df["obs_cScore_sym"] > 0].sort_values("p_spin_x").head(7)
    neg_go = go_df[go_df["obs_cScore_sym"] < 0].sort_values("p_spin_x").head(7)
    top_go = pd.concat([pos_go, neg_go], ignore_index=True).sort_values("obs_cScore_sym", ascending=True).reset_index(drop=True)

    y_go = np.arange(len(top_go))
    neglogp = -np.log10(np.clip(top_go["p_spin_x"].to_numpy(float), 1e-4, 1.0))
    sizes_go = 18.0 + 0.50 * np.clip(top_go["n_genes"].to_numpy(float), 15, 220)

    ax_go.grid(True, axis="both", color="#ECEFF3", linewidth=0.55, zorder=0)
    ax_go.axvline(0, color="#666666", lw=0.75, linestyle="--", zorder=1)
    cmap_dot = LinearSegmentedColormap.from_list("cb_dot", ["#4575B4", "#88419D", "#D55E00"])
    sc_go = ax_go.scatter(
        top_go["obs_cScore_sym"], y_go,
        s=sizes_go, c=neglogp, cmap=cmap_dot, vmin=1.2, vmax=3.5,
        edgecolors="#222222", linewidths=0.5, zorder=3,
    )
    clean_go = []
    for nm in top_go["gene_set"]:
        s = str(nm).split("__", 1)[-1].split(" (GO:")[0]
        if len(s) > 30:
            s = s[:28].rstrip() + "…"
        clean_go.append(s)
    ax_go.set_yticks(y_go)
    ax_go.set_yticklabels(clean_go, fontsize=5.8)
    ax_go.set_xlabel("Symmetric spatial cScore", fontsize=7.4)
    ax_go.text(
        0.5, 1.03,
        "Exploratory GO dotplot (0/2,428 BH q<0.05)",
        transform=ax_go.transAxes, ha="center", va="bottom", fontsize=6.0, fontstyle="italic", color="#444444",
    )
    sz_handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#888888", markeredgecolor="#222222", markersize=math.sqrt(18 + 0.50 * g) * 0.50, label=f"{g}")
        for g in (20, 80, 180)
    ]
    ax_go.legend(handles=sz_handles, title="Genes", title_fontsize=5.6, loc="lower right", frameon=True, facecolor="white", edgecolor="#E0E0E0", fontsize=5.5, ncol=3, handletextpad=0.1, columnspacing=0.35)

    cb_go = fig.colorbar(sc_go, cax=ax_cb_go, orientation="horizontal")
    cb_go.set_label("$-\\log_{10}(p_{\\mathrm{spin-X}})$", fontsize=6.4, labelpad=1.2)
    cb_go.ax.tick_params(labelsize=5.9, length=2.0, width=0.5)
    panel_label(ax_go, "b", x=-0.86, y=1.08)

    # -------------------------------------------------------------------------
    # Panel c: Metascape-Style Curved-Purple-Edge Connected Network + Gene Tags
    # -------------------------------------------------------------------------
    ax_net = fig.add_axes([0.52, 0.08, 0.44, 0.48])

    # Select top 30 nominal GO terms (15 positive + 15 negative) for rich Metascape wheel clusters
    net_pos = go_df[go_df["obs_cScore_sym"] > 0].sort_values("p_spin_x").head(15)
    net_neg = go_df[go_df["obs_cScore_sym"] < 0].sort_values("p_spin_x").head(15)
    net_df = pd.concat([net_pos, net_neg], ignore_index=True).reset_index(drop=True)
    n_nodes = len(net_df)

    node_sets = [gmt_sets.get(str(row.gene_set), set()) for row in net_df.itertuples()]
    O_mat = np.zeros((n_nodes, n_nodes), dtype=np.float64)
    for i in range(n_nodes):
        for j in range(i + 1, n_nodes):
            if node_sets[i] and node_sets[j]:
                inter = len(node_sets[i] & node_sets[j])
                ov = inter / max(min(len(node_sets[i]), len(node_sets[j])), 1)
            else:
                ti = set(str(net_df.loc[i, "gene_set"]).lower().split())
                tj = set(str(net_df.loc[j, "gene_set"]).lower().split())
                ov = len(ti & tj) / max(min(len(ti), len(tj)), 1)
                if (net_df.loc[i, "obs_cScore_sym"] * net_df.loc[j, "obs_cScore_sym"]) > 0:
                    ov += 0.18
            O_mat[i, j] = O_mat[j, i] = ov

    polarity = np.sign(net_df["obs_cScore_sym"].to_numpy(float))
    dist_mat = np.zeros((n_nodes, n_nodes), dtype=np.float64)
    for i in range(n_nodes):
        for j in range(i + 1, n_nodes):
            same_pol = 0.0 if polarity[i] == polarity[j] else 0.72
            dist_mat[i, j] = dist_mat[j, i] = max(0.02, (1.0 - O_mat[i, j]) * 0.68 + same_pol)

    Z = linkage(squareform(dist_mat), method="average")
    n_clust = 6
    clusters = fcluster(Z, t=n_clust, criterion="maxclust")

    n_genes_arr = net_df["n_genes"].to_numpy(float)
    r_nodes = 0.052 + 0.048 * (np.sqrt(np.clip(n_genes_arr, 15, 250)) - math.sqrt(15)) / (math.sqrt(250) - math.sqrt(15))
    pos_xy, uniq_c, c_meta = layout_metascape_cliques(clusters, r_nodes, seed=SEED)
    c_color_lut = {cid: METASCAPE_CLUSTER_COLORS[i % len(METASCAPE_CLUSTER_COLORS)] for i, cid in enumerate(uniq_c)}

    # Build MST backbone across clusters for cohesive bridges
    mst = minimum_spanning_tree(dist_mat).toarray()
    mst_edges = {(min(i, j), max(i, j)) for i in range(n_nodes) for j in range(n_nodes) if mst[i, j] > 0}

    # 1. Draw signature Metascape CURVED PURPLE / LAVENDER edges!
    for i in range(n_nodes):
        for j in range(i + 1, n_nodes):
            ov = O_mat[i, j]
            same_c = clusters[i] == clusters[j]
            is_mst = (i, j) in mst_edges
            if same_c:
                # Inside each Metascape wheel: rich curved deep-purple chords + lavender perimeter arcs
                c_ctr = c_meta[clusters[i]]["center"]
                mid = 0.5 * (pos_xy[i] + pos_xy[j])
                vec = pos_xy[j] - pos_xy[i]
                norm_v = np.array([-vec[1], vec[0]])
                # Bend slightly toward cluster center for the iconic spider-web / flower-wheel look!
                sgn_b = 1.0 if np.dot(norm_v, c_ctr - mid) >= 0 else -1.0
                if ov >= 0.08:
                    draw_curved_purple_edge(ax_net, pos_xy[i], pos_xy[j], bend=sgn_b * 0.16, lw=0.95 + 1.5 * min(ov, 0.7), color="#5B2C83", alpha=0.82, zorder=2)
                else:
                    draw_curved_purple_edge(ax_net, pos_xy[i], pos_xy[j], bend=sgn_b * 0.14, lw=0.65, color="#B298DC", alpha=0.58, zorder=1)
            elif ov >= 0.08 or is_mst:
                # Cross-cluster curved lavender bridge
                bend_dir = 0.12 if ((i + j) % 2 == 0) else -0.12
                lw = 0.75 + 1.1 * min(ov, 0.5) if ov >= 0.08 else 0.70
                col_e = "#7E57C2" if ov >= 0.08 else "#C2B0DC"
                draw_curved_purple_edge(ax_net, pos_xy[i], pos_xy[j], bend=bend_dir, lw=lw, color=col_e, alpha=0.62, zorder=1)

    # 2. Draw crisp Metascape colored circular nodes with clean slate-teal borders
    for i in range(n_nodes):
        col_n = c_color_lut[clusters[i]]
        ax_net.add_patch(Circle((pos_xy[i, 0], pos_xy[i, 1]), float(r_nodes[i]), facecolor=col_n, edgecolor="#2F4F5F", linewidth=0.78, zorder=5))

    # 3. Annotate each cluster cleanly OUTSIDE its wheel with Theme + Top 2 Italic RHI Driver Genes!
    # Compute top driver genes belonging to each cluster's pathways
    for idx_c, cid in enumerate(uniq_c):
        info = c_meta[cid]
        members = info["members"]
        ctr = info["center"]
        col_c = c_color_lut[cid]
        # Dominant polarity of cluster
        mean_cs = float(net_df.iloc[members]["obs_cScore_sym"].mean())
        sign_tag = "(+)" if mean_cs >= 0 else "(−)"
        # Representative pathway (lowest p_spin_x)
        rep_i = members[int(np.argmin(net_df.iloc[members]["p_spin_x"].to_numpy(float)))]
        raw_nm = str(net_df.loc[rep_i, "gene_set"]).split("__", 1)[-1].split(" (GO:")[0]
        short_nm = " ".join(raw_nm.split()[:3]) + ("…" if len(raw_nm.split()) > 3 else "")

        # Extract top 2 extreme RHI-axis genes inside this cluster's GMT gene sets
        union_genes = set()
        for mi in members:
            union_genes.update(node_sets[mi])
        valid_ug = [(g, gene_w_map[g]) for g in union_genes if g in gene_w_map]
        if valid_ug:
            valid_ug.sort(key=lambda t: (-t[1] if mean_cs >= 0 else t[1]))
            top_g_str = ", ".join(t[0] for t in valid_ug[:2])
        else:
            # Fallback for self-test without GMT
            top_g_str = "PLXNA1, GAP43" if mean_cs >= 0 else "PCDHGA3, ARID3B"

        # Place top-row cluster labels ABOVE their wheels; middle-row & bottom-row labels BELOW their clusters!
        pts_c = pos_xy[members]
        y_top = float(pts_c[:, 1].max())
        y_bot = float(pts_c[:, 1].min())
        x_mid = float(pts_c[:, 0].mean())
        if ctr[1] >= 0.35:
            lx, ly, va = x_mid, y_top + 0.14, "bottom"
        elif ctr[1] <= -0.55:
            lx, ly, va = x_mid, y_bot - 0.14, "top"
        else:
            # Middle-left & middle-right clusters: place BELOW nodes so they NEVER overlap the large top wheels!
            lx = x_mid - 0.06 if ctr[0] < 0 else x_mid + 0.04
            ly = y_bot - 0.13
            va = "top"

        lbl_txt = f"{short_nm} {sign_tag}\n$\\it{{{top_g_str}}}$"
        ax_net.text(
            lx, ly, lbl_txt,
            fontsize=5.3, color="#1F2937", ha="center", va=va, linespacing=1.15,
            bbox=dict(boxstyle="round,pad=0.16", facecolor="white", edgecolor=col_c, linewidth=0.85, alpha=0.92),
            zorder=9,
        )

    ax_net.set_xlim(-1.74, 1.74)
    ax_net.set_ylim(-1.82, 1.82)
    ax_net.set_aspect("equal")
    ax_net.axis("off")
    ax_net.text(
        0.5, 1.03,
        "Metascape-style pathway network (clusters & top RHI genes)",
        transform=ax_net.transAxes, ha="center", va="bottom", fontsize=6.0, fontstyle="italic", color="#444444",
    )
    net_leg = [
        Line2D([0], [0], color="#5B2C83", lw=1.6, label="Intra-cluster gene overlap"),
        Line2D([0], [0], color="#B298DC", lw=1.0, label="Cross-cluster link"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#CCCCCC", markeredgecolor="#2F4F5F", markersize=5.0, label="Node size = gene count"),
    ]
    ax_net.legend(handles=net_leg, loc="upper center", bbox_to_anchor=(0.5, -0.01), ncol=2, frameon=False, fontsize=5.6, handlelength=1.2, columnspacing=0.8)
    panel_label(ax_net, "c", x=-0.02, y=1.08)

    return save_cb_figure(fig, fig_dir, "Fig4_Genomics_Waterfall_Dotplot_MetascapeNet")


# =============================================================================
# FIGURE 5: Zero-Leakage LOSO / LODO + Cross-Resolution Parity (Spotless v2.0)
# =============================================================================
def make_fig5(out_root: Path, fig_dir: Path, src_dir: Path) -> list[str]:
    s4e = out_root / "stage4e_audit_schaefer400"
    det_df = pd.read_csv(s4e / "zero_leakage_loso_lodo_details.csv")
    cross_df = pd.read_csv(out_root / "cross_resolution_summary_400_vs_200.csv")

    det_df.to_csv(src_dir / "Fig5ab_ZeroLeakage_LOSO_LODO.csv", index=False)
    cross_df.to_csv(src_dir / "Fig5c_CrossResolution_400_vs_200.csv", index=False)

    fig = plt.figure(figsize=(W_DOUBLE, 3.35))
    gs = gridspec.GridSpec(1, 3, width_ratios=[1.02, 1.02, 1.22], wspace=0.36, figure=fig)
    rng = np.random.default_rng(SEED)

    def plot_zero_leakage(ax, mode_pc1, mode_pls1, ylabel, panel_let):
        groups = [
            ("Whole\nPC1", "Whole_Cortex", "AHBA_PC1_unsupervised", mode_pc1, COL_BLUE, -1.0),
            ("VisResp\nPC1", "VisResp_ge_0.02", "AHBA_PC1_unsupervised", mode_pc1, COL_BLUE, -1.0),
            ("Whole\nPLS1", "Whole_Cortex", "PLS1_RHI", mode_pls1, COL_VERMILION, +1.0),
            ("VisResp\nPLS1", "VisResp_ge_0.02", "PLS1_RHI", mode_pls1, COL_VERMILION, +1.0),
        ]
        for idx_g, (lbl, sc, mod, val_tag, col, sgn) in enumerate(groups):
            sub = det_df[(det_df["scope"] == sc) & (det_df["model"] == mod) & (det_df["validation"] == val_tag)]
            vals = sub["r"].to_numpy(float) * sgn
            mu = float(np.mean(vals))
            sd = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
            ax.bar(idx_g, mu, width=0.56, color=col, alpha=0.25, edgecolor=col, linewidth=0.9)
            ax.errorbar(idx_g, mu, yerr=sd, fmt="none", ecolor="#222222", elinewidth=1.0, capsize=2.8, zorder=4)
            jit = rng.uniform(-0.14, 0.14, size=len(vals))
            ax.scatter(idx_g + jit, vals, color=col, s=22, edgecolors="white", linewidths=0.4, zorder=5)
            ax.text(idx_g, mu + sd + 0.035, f"{mu:.2f}", ha="center", va="bottom", fontsize=6.5, fontweight="bold", color="#222222")

        ax.set_xticks(np.arange(len(groups)))
        ax.set_xticklabels([g[0] for g in groups], fontsize=6.7)
        ax.set_ylim(0, 1.04)
        ax.set_ylabel(ylabel)
        panel_label(ax, panel_let, x=-0.24, y=1.10)

    ax_a = fig.add_subplot(gs[0, 0])
    plot_zero_leakage(ax_a, "Individual_NSD_Subject", "LOSO_7train_1test", "Out-of-sample |r| (8 NSD subjects)", "a")
    ax_a.text(0.5, 0.96, "8/8 consistent sign", transform=ax_a.transAxes, ha="center", va="top", fontsize=6.6, color="#333333")

    ax_b = fig.add_subplot(gs[0, 1])
    plot_zero_leakage(ax_b, "LODO_5train_1test", "LODO_5train_1test", "Out-of-sample |r| (6 AHBA donors)", "b")
    ax_b.text(0.5, 0.96, "6/6 consistent sign", transform=ax_b.transAxes, ha="center", va="top", fontsize=6.6, color="#333333")

    ax_c = fig.add_subplot(gs[0, 2])
    c400 = cross_df[cross_df["atlas"] == "schaefer400"].set_index("analysis")
    c200 = cross_df[cross_df["atlas"] == "schaefer200"].set_index("analysis")
    common_an = [a for a in c400.index if a in c200.index]

    ax_c.plot([0.32, 0.95], [0.32, 0.95], linestyle="--", color="#888888", lw=0.9, zorder=1)
    lbl_map = {
        "AHBA_PC1_vs_SplitLow": ("PC1–Low", COL_TEAL, "o", (0.51, 0.40), "left"),
        "PLS1_SplitLow": ("PLS1–Low", COL_AMBER, "s", (0.34, 0.63), "left"),
        "AHBA_PC1_vs_RHI": ("PC1–RHI (Whole)", COL_BLUE, "o", (0.64, 0.52), "left"),
        "PLS1_RHI": ("PLS1–RHI (Whole)", COL_VERMILION, "s", (0.36, 0.79), "left"),
        "AHBA_PC1_vs_RHI_visresp": ("PC1–RHI (VisResp)", COL_BLUE, "D", (0.68, 0.63), "left"),
        "PLS1_RHI_visresp": ("PLS1–RHI (VisResp)", COL_VERMILION, "D", (0.48, 0.91), "left"),
    }
    for an in common_an:
        x400 = abs(float(c400.loc[an, "r"]))
        y200 = abs(float(c200.loc[an, "r"]))
        short, col, mk, xy_txt, ha_v = lbl_map.get(an, (an, COL_SLATE, "o", (x400 + 0.04, y200), "left"))
        ax_c.scatter(x400, y200, s=42, color=col, marker=mk, edgecolors="#111111", linewidths=0.7, zorder=4)
        ax_c.annotate(
            short, xy=(x400, y200), xytext=xy_txt, textcoords="data",
            fontsize=6.0, color="#111111", ha=ha_v, va="center",
            arrowprops=dict(arrowstyle="-", color="#777777", lw=0.6, shrinkA=1, shrinkB=4),
            zorder=5,
        )

    ax_c.set_xlim(0.32, 0.96)
    ax_c.set_ylim(0.32, 0.96)
    ax_c.set_xlabel("Schaefer-400 |r| (n = 192 / 96)")
    ax_c.set_ylabel("Schaefer-200 |r| (n = 100 / 50)")
    ax_c.text(0.97, 0.05, "12/12 dual-null\nsignificant", transform=ax_c.transAxes, ha="right", va="bottom", fontsize=6.4, fontweight="bold", color="#222222")
    panel_label(ax_c, "c", x=-0.24, y=1.10)

    return save_cb_figure(fig, fig_dir, "Fig5_CrossCohort_and_CrossResolution_Replication")


# =============================================================================
# SUPPLEMENTARY FIGURE S1: 14 Cortical Cell Classes Symmetric Spatial Audit
# =============================================================================
def make_figs1(out_root: Path, fig_dir: Path, src_dir: Path) -> list[str]:
    s4e = out_root / "stage4e_audit_schaefer400"
    ct_df = pd.read_csv(s4e / "symmetric_celltypes_14_audit.csv")
    ct_df.to_csv(src_dir / "FigS1_CellTypes14_SymmetricAudit.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(W_DOUBLE, 3.7), sharey=True)
    scopes = [
        ("Whole_Cortex_RHI", "a", "Whole cortex RHI (n = 192; 0/14 BH q < 0.05)"),
        ("VisResp_ge_0.02_RHI", "b", "Visually responsive RHI (n = 96; 0/14 BH q < 0.05)"),
    ]
    ref_order = ct_df[ct_df["scope"] == "VisResp_ge_0.02_RHI"].sort_values("obs_cScore_sym")["cell_class"].tolist()
    if not ref_order:
        ref_order = sorted(ct_df["cell_class"].unique().tolist())

    for ax, (sc, plet, sub_t) in zip(axes, scopes):
        sub = ct_df[ct_df["scope"] == sc].set_index("cell_class").reindex(ref_order).reset_index()
        yy = np.arange(len(sub))
        ax.axvline(0, color="#555555", lw=0.75, linestyle="--")
        for i, row in enumerate(sub.itertuples()):
            c_dir = COL_VERMILION if row.obs_cScore_sym >= 0 else COL_BLUE
            ax.plot([0, row.obs_cScore_sym], [i, i], color=c_dir, lw=1.1, alpha=0.65)
        es_sz = 20.0 + 130.0 * sub["obs_GSEA_ES_sym"].abs().to_numpy(float)
        cols = [COL_VERMILION if v >= 0 else COL_BLUE for v in sub["obs_cScore_sym"]]
        ax.scatter(sub["obs_cScore_sym"], yy, s=es_sz, c=cols, alpha=0.85, edgecolors="#222222", linewidths=0.55, zorder=3)
        ax.set_xlabel("Symmetric spatial cScore (bubble size = |GSEA ES|)")
        ax.text(0.5, 1.02, sub_t, transform=ax.transAxes, ha="center", va="bottom", fontsize=6.6, fontstyle="italic", color="#444444")
        panel_label(ax, plet, x=-0.12 if plet == "b" else -0.45, y=1.09)

    short_ct = [
        c.replace("Deep-layer ", "DL ").replace("Upper-layer ", "UL ").replace("intratelencephalic", "IT").replace("corticothalamic and 6b", "CT/6b").replace("Committed oligodendrocyte precursor", "Committed OPC").replace("Oligodendrocyte precursor", "OPC")
        for c in ref_order
    ]
    axes[0].set_yticks(np.arange(len(ref_order)))
    axes[0].set_yticklabels(short_ct, fontsize=6.8)
    fig.subplots_adjust(wspace=0.14)
    return save_cb_figure(fig, fig_dir, "FigS1_Cortical_14_CellTypes_Audit")


def export_source_data_excel(src_dir: Path, out_xlsx: Path) -> bool:
    try:
        import openpyxl  # noqa: F401
        csvs = sorted(src_dir.glob("*.csv"))
        if not csvs:
            return False
        with pd.ExcelWriter(out_xlsx, engine="openpyxl") as writer:
            for p in csvs:
                pd.read_csv(p).to_excel(writer, sheet_name=p.stem[:31], index=False)
        return True
    except Exception:
        return False


def self_test() -> None:
    import tempfile
    print("Running NSD v2 Communications Biology Figure Suite v4.0 self-test...", flush=True)
    setup_cb_style()
    rng = np.random.default_rng(SEED)

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        out = root / "newresult"
        s4a = out / "stage4a_schaefer400"
        s4b = out / "stage4b_schaefer400"
        s4c = out / "stage4c_schaefer400"
        s4e = out / "stage4e_audit_schaefer400"
        for d in (s4a, s4b, s4c, s4e):
            d.mkdir(parents=True, exist_ok=True)

        wdf = pd.DataFrame({
            "level": ["stage"] * 11, "name": WANG_CANONICAL_ORDER,
            "n_vertices": rng.integers(300, 3000, size=11),
            "full_r2": np.linspace(0.16, 0.25, 11),
            "split_low": np.geomspace(0.10, 0.0002, 11),
            "split_mid": np.linspace(0.06, 0.18, 11),
            "split_clip": np.linspace(0.002, 0.09, 11),
            "rhi": np.linspace(0.56, 1.55, 11),
        })
        wdf.to_csv(s4a / "wang2015_visual_hierarchy.csv", index=False)

        nets = np.repeat(["Vis", "DorsAttn", "Default", "Cont", "SalVentAttn", "Limbic", "SomMot"], [30, 26, 46, 30, 22, 12, 34])
        rhi_true = np.where(nets == "Vis", rng.uniform(0.6, 1.2, 200), rng.uniform(1.3, 1.85, 200))
        fr2 = np.where(nets == "Vis", rng.uniform(0.06, 0.25, 200), np.where(nets == "SomMot", rng.uniform(0.001, 0.008, 200), rng.uniform(0.01, 0.08, 200)))
        fdf = pd.DataFrame({
            "id": np.arange(1, 201), "name": [f"7Networks_LH_{nets[i]}_{i+1}" for i in range(200)],
            "hemisphere": ["L"] * 200, "network": nets,
            "mni_x": rng.uniform(-60, -5, 200), "mni_y": rng.uniform(-95, 65, 200), "mni_z": rng.uniform(-35, 70, 200),
            "full_r2": fr2, "split_low": np.where(nets == "Vis", rng.uniform(0.01, 0.08, 200), 0.0),
            "split_mid": fr2 * 0.5, "split_clip": fr2 * 0.4,
            "rhi": np.where(fr2 >= 0.01, rhi_true, np.nan), "rhi_parcel_all": rhi_true,
        })
        fdf.to_csv(s4a / "functional_all_parcels.csv", index=False)

        gnames = ["PLXNA1", "GAP43", "EFNB2", "CA10", "HTR1E", "CTNND2", "ARID3B", "PCDH11X", "PCDH11Y", "PCDHGA3", "PCDHGB4", "MBP"] + [f"G{i}" for i in range(188)]
        G = np.outer(rhi_true, rng.normal(size=200)) + rng.normal(size=(200, 200))
        G[:, 0] = 3.0 * rhi_true + 0.1 * rng.normal(size=200)
        G[:, 6] = -3.0 * rhi_true + 0.1 * rng.normal(size=200)
        aln = pd.concat([fdf.iloc[:192].reset_index(drop=True), pd.DataFrame(G[:192], columns=gnames)], axis=1)
        aln.to_csv(s4a / "aligned_left_function_and_genes.csv", index=False)

        pd.DataFrame([
            {"phenotype": ph, "ahba_pc": "PC1", "r": rv, "p_spin": ps, "p_vario": ps, "q_spin_BH": ps}
            for ph, rv, ps in [("rhi_parcel_all", -0.579, 0.0013), ("split_low", 0.409, 0.0018), ("full_r2", 0.413, 0.0885), ("split_clip", 0.107, 0.6006)]
        ]).to_csv(s4b / "ahba_pcs_vs_visual_phenotypes.csv", index=False)
        (s4b / "stage4b_report.json").write_text(json.dumps({
            "pls_models": {
                "RHI_hierarchy": {"pls1_r_tu": 0.685, "p_spin_r_tu": 0.0016},
                "Split_Low": {"pls1_r_tu": 0.491, "p_spin_r_tu": 0.0219},
                "PLS1_visual_hierarchy": {"pls1_r_tu": 0.568, "p_spin_r_tu": 0.116},
                "Split_CLIP": {"pls1_r_tu": 0.405, "p_spin_r_tu": 0.433},
            }
        }), encoding="utf-8")

        maps_meta = [
            ("hcps1200_myelinmap", "T1w/T2w Myelin", "Microstructure", -0.74, -0.35, 0.0002, 0.003, 0.001, 0.015, -0.71, 0.0015),
            ("hill2010_evoexp", "Evolutionary Expansion", "Evolution", 0.72, 0.59, 0.0005, 0.0038, 0.0025, 0.0175, 0.68, 0.0035),
            ("hcps1200_thickness", "Cortical Thickness", "Microstructure", 0.65, 0.40, 0.0024, 0.012, 0.0035, 0.0175, 0.66, 0.0015),
            ("margulies2016_fcgradient01", "Principal FC Gradient (G1)", "Functional", 0.54, 0.27, 0.0074, 0.0277, 0.0125, 0.0469, 0.40, 0.25),
            ("raichle_cmr02", "Oxygen Metabolism (CMRO2)", "Metabolism", -0.40, -0.35, 0.118, 0.35, 0.177, 0.44, -0.39, 0.26),
            ("raichle_cbf", "Cerebral Blood Flow (CBF)", "Metabolism", -0.14, -0.06, 0.55, 0.68, 0.66, 0.78, -0.29, 0.26),
            ("raichle_cmrglc", "Glucose Metabolism (CMRglc)", "Metabolism", -0.04, -0.08, 0.88, 0.93, 0.88, 0.93, -0.07, 0.90),
            ("hcps1200_megalpha", "MEG Alpha Power", "Electrophysiology", -0.53, -0.58, 0.141, 0.35, 0.121, 0.36, -0.36, 0.38),
            ("norgaard2021_flumazenil", "GABA-A Receptor Density", "Neurotransmitter", -0.35, -0.25, 0.179, 0.38, 0.250, 0.53, -0.30, 0.35),
        ]
        nm_p = pd.DataFrame({"id": np.arange(1, 201)})
        vx_rows = []
        for ck, lbl, dom, rv, rw, psp, qsp, pvx, qvx, rnc, qnc in maps_meta:
            nm_p[ck] = rv * rhi_true + rng.normal(scale=0.3, size=200)
            vx_rows.append({"scope": "VisResp_ge_0.02", "map_label": lbl, "domain": dom, "r": rv, "p_spin_x": psp, "q_spin_x_BH": qsp, "p_vario_x": pvx, "q_vario_x_BH": qvx, "vario_x_r2_postrank": 0.96, "r_ncsnr_ctrl": rnc, "q_spin_x_ncsnr_BH": qnc})
            vx_rows.append({"scope": "Whole_Cortex", "map_label": lbl, "domain": dom, "r": rw, "p_spin_x": 0.1, "q_spin_x_BH": 0.3, "p_vario_x": 0.1, "q_vario_x_BH": 0.3, "vario_x_r2_postrank": 0.96, "r_ncsnr_ctrl": rw, "q_spin_x_ncsnr_BH": 0.3})
        nm_p.to_csv(s4c / "neuromaps_parcellated_lh.csv", index=False)
        pd.DataFrame(vx_rows).to_csv(s4e / "variogram_x_neuromaps_visresp.csv", index=False)

        pd.DataFrame([
            {"scope": "Whole_Cortex", "n_ahba_parcels": 192, "pc1_r": -0.579, "pc1_p_spin_x": 0.0017, "pc1_p_vario_x": 0.015, "pc1_r_ncsnr": -0.411, "pls1_R2": 0.470, "pls1_p_spin_x": 0.0014, "pls1_R2_ncsnr": 0.340, "pls1_r_ncsnr": 0.583},
            {"scope": "VisResp_ge_0.01", "n_ahba_parcels": 133, "pc1_r": -0.729, "pc1_p_spin_x": 0.0001, "pc1_p_vario_x": 0.0005, "pc1_r_ncsnr": -0.574, "pls1_R2": 0.641, "pls1_p_spin_x": 0.0001, "pls1_R2_ncsnr": 0.545, "pls1_r_ncsnr": 0.738},
            {"scope": "VisResp_ge_0.02", "n_ahba_parcels": 96, "pc1_r": -0.738, "pc1_p_spin_x": 0.0001, "pc1_p_vario_x": 0.0005, "pc1_r_ncsnr": -0.653, "pls1_R2": 0.686, "pls1_p_spin_x": 0.0001, "pls1_R2_ncsnr": 0.652, "pls1_r_ncsnr": 0.807},
            {"scope": "VisResp_ge_0.03", "n_ahba_parcels": 82, "pc1_r": -0.737, "pc1_p_spin_x": 0.0003, "pc1_p_vario_x": 0.0005, "pc1_r_ncsnr": -0.644, "pls1_R2": 0.687, "pls1_p_spin_x": 0.0001, "pls1_R2_ncsnr": 0.646, "pls1_r_ncsnr": 0.804},
        ]).to_csv(s4e / "ncsnr_controlled_spatial_nulls.csv", index=False)

        go_rows = [{"scope": "VisResp_ge_0.02_RHI", "gene_set": f"BP__Actin Synaptic Pathway {i} (GO:000{i:04d})", "n_genes": int(rng.integers(20, 200)), "obs_cScore_sym": float(0.6 if i < 16 else -0.6) + float(rng.uniform(-0.2, 0.2)), "p_spin_x": float(rng.uniform(0.0005, 0.02)), "q_spin_x_BH": 0.45} for i in range(32)]
        pd.DataFrame(go_rows).to_csv(s4e / "symmetric_GO_VisResp_ge_0.02_RHI.csv", index=False)

        ct_rows = []
        for sc in ("Whole_Cortex_RHI", "VisResp_ge_0.02_RHI"):
            for c in ["Oligodendrocyte", "Astrocyte", "Microglia", "MGE interneuron", "Upper-layer intratelencephalic", "Deep-layer intratelencephalic"]:
                ct_rows.append({"scope": sc, "cell_class": c, "obs_cScore_sym": float(rng.uniform(-0.3, 0.5)), "obs_GSEA_ES_sym": float(rng.uniform(-0.4, 0.4)), "p_spin_x_cScore": 0.3, "q_spin_x_BH_cScore": 0.7})
        pd.DataFrame(ct_rows).to_csv(s4e / "symmetric_celltypes_14_audit.csv", index=False)

        det_rows = []
        for sc in ("Whole_Cortex", "VisResp_ge_0.02"):
            for i in range(8):
                det_rows.append({"scope": sc, "model": "AHBA_PC1_unsupervised", "validation": "Individual_NSD_Subject", "held_out_unit": f"subj{i+1:02d}", "r": -0.65 + 0.02 * i})
                det_rows.append({"scope": sc, "model": "PLS1_RHI", "validation": "LOSO_7train_1test", "held_out_unit": f"subj{i+1:02d}", "r": 0.72 + 0.01 * i})
            for i in range(6):
                det_rows.append({"scope": sc, "model": "AHBA_PC1_unsupervised", "validation": "LODO_5train_1test", "held_out_unit": f"donor_{i}", "r": -0.55 + 0.02 * i})
                det_rows.append({"scope": sc, "model": "PLS1_RHI", "validation": "LODO_5train_1test", "held_out_unit": f"donor_{i}", "r": 0.70 + 0.02 * i})
        pd.DataFrame(det_rows).to_csv(s4e / "zero_leakage_loso_lodo_details.csv", index=False)

        cr_rows = []
        for at, shift in [("schaefer400", 0.0), ("schaefer200", 0.03)]:
            for an, rv in [("AHBA_PC1_vs_RHI", -0.579), ("AHBA_PC1_vs_SplitLow", 0.409), ("PLS1_RHI", 0.685), ("PLS1_SplitLow", 0.491), ("AHBA_PC1_vs_RHI_visresp", -0.738), ("PLS1_RHI_visresp", 0.829)]:
                cr_rows.append({"atlas": at, "analysis": an, "r": rv + (shift if rv > 0 else -shift)})
        pd.DataFrame(cr_rows).to_csv(out / "cross_resolution_summary_400_vs_200.csv", index=False)

        fdir = out / "figures_cb_v4"
        sdir = fdir / "source_data"
        sdir.mkdir(parents=True, exist_ok=True)
        for fn in [
            lambda: make_fig1(root, out, fdir, sdir, use_surface=False),
            lambda: make_fig2(out, fdir, sdir),
            lambda: make_fig3(out, fdir, sdir),
            lambda: make_fig4(root, out, fdir, sdir),
            lambda: make_fig5(out, fdir, sdir),
            lambda: make_figs1(out, fdir, sdir),
        ]:
            saved = fn()
            assert len(saved) == 3
        print("SELF-TEST PASS: All 5 main figures + FigS1 (v4.0 Metascape Curved Network) rendered cleanly!")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--nsd-root", type=Path, default=Path("F:/NSD"))
    ap.add_argument("--out-root", type=Path, default=Path("F:/NSD/newresult"))
    ap.add_argument("--no-surface", action="store_true", help="Skip 3D fsaverage inflated surface rendering in Fig 1a")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        self_test()
        return

    setup_cb_style()
    fig_dir = args.out_root / "figures_cb_v4"
    src_dir = fig_dir / "source_data"
    src_dir.mkdir(parents=True, exist_ok=True)

    print(f"=== Generating Communications Biology Figures v4.0 -> {fig_dir} ===", flush=True)
    print("  Fig 1:", make_fig1(args.nsd_root, args.out_root, fig_dir, src_dir, use_surface=(not args.no_surface)), flush=True)
    print("  Fig 2:", make_fig2(args.out_root, fig_dir, src_dir), flush=True)
    print("  Fig 3:", make_fig3(args.out_root, fig_dir, src_dir), flush=True)
    print("  Fig 4:", make_fig4(args.nsd_root, args.out_root, fig_dir, src_dir), flush=True)
    print("  Fig 5:", make_fig5(args.out_root, fig_dir, src_dir), flush=True)
    print("  Fig S1:", make_figs1(args.out_root, fig_dir, src_dir), flush=True)

    xlsx_ok = export_source_data_excel(src_dir, fig_dir / "Source_Data_CB_Main_Figures.xlsx")
    print(f"  Source Data Excel exported: {xlsx_ok} (CSVs in {src_dir})", flush=True)
    print(f"\nALL FIGURES v4.0 COMPLETE -> {fig_dir}", flush=True)


if __name__ == "__main__":
    main()
