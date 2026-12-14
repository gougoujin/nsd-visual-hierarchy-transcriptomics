#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Draw the manuscript figures from local analysis tables and optional surface resources."""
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

from scipy.spatial.distance import squareform
import hashlib
import sys
import datetime

DATA = None
OPTIONS = None
NOTES = []
def note(msg):
    NOTES.append(msg)
    print("  " + msg, flush=True)

def frame(key):
    return pd.read_csv(DATA / (key+".csv"), encoding="utf-8-sig")

def check(ok, message):
    if not ok:
        raise ValueError(message)

def verify(got, expected, label, atol=1e-6):
    check(np.allclose(got,expected,rtol=0,atol=atol),f"{label}: {got} != {expected}")

def export(df, where, name):
    df.to_csv(where/(name+".csv"),index=False,encoding="utf-8-sig")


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
    names=[]
    for ext in OPTIONS.formats:
        path=fig_dir/(stem+"."+ext)
        kwargs={"pil_kwargs":{"compression":"tiff_lzw"}} if ext=="tif" else {}
        fig.savefig(path, dpi=300 if ext=="png" else 600, bbox_inches="tight",
                    pad_inches=0.065, facecolor="white", **kwargs)
        names.append(path.name)
    plt.close(fig)
    return names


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

    if OPTIONS.surface:
        surf_p=OPTIONS.surface
        sulc_p=OPTIONS.sulc or next((surf_p.parent/x for x in ["lh.sulc","sulc_left.gii.gz","sulc_left.gii"] if (surf_p.parent/x).is_file()),None)
    if surf_p is None:
        for base in [out_root/"atlases"/"nilearn",nsd_root/"atlases"/"nilearn",
                     Path.home()/"nilearn_data",out_root/"atlases"/"fsaverage"]:
            if not base.is_dir(): continue
            found=sorted(p for p in base.rglob("infl_left.gii*") if "fsaverage5" not in str(p) and "fsaverage6" not in str(p))
            if found:
                surf_p=found[0]
                sulc_p=next(iter(sorted(surf_p.parent.glob("sulc_left.gii*"))),None)
                break
    if surf_p is None:
        return None,None,None
    if OPTIONS.sulc: sulc_p=OPTIONS.sulc
    if not sulc_p:
        note("Sulcal background missing. Shading uses mesh normals.")
    try:
        coords, faces = _load_mesh_any(surf_p)
    except ModuleNotFoundError:
        if OPTIONS.require_local: raise
        note("Missing nibabel. Install nibabel for surface rendering.")
        return None,None,None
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
    gdir = out_root / "encoding" / "group_mean"
    if not (gdir/"lh.full.r2.npy").is_file():
        if not out_root.is_dir(): return {}
        hits=sorted(h.parent for h in out_root.rglob("lh.full.r2.npy") if h.parent.name=="group_mean")
        if len(hits)!=1: return {}
        gdir=hits[0]
    if n_verts!=163842 or not all((gdir/f).is_file() for f in needed.values()): return {}
    maps={k:np.load(gdir/f,allow_pickle=False).reshape(-1) for k,f in needed.items()}
    check(all(len(a)==n_verts and np.isfinite(a).any() for a in maps.values()),"Invalid Stage 3 vertex arrays")
    note("Fig1a: fsaverage with Stage 3 group vertices from group_mean")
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

    coords, faces, sulc = (load_fsaverage_lh_mesh_and_sulc(nsd_root, OPTIONS.out_root) if use_surface else (None, None, None))
    vmaps = load_group_vertex_maps(nsd_root, OPTIONS.out_root, lh, len(coords)) if coords is not None else {}
    surf_ok = (coords is not None) and (len(vmaps) == 4)

    if not surf_ok:
        note("Fig1a: parcel centroid view (MNI y/z), no vertex map used.")
        if OPTIONS.require_local: raise RuntimeError("Place lh.inflated and encoding/group_mean maps as described in README.")
        export(lh[["id","mni_y","mni_z","full_r2","split_low","split_clip","rhi"]],src_dir,"Fig1a_MNI_centroids")
    else:
        export(pd.DataFrame(dict(vertex=np.arange(len(coords)),**vmaps)),src_dir,"Fig1a_fsaverage_vertices")
    fig = plt.figure(figsize=(W_DOUBLE, 7.35 if surf_ok else 6.9))
    gs_outer = gridspec.GridSpec(2, 1, height_ratios=[1.22 if surf_ok else 0.98, 1.25], hspace=0.40 if surf_ok else 0.58, figure=fig)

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
    short_names = ["V1","V2","V3","hV4","V3A/B","LO1/2","VO1/2","PHC1/2","TO1/2","IPS0–5/SPL1","FEF"]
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
    ax_c1.text(6.45, 0.044, "$R^2 = 0.02$", fontsize=6.2, ha="right", color="#555555")
    ax_c1.set_ylabel("Parcel full $R^2$", fontsize=7.6)
    plt.setp(ax_c1.get_xticklabels(), visible=False)

    ax_c2.set_ylabel("Parcel RHI", fontsize=7.6)
    ax_c2.set_xticks(np.arange(len(net_order)))
    ax_c2.set_xticklabels(net_order, rotation=32, ha="right", fontsize=6.8)
    ax_c2.set_ylim(0.25, 2.08)
    ax_c2.annotate(
        "Low $R^2$\nsmall denominator",
        xy=(6, 1.74), xytext=(3.6, 0.72),
        fontsize=6.2, color=COL_BLUE, ha="center",
        arrowprops=dict(arrowstyle="->", color=COL_BLUE, lw=0.8, connectionstyle="arc3,rad=0.18"),
    )
    panel_label(ax_c1, "c", x=-0.22, y=1.18)

    return save_cb_figure(fig, fig_dir, "Fig1_Cortical_Visual_Hierarchy" if surf_ok else "Fig1_Parcel_View")


# =============================================================================
# FIGURE 2: Transcriptomic alignment
# =============================================================================
def make_fig2(out_root: Path, fig_dir: Path, src_dir: Path) -> list[str]:
    s4b = out_root / "stage4b_schaefer400"
    s4e = out_root / "stage4e_audit_schaefer400"

    pc_df = pd.read_csv(s4b / "ahba_pcs_vs_visual_phenotypes.csv")
    rep4b = json.loads((s4b / "stage4b_report.json").read_text(encoding="utf-8"))
    ncsnr_df = pd.read_csv(s4e / "ncsnr_controlled_spatial_nulls.csv")
    scores=frame("nsd_scores")
    y_vis=scores.rhi.to_numpy()
    pc1_vis=scores.ahba_pc1.to_numpy()
    t1_vis=scores.pls1_t1.to_numpy()
    nets_vis=scores.network.to_numpy()
    verify(np.corrcoef(y_vis,pc1_vis)[0,1],frame('nsd_400_pc1').iloc[0].r,'Figure 2b')
    verify(np.corrcoef(y_vis,t1_vis)[0,1]**2,ncsnr_df.loc[ncsnr_df.scope.eq('VisResp_ge_0.02'),'pls1_R2'].item(),'Figure 2c',.00006)
    export(scores,src_dir,'Fig2bc_PC1_PLS1')
    ncsnr_df.to_csv(src_dir / "Fig2d_NCSNR_threshold_sensitivity.csv", index=False)

    fig = plt.figure(figsize=(W_DOUBLE, 5.55))
    gs = gridspec.GridSpec(2, 2, hspace=0.36, wspace=0.32, figure=fig)

    ax_a = fig.add_subplot(gs[0, 0])
    vr02_row = ncsnr_df[ncsnr_df["scope"] == "VisResp_ge_0.02"].iloc[0]
    pc1_map = pc_df[pc_df["ahba_pc"] == "PC1"].set_index("phenotype")
    pls_m = rep4b["pls_models"]

    dissoc_items = [
        ("RHI (responsive)", abs(vr02_row["pc1_r"]), vr02_row["pc1_p_spin_x"] < 0.05, math.sqrt(vr02_row["pls1_R2"]), vr02_row["pls1_p_spin_x"] < 0.05),
        ("RHI (all sampled)", abs(pc1_map.loc["rhi_parcel_all", "r"]), pc1_map.loc["rhi_parcel_all", "p_spin"] < 0.05, pls_m["RHI_hierarchy"]["pls1_r_tu"], pls_m["RHI_hierarchy"]["p_spin_r_tu"] < 0.05),
        ("Split retinotopic", abs(pc1_map.loc["split_low", "r"]), pc1_map.loc["split_low", "p_spin"] < 0.05, pls_m["Split_Low"]["pls1_r_tu"], pls_m["Split_Low"]["p_spin_r_tu"] < 0.05),
        ("Split CLIP", abs(pc1_map.loc["split_clip", "r"]), pc1_map.loc["split_clip", "p_spin"] < 0.05, pls_m["Split_CLIP"]["pls1_r_tu"], pls_m["Split_CLIP"]["p_spin_r_tu"] < 0.05),
    ]
    export(pd.DataFrame(dissoc_items,columns=["target","pc1_abs_r","pc1_nominal_spin","fit_pls1_abs_r","pls1_nominal_spin"]),src_dir,"Fig2a_comparisons")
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
    ax_b.set_ylim(0.32, 2.48)
    ax_b.set_yticks([.5,1,1.5,2])
    ax_b.set_xlabel("AHBA PC1 score")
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
    ax_b.legend(handles=[v for v in leg_b_handles if v.get_label()], loc="upper center", frameon=False, fontsize=6.1, ncol=3, handletextpad=0.04, columnspacing=0.5,borderaxespad=.08)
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
    ax_c.set_xlabel("Fitted PLS1 score ($t_1$)")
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
    scope_lbls = ["All LH\n(n=192)", "$R^2\\geq 0.01$\n(n=133)", "$R^2\\geq 0.02$\n(n=96)", "$R^2\\geq 0.03$\n(n=82)"]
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
    ax_d.text(0.5, 0.95, "Threshold sensitivity", transform=ax_d.transAxes, ha="center", va="top", fontsize=6.7, color="#222222")
    ax_d.legend(loc="lower right", frameon=False, fontsize=6.1, ncol=1)
    panel_label(ax_d, "d", x=-0.18, y=1.10)

    return save_cb_figure(fig, fig_dir, "Fig2_Transcriptomic_Alignment")


# =============================================================================
# FIGURE 3: Compact Height + Larger Center Circle + Clean Outer Labels & Open Tick Corridor
# =============================================================================
def make_fig3(out_root: Path, fig_dir: Path, src_dir: Path) -> list[str]:
    s4a = out_root / "stage4a_schaefer400"
    s4c = out_root / "stage4c_schaefer400"
    nm_vx = frame("nsd_400_neuromaps_BH")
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
    ax_p.set_yticklabels(["", ".25", ".50", ".75"], fontsize=5.4, color="#555555")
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
            .replace("T1w/T2w Myelin", "T1w/T2w")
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

    source_lh = pd.read_csv(s4a/"functional_all_parcels.csv").query("hemisphere == 'L'")
    n_vis = int(((source_lh.full_r2 >= .02) & source_lh.rhi.notna()).sum())
    ax_p.text(0, 0, f"Resp.\nRHI\n(n = {n_vis})", ha="center", va="center", fontsize=6.1, fontweight="bold", color="#222222")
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
        sig_nc = row.q_spin_x_ncsnr_BH < 0.05 and row.q_vario_x_ncsnr_BH < 0.05
        ax_d.scatter(row.r_ncsnr_ctrl, i, s=19, marker="D", color="#111111" if sig_nc else "none", edgecolors="#111111", linewidths=0.6, alpha=0.88 if sig_nc else 0.42, zorder=5)

    clean_y = [
        lbl.replace(" Receptor Density", "").replace(" Transporter Density", "")
        .replace("Glucose Metabolism (CMRglc)", "CMRglc")
        .replace("Oxygen Metabolism (CMRO2)", "CMRO2")
        .replace("Cerebral Blood Flow (CBF)", "CBF")
        .replace("Principal FC Gradient (G1)", "FC Gradient G1")
        .replace("Intrinsic Neural Timescale", "MEG Timescale")
        .replace("Neurosynth Cognitive Axis", "Neurosynth")
        .replace("T1w/T2w Myelin","T1w/T2w ratio")
        for lbl in merged["map_label"]
    ]
    ax_d.set_yticks(yd)
    ax_d.set_yticklabels(clean_y, fontsize=6.5)
    ax_d.set_xlim(-0.88, 0.90)
    ax_d.set_xlabel("Spatial correlation (r) with RHI")
    leg_d = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor="white", markeredgecolor="#777777", markersize=4.2, label="All LH"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=COL_VERMILION, markeredgecolor="#111111", markersize=4.6, label="Responsive*"),
        Line2D([0], [0], marker="D", color="none", markerfacecolor="#111111", markeredgecolor="#111111", markersize=3.8, label="Adjusted*"),
    ]
    # Keep the key within the unoccupied right-hand region.
    ax_d.legend(
        handles=leg_d, loc="lower right", bbox_to_anchor=(1.01, 0.02),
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

        export(lh.loc[vmask,["id","name","rhi","network"]].merge(nm_p,on="id",validate="1:1"),src_dir,"Fig3cf_responsive_parcels")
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
            verify(np.corrcoef(xv,y_v)[0,1],row_st['r'],lbl,.00006)
            ax.set_ylim(0.1,2.03)
            # Panel c (Myelin, negative slope): bottom-left; Panels d-f (positive slopes): bottom-right
            pos_x, ha_t = (0.04, "left") if idx_p == 0 else (0.96, "right")
            ax.text(
                pos_x, 0.04,
                f"r = {row_st['r']:+.2f}\n$q_{{sp}}$={row_st['q_spin_x_BH']:.3f}\n$q_{{va}}$={row_st['q_vario_x_BH']:.3f}",
                transform=ax.transAxes, fontsize=6.0, va="bottom", ha=ha_t,
                bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="#DDDDDD", alpha=0.90),
            )
            ax.set_xlabel(lbl.replace("Principal FC Gradient (G1)", "FC gradient G1").replace("T1w/T2w Myelin","T1w/T2w ratio"), fontsize=7.0)
            if idx_p == 0:
                ax.set_ylabel("Responsive RHI", fontsize=7.4)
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
    s4e = out_root / "stage4e_audit_schaefer400"

    weights=frame('nsd_gene_weights')
    genes=weights.gene.astype(str).tolist()
    w_z=weights.z.to_numpy()
    export(weights.sort_values("z",ascending=False),src_dir,"Fig4a_gene_weights")
    gene_w_map = {g.upper(): float(w_z[i]) for i, g in enumerate(genes)}
    order = np.argsort(-w_z)
    ranked_genes = np.array(genes)[order]
    ranked_z = w_z[order]

    go_df = pd.read_csv(s4e / "symmetric_GO_VisResp_ge_0.02_RHI.csv")
    export(go_df,src_dir,"Fig4_GO_all")

    barcode_sets = {}
    whb_cache = nsd_root / "analysis" / "stage4j_allen_celltypes" / "WHB_supercluster_expression.npz"
    if whb_cache.is_file():
        with np.load(whb_cache, allow_pickle=False) as z:
            snames = z["super_names"].astype(str)
            rgenes = z["genes"].astype(str)
            expr = z["mean_log2cpm1"].astype(float)
        # Match the Stage 4E marker universe: shared genes, 14 classes and stable sorting.
        classes=pd.read_csv(s4e/"symmetric_celltypes_14_audit.csv")
        classes=classes.loc[classes.scope.eq("VisResp_ge_0.02_RHI")].set_index("cell_class")
        ix={n.casefold():i for i,n in enumerate(snames)}
        g_pos={g.upper():i for i,g in enumerate(ranked_genes)}
        common=np.array([g.upper() in g_pos for g in rgenes])
        subexpr=expr[np.ix_([ix[c.casefold()] for c in classes.index],np.flatnonzero(common))]
        for name,short in [("Oligodendrocyte","Oligodendrocyte"),("Upper-layer intratelencephalic","IT projection")]:
            j=classes.index.get_loc(name)
            spec=subexpr[j]-np.median(np.delete(subexpr,j,axis=0),axis=0)
            cand=np.flatnonzero((subexpr[j]>=1)&(spec>=.5))
            top=cand[np.argsort(-spec[cand],kind="mergesort")][:200]
            ranks=np.array(sorted(g_pos[g.upper()] for g in rgenes[common][top]),dtype=int)
            shared_z=ranked_z[[g_pos[g.upper()] for g in rgenes[common]]]
            verify(((ranked_z[ranks]-shared_z.mean())/shared_z.std(ddof=1)).mean(),classes.loc[name,"obs_cScore_sym"],"WHB coverage "+name,0.0002)
            barcode_sets[short]=ranks
        export(pd.concat([pd.DataFrame(dict(marker=k,gene=ranked_genes[v],rank=v+1)) for k,v in barcode_sets.items()]),src_dir,"Fig4a_markers")
    else:
        note("Fig4a: WHB cache absent, omitted the two marker tracks.")
        if OPTIONS.require_local: raise FileNotFoundError(whb_cache)
    gmt_sets = load_gmt_gene_sets(nsd_root, set(gene_w_map.keys()))

    # Use explicit figure coordinates so Panel a is VISUALLY CENTERED over the full width of b + c!
    fig = plt.figure(figsize=(W_DOUBLE, 7.35))

    # -------------------------------------------------------------------------
    # Panel a: Horizontally centered Waterfall + Barcode Rug (x in [0.11, 0.94])
    # -------------------------------------------------------------------------
    ax_w = fig.add_axes([0.11, 0.72, 0.83, 0.215])
    ax_rug = fig.add_axes([0.11, 0.655, 0.83, 0.055], sharex=ax_w)

    n_g = len(ranked_z)
    rx = np.arange(1,n_g+1)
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
            gname, xy=(gi+1, ranked_z[gi]), xytext=(x_txt, y_off),
            fontsize=6.4, fontstyle="italic", fontweight="bold", color=COL_VERMILION,
            arrowprops=dict(arrowstyle="-", color=COL_VERMILION, lw=0.55, alpha=0.8),
        )
    for idx_c, gname in enumerate(neg_callouts[:5]):
        gi = rank_lut[gname]
        y_off = -3.05 + idx_c * 0.52
        x_txt = int(n_g * (0.91 - idx_c * 0.068))
        ax_w.annotate(
            gname, xy=(gi+1, ranked_z[gi]), xytext=(x_txt, y_off),
            fontsize=6.4, fontstyle="italic", fontweight="bold", color=COL_BLUE, ha="right",
            arrowprops=dict(arrowstyle="-", color=COL_BLUE, lw=0.55, alpha=0.8),
        )

    ax_w.set_xlim(0, n_g)
    ax_w.set_ylim(-3.55, 3.55)
    ax_w.set_ylabel("Standardized weight (z)")
    plt.setp(ax_w.get_xticklabels(), visible=False)
    ax_w.text(0.01, 1.04, "Higher RHI", transform=ax_w.transAxes, fontsize=6.8, color=COL_VERMILION, va="bottom", fontweight="bold")
    ax_w.text(0.99, 1.04, "Lower RHI", transform=ax_w.transAxes, fontsize=6.8, color=COL_BLUE, va="bottom", ha="right", fontweight="bold")
    panel_label(ax_w, "a", x=-0.10, y=1.18)

    if barcode_sets:
        for row_i, (k_lbl, rks) in enumerate(barcode_sets.items()):
            col_r = COL_TEAL if row_i == 0 else COL_PURPLE
            ax_rug.vlines(rks+1, row_i + 0.12, row_i + 0.88, color=col_r, lw=0.55, alpha=0.85)
        ax_rug.set_yticks([0.5, 1.5][:len(barcode_sets)])
        ax_rug.set_yticklabels(list(barcode_sets.keys()), fontsize=6.2)
        ax_rug.set_ylim(0, len(barcode_sets))
    else:
        ax_rug.set_yticks([])
        ax_rug.set_visible(False)
        plt.setp(ax_w.get_xticklabels(), visible=True)
        ax_w.tick_params(labelbottom=True)
        ax_w.set_xlabel("Gene rank by standardized PLS1 weight")
        ax_w.set_position([.11,.68,.83,.248])
    ax_rug.set_xlabel(f"AHBA cortical genes ranked along Responsive RHI axis (1 to {n_g:,})")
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
    export(top_go,src_dir,"Fig4b_terms")
    neglogp = -np.log10(np.clip(top_go["p_spin_x"].to_numpy(float), 1e-4, 1.0))
    sizes_go = 18.0 + 0.50 * np.clip(top_go["n_genes"].to_numpy(float), 15, 220)

    ax_go.grid(True, axis="both", color="#ECEFF3", linewidth=0.55, zorder=0)
    ax_go.axvline(0, color="#666666", lw=0.75, linestyle="--", zorder=1)
    cmap_dot = LinearSegmentedColormap.from_list("cb_dot", ["#4575B4", "#88419D", "#D55E00"])
    sc_go = ax_go.scatter(
        top_go["obs_cScore_sym"], y_go,
        s=sizes_go, c=neglogp, cmap=cmap_dot, vmin=np.floor(min(neglogp)*10)/10, vmax=np.ceil(max(neglogp)*10)/10,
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
        f"Exploratory GO dotplot ({int((go_df['q_spin_x_BH'] < .05).sum())}/{len(go_df):,} at q < 0.05)",
        transform=ax_go.transAxes, ha="center", va="bottom", fontsize=6.0, fontstyle="italic", color="#444444",
    )
    sz_handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#888888", markeredgecolor="#222222", markersize=math.sqrt(18 + 0.50 * g), label=f"{g}")
        for g in (20, 100)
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
    if any(len(g)!=int(row.n_genes) or not np.isclose(np.mean([gene_w_map[v] for v in g]),row.obs_cScore_sym,atol=.0002) for g,row in zip(node_sets,net_df.itertuples())):
        note("Fig4c: missing or mismatched GO membership. Showing the 2,428 observed term scores instead of a network.")
        if OPTIONS.require_local: raise ValueError("Missing or mismatched 2025 GMT files")
        ax_net.remove()
        ax_net=fig.add_axes([.605,.13,.344,.42])
        ax_net.axvline(0,ymax=.79,color=COL_SLATE,ls="--",lw=.65)
        for tt,cc in [("BP",COL_PURPLE),("CC",COL_TEAL)]:
            v=go_df[go_df.gene_set.str.startswith(tt+"__")]
            ax_net.scatter(v.obs_cScore_sym,-np.log10(v.p_spin_x),s=7,alpha=.46,
                           color=cc,linewidths=0,label=tt+"  (n = "+str(len(v))+")")
        ax_net.set_xlabel("Mean gene weight (z)")
        ax_net.set_ylabel(r"$-\log_{10}(P_{\mathrm{spin}})$")
        ax_net.set_title("All GO terms",fontsize=7)
        ax_net.legend(loc="upper center",frameon=False,fontsize=6.2)
        panel_label(ax_net,"c",x=-.24,y=1.09)
        return save_cb_figure(fig,fig_dir,"Fig4_Gene_weights_GO_scores")
    O_mat=np.zeros((n_nodes,n_nodes))
    for i in range(n_nodes):
        for j in range(i+1,n_nodes):
            O_mat[i,j]=O_mat[j,i]=len(node_sets[i]&node_sets[j])/min(len(node_sets[i]),len(node_sets[j]))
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

    nodes=net_df.assign(cluster=clusters,x=pos_xy[:,0],y=pos_xy[:,1])
    export(nodes,src_dir,"Fig4c_nodes")
    export(pd.DataFrame([(net_df.gene_set[i],net_df.gene_set[j],len(node_sets[i]&node_sets[j]),O_mat[i,j])
                        for i,j in zip(*np.where(np.triu(O_mat)>0))],
                        columns=["first","second","shared_count","overlap"]),src_dir,"Fig4c_edges")
    note("Fig4c: 30 nominal GO terms. Edges require at least one shared gene.")
    # Draw a link only when the two GO terms share a gene.
    for i in range(n_nodes):
        for j in range(i + 1, n_nodes):
            ov = O_mat[i, j]
            same_c = clusters[i] == clusters[j]
            if ov <= 0: continue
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
            elif ov > 0:
                # Cross-cluster curved lavender bridge
                bend_dir = 0.12 if ((i + j) % 2 == 0) else -0.12
                lw = 0.75 + 1.1 * min(ov, 0.5) if ov >= 0.08 else 0.70
                col_e = "#7E57C2" if ov >= 0.08 else "#C2B0DC"
                draw_curved_purple_edge(ax_net, pos_xy[i], pos_xy[j], bend=bend_dir, lw=lw, color=col_e, alpha=0.62, zorder=1)

    # 2. Draw crisp Metascape colored circular nodes with clean slate-teal borders
    for i in range(n_nodes):
        col_n = c_color_lut[clusters[i]]
        ax_net.add_patch(Circle((pos_xy[i, 0], pos_xy[i, 1]), float(r_nodes[i]), facecolor=col_n, edgecolor="#2F4F5F", linewidth=0.78, zorder=5))

    # Label representative terms and genes with extreme signed weights.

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
        valid_ug.sort(key=lambda t: (-t[1] if mean_cs >= 0 else t[1],t[0]))
        top_g_str=", ".join(t[0] for t in valid_ug[:2])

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
        "GO terms linked by shared genes",
        transform=ax_net.transAxes, ha="center", va="bottom", fontsize=6.0, fontstyle="italic", color="#444444",
    )
    net_leg = [
        Line2D([0], [0], color="#5B2C83", lw=1.6, label="Within cluster"),
        Line2D([0], [0], color="#B298DC", lw=1.0, label="Shared genes"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#CCCCCC", markeredgecolor="#2F4F5F", markersize=5.0, label="Node size = gene count"),
    ]
    ax_net.legend(handles=net_leg, loc="upper center", bbox_to_anchor=(0.5, -0.01), ncol=2, frameon=False, fontsize=5.6, handlelength=1.2, columnspacing=0.8)
    panel_label(ax_net, "c", x=-0.02, y=1.08)

    return save_cb_figure(fig, fig_dir, "Fig4_Gene_weights_GO_network")


# =============================================================================
# FIGURE 5: Participant and donor holdouts, anatomical adjustment and spatial prediction
# =============================================================================
def make_fig5(out_root: Path, fig_dir: Path, src_dir: Path) -> list[str]:
    s4e = out_root / "stage4e_audit_schaefer400"
    det_df = pd.read_csv(s4e / "zero_leakage_loso_lodo_details.csv")
    cross_df = pd.read_csv(out_root / "cross_resolution_summary_400_vs_200.csv")

    det_df.to_csv(src_dir / "Fig5ab_participants_donors.csv", index=False)
    cross_df.to_csv(src_dir / "Fig5c_cross_resolution.csv", index=False)

    fig = plt.figure(figsize=(W_DOUBLE, 6.5))
    outer=fig.add_gridspec(2,1,hspace=.47,height_ratios=[.95,1.05],left=.086,right=.968,bottom=.10,top=.933)
    gs = outer[0].subgridspec(1,3,width_ratios=[1,1,1.21],wspace=.47)
    rng = np.random.default_rng(SEED)

    def plot_holdouts(ax, mode_pc1, mode_pls1, ylabel, panel_let):
        groups = [
            ("All LH\nPC1", "Whole_Cortex", "AHBA_PC1_unsupervised", mode_pc1, COL_BLUE, -1.0),
            ("Resp.\nPC1", "VisResp_ge_0.02", "AHBA_PC1_unsupervised", mode_pc1, COL_BLUE, -1.0),
            ("All LH\nPLS1", "Whole_Cortex", "PLS1_RHI", mode_pls1, COL_VERMILION, +1.0),
            ("Resp.\nPLS1", "VisResp_ge_0.02", "PLS1_RHI", mode_pls1, COL_VERMILION, +1.0),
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
            ax.text(idx_g, max(mu+sd,vals.max())+0.027, f"{mu:.2f}", ha="center", va="bottom", fontsize=6.5, fontweight="bold", color="#222222")

        ax.set_xticks(np.arange(len(groups)))
        ax.set_xticklabels([g[0] for g in groups], fontsize=6.7)
        ax.set_ylim(0, 1.04)
        ax.set_ylabel(ylabel)
        panel_label(ax, panel_let, x=-0.24, y=1.10)

    ax_a = fig.add_subplot(gs[0, 0])
    plot_holdouts(ax_a, "Individual_NSD_Subject", "LOSO_7train_1test", "Correlation |r|", "a")
    ax_a.text(0.5, 0.98, "8 NSD participants", transform=ax_a.transAxes, ha="center", va="top", fontsize=6.6, color="#333333")

    ax_b = fig.add_subplot(gs[0, 1])
    plot_holdouts(ax_b, "LODO_5train_1test", "LODO_5train_1test", "Correlation |r|", "b")
    ax_b.text(0.5, 0.98, "6 AHBA donors", transform=ax_b.transAxes, ha="center", va="top", fontsize=6.6, color="#333333")

    ax_c = fig.add_subplot(gs[0, 2])
    c400 = cross_df[cross_df["atlas"] == "schaefer400"].set_index("analysis")
    c200 = cross_df[cross_df["atlas"] == "schaefer200"].set_index("analysis")
    common_an = [a for a in c400.index if a in c200.index]

    ax_c.plot([0.32, 0.95], [0.32, 0.95], linestyle="--", color="#888888", lw=0.9, zorder=1)
    lbl_map = {
        "AHBA_PC1_vs_SplitLow": ("PC1–Low", COL_TEAL, "o", (0.51, 0.40), "left"),
        "PLS1_SplitLow": ("PLS1–Low", COL_AMBER, "s", (0.34, 0.63), "left"),
        "AHBA_PC1_vs_RHI": ("PC1–RHI (all)", COL_BLUE, "o", (0.64, 0.52), "left"),
        "PLS1_RHI": ("PLS1–RHI (all)", COL_VERMILION, "s", (0.36, 0.79), "left"),
        "AHBA_PC1_vs_RHI_visresp": ("PC1–RHI (resp.)", COL_BLUE, "D", (0.68, 0.63), "left"),
        "PLS1_RHI_visresp": ("PLS1–RHI (resp.)", COL_VERMILION, "D", (0.48, 0.91), "left"),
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

    ax_c.set_xlim(0.32, 1.05)
    ax_c.set_ylim(0.32, 0.96)
    ax_c.set_xlabel("Schaefer-400 |r|")
    ax_c.set_ylabel("Schaefer-200 |r|")
    panel_label(ax_c, "c", x=-0.23, y=1.1)
    bottom=outer[1].subgridspec(1,2,wspace=.42,width_ratios=[.93,1.07])
    ax=fig.add_subplot(bottom[0,0])
    panel_label(ax,"d",x=-.17,y=1.15)
    ax.set_title("PC1 and regional RHI",pad=10)
    ax.axhline(0,color=COL_SLATE,lw=.75)
    analyses=frame("nsd_summary")
    controls=[]; gains=[]; points=[]
    for k,a in enumerate([400,200]):
        sub=frame(f"nsd_{a}_pc1")
        sub=sub[(sub["mask"]=="primary") & (sub.outcome=="rhi")].set_index("covariates").loc[["raw","snr","joint"]].reset_index()
        controls.append(sub.assign(atlas=a))
        c=[COL_BLUE,COL_TEAL][k]
        xx=np.arange(3)+(.12 if k else -.12)
        ax.plot(xx,sub.r,color=c,lw=1,alpha=.65)
        for i,row in enumerate(sub.itertuples()):
            ax.scatter(xx[i],row.r,s=34,facecolor=c if row.q_BH_within_atlas<.05 else "white",edgecolor=c,
                       linewidth=1.2,marker=["o","s"][k],zorder=4)
            ax.text(xx[i],row.r+(.074 if k==0 else -.083),f"{row.r:.2f}".replace("-","−"),ha="center",va="center",fontsize=6.6,color=c)
        p=frame(f"nsd_{a}_predictions")
        export(frame(f"nsd_{a}_heldout"),src_dir,f"Fig5_holdouts_{a}")
        verify(p.rhi.to_numpy(),frame(f"nsd_{a}_mask").set_index("id").rhi.reindex(p.id).to_numpy(),"Prediction mask")
        points.append(p.assign(atlas=a))
        def score(y,pred):
            return 1-((y-pred)**2).sum()/((y-y.mean())**2).sum()
        b=score(p.rhi,p.adjusted_base);u=score(p.rhi,p.adjusted_pls123)
        x=analyses[analyses.atlas==a].set_index("test")
        inv=x.loc["adjusted_pls123_inverse"];loc=x.loc["adjusted_pls123_local"]
        verify(u-b,inv.observed,"NSD gain")
        gains.append([a,'Responsive',len(p),b,u,u-b,inv.q_BH_all_reported_CV_tests,loc.q_BH_all_reported_CV_tests])
        r=frame(f"nsd_{a}_sensitivity_cv").set_index("test").loc["exclude_V1V2"]
        gains.append([a,'No V1/V2',int(r.n),r.base,r.augmented,r.observed,r.q_BH_secondary,np.nan])
    export(pd.concat(controls),src_dir,"Fig5d_PC1_controls")
    export(pd.concat(points),src_dir,"Fig5e_predictions")
    export(analyses,src_dir,"Fig5e_spatial_tests")
    ax.set_xticks(range(3),["Raw","NCSNR","Joint"])
    ax.set_ylabel("Correlation with RHI (r)")
    ax.set_ylim(-.96,.18);ax.set_xlim(-.37,2.42)
    ax.set_yticks([-.8,-.6,-.4,-.2,0])
    ax.legend(handles=[Line2D([],[],color=c,marker=m,label="Schaefer-"+a,lw=1,ms=4)
                   for a,c,m in [("400",COL_BLUE,"o"),("200",COL_TEAL,"s")]],loc="upper center",
                   fontsize=6.4,ncol=2,columnspacing=1,frameon=False,handlelength=1.15)
    ax=fig.add_subplot(bottom[0,1]);panel_label(ax,"e",x=-.20,y=1.15)
    ax.set_title("Spatial prediction in NSD",pad=10)
    g=pd.DataFrame(gains,columns=["atlas","scope","n","base","augmented","delta","q_inverse","q_local"]).sort_values(["scope","atlas"],ascending=False)
    export(g,src_dir,"Fig5e_nested_CV")
    paired_models(ax,g,lo=0,hi=.84,spacing=.50)
    ax.set_xlabel(r"Held-out parcel $R^2$")
    return save_cb_figure(fig,fig_dir,"Fig5_Validation_and_Spatial_Prediction")


def paired_models(ax,g,lo,hi,spacing):
    """Paired regional scores. Horizontal change is on the original prediction scale."""
    ax.set_xlim(lo,hi)
    ax.set_ylim(-.72,3.97)
    if lo<0:ax.axvline(0,ymax=.87,color="#90979E",ls="--",lw=.65)
    ax.axhline(1.5,xmax=.70,color="#E0E3E8",lw=.7)
    for y,row in enumerate(g.iloc[::-1].itertuples()):
        ax.plot([row.base,row.augmented],[y,y],color=COL_SLATE,lw=1.2,zorder=1)
        for i,xx in enumerate([row.base,row.augmented]):
            ax.scatter(xx,y,marker=['o','s'][i],s=33 if i==0 else 23,
                color=["white",COL_VERMILION][i],edgecolors=[COL_SLATE,COL_VERMILION][i],lw=1.1,zorder=3)
        ax.text(.99,y+.20,("Δ "+f"{row.delta:+.3f}").replace("-","−"),transform=ax.get_yaxis_transform(),fontsize=6.8,
                color=COL_SLATE,ha="right",va="bottom")
    ax.set_yticks(range(4),[f"{row.scope}  {row.atlas}" for row in g.iloc[::-1].itertuples()],fontsize=6.5)
    ax.tick_params(axis="y",length=0,pad=3)
    ax.legend(handles=[Line2D([],[],marker="o",lw=0,mec=COL_SLATE,mfc="white",ms=5,label="Baseline"),
                       Line2D([],[],marker="s",lw=0,color=COL_VERMILION,ms=4.5,label="+ expression")],
              frameon=False,ncol=2,fontsize=6.5,loc="lower center",bbox_to_anchor=(.5,.87),handletextpad=.1,columnspacing=spacing)


def nod_data():
    """Keyed joins only. Never reuse P values across image splits, spatial masks or atlases."""
    coco=frame("s5_parcels")
    five=frame("s6_maps")
    person=frame("s7_holdout_parcels")
    pair=["atlas","id"]
    check(not person.duplicated(pair+["subject"]).any(),"Duplicate A/B subject record")
    check(person.groupby(pair).subject.nunique().eq(9).all(),"Incomplete A/B input")
    ab=person.groupby(pair,as_index=False).agg(rhi=("AB_RHI","mean"),n_rhi=("AB_RHI","count"),
              nsd_rhi=("nsd_rhi","first"),no12=("no12","first"))
    ab=ab[ab.n_rhi>=5]
    net=frame("networks")
    maps=[];corr=[];trans=[];biology=[]
    s5=frame("s5_spatial");s6=frame("s6_spatial")
    p7=frame("s7_permutation");coco_label=frame("s6_COCO_checks")
    for a in [400,200]:
        truth=frame(f"nsd_{a}_predictions").set_index("id")
        ref=frame(f"nsd_{a}_mask").set_index("id")
        for typ,df in zip(["COCO","ImageNet","A to B"],[coco,five,ab]):
            d=df[df.atlas==a].copy().set_index("id").sort_index()
            check(d.index.is_unique and d.n_rhi.ge(5).all(),"Invalid NOD coverage")
            verify(d.nsd_rhi,truth.loc[d.index,"rhi"],typ+" NSD reference")
            d['no12']=d.no12.astype(int).astype(bool)
            d["network"]=net[net.atlas==a].set_index("id").loc[d.index,"network"]
            if typ!="A to B":
                d["baseline"]=truth.loc[d.index,"adjusted_base"]
                d["augmented"]=truth.loc[d.index,"adjusted_pls123"]
                d["pc1"]=ref.loc[d.index,"pc1"]
                if typ=="COCO":
                    t=s5[(s5.atlas==a)&(s5.variant=="first10")&(s5.subset=="valid")&(s5.controls=="raw")]
                    hc="holm_inverse"
                else:
                    t=s6[(s6.atlas==a)&(s6.subset=="available")&(s6.controls=="raw")]
                    hc="holm4_inverse"
                t=t.set_index("reference")
                for var in ["nsd_rhi","pc1"]:
                    verify(d.rhi.corr(d[var]),t.loc[var,"r"],typ+" spatial "+var)
                biology.append([a,typ,len(d),d.rhi.corr(d.pc1),t.loc["pc1",hc]])
            else:
                for v in ["baseline","augmented","pc1"]:d[v]=np.nan
            maps.append(d.reset_index()[["atlas","id","network","rhi","n_rhi","no12","nsd_rhi","pc1","baseline","augmented"]].assign(condition=typ))
            for region in ["fixed","no_V1V2"]:
                e=d[d.no12] if region!="fixed" else d
                r=e.rhi.corr(e.nsd_rhi)
                pspace=plabel=np.nan
                if typ=="A to B":
                    v=p7[(p7.analysis=="A_select_B_score")&(p7.atlas==a)&(p7.region==region)].iloc[0]
                    verify(r,v.r,"A to B")
                    check(len(e)==v.n,"A to B parcel count")
                    if region=="fixed" and v.r_null_n>=99:plabel=v.p_holm2
                else:
                    if region=="fixed":pspace=t.loc["nsd_rhi",hc]
                    if typ=="COCO":
                        v=coco_label[(coco_label.atlas==a)&(coco_label.variant=="first10")&(coco_label.region==region)].iloc[0]
                        verify(r,v.r,"COCO label")
                        if region=="fixed":plabel=v.holm2
                    else:
                        ref7=frame("s7_summary")
                        f=ref7[(ref7.atlas==a)&(ref7.region==region)&(ref7.analysis=="stage6_threshold")&np.isclose(ref7.threshold,.01)].iloc[0]
                        verify(r,f.r_nsd,"ImageNet summary")
                    sst=((e.rhi-e.rhi.mean())**2).sum()
                    b=1-((e.baseline-e.rhi)**2).sum()/sst
                    u=1-((e.augmented-e.rhi)**2).sum()/sst
                    src=frame("s5_transfer" if typ=="COCO" else "s6_transfer")
                    if typ=="COCO":src=src[src.variant=="first10"]
                    key=(("valid" if typ=="COCO" else "available") if region=="fixed" else ("no_V1V2" if typ=="COCO" else "no12"))
                    z=src[(src.atlas==a)&(src.subset==key)].iloc[0]
                    verify([b,u],[z.base_r2,z.augmented_r2],typ+" transfer")
                    trans.append([a,typ,region,len(e),b,u,u-b,sst])
                corr.append([a,typ,region,len(e),r,pspace,plabel])
    return (pd.concat(maps),pd.DataFrame(corr,columns=["atlas","scope","region","n","r","spatial_Holm_P","conditional_label_Holm_P"]),
            pd.DataFrame(trans,columns=["atlas","scope","region","n","base","augmented","delta","target_SS"]),
            pd.DataFrame(biology,columns=["atlas","scope","n","r","spatial_Holm_P"]))


# FIGURE 6: NOD validation and transfer of NSD predictions
def make_fig6(out_root,fig_dir,src_dir):
    maps,corr,trans,bio=nod_data()
    export(maps,src_dir,"Fig6abc_parcel_maps")
    export(corr,src_dir,"Fig6d_RHI_correlations")
    export(trans,src_dir,"Fig6e_NSD_model_transfer")
    export(frame("s7_holdout_parcels"),src_dir,"Fig6c_subject_parcels")
    export(bio,src_dir,"Fig6f_PC1_correlations")
    for f in ["s7_permutation","s7_pls_subjects","s7_pls","s5_spatial","s6_spatial","s6_COCO_checks","s7_summary"]:
        export(frame(f),src_dir,"Fig6_"+f)
    fig=plt.figure(figsize=(W_DOUBLE,7.52))
    outer=fig.add_gridspec(3,1,height_ratios=[1.06,1,1],left=.109,right=.968,bottom=.078,top=.922,hspace=.67)
    top=outer[0].subgridspec(1,3,wspace=.245)
    for j,(kind,title) in enumerate(zip(["COCO","ImageNet","A to B"],["COCO · 120 images","ImageNet · fivefold","ImageNet · A to B"])):
        ax=fig.add_subplot(top[0,j])
        d=maps[(maps.condition==kind)&(maps.atlas==400)]
        for net,c in YEO7_COLORS.items():
            v=d[d.network==net]
            ax.scatter(v.nsd_rhi,v.rhi,s=22,c=c,ec="white",lw=.4,zorder=4)
        x,y,lo,hi=ols_with_ci(d.nsd_rhi.to_numpy(),d.rhi.to_numpy())
        ax.fill_between(x,lo,hi,color=COL_SLATE,alpha=.15,lw=0)
        ax.plot(x,y,c="#20252B",lw=1.1)
        ax.plot([.2,2],[.2,2],c="#92989e",ls="--",lw=.72,zorder=0)
        ax.set(xlim=(.19,2.02),ylim=(.19,2.02),xticks=[.5,1,1.5,2],yticks=[.5,1,1.5,2],xlabel="NSD RHI")
        if j==0:ax.set_ylabel("NOD RHI")
        else:ax.tick_params(labelleft=False)
        ax.set_title(title,pad=8,fontsize=8)
        ax.text(.97,.05,f"r = {d.nsd_rhi.corr(d.rhi):.3f}\nn = {len(d)}",ha="right",va="bottom",transform=ax.transAxes,fontsize=7.1)
        panel_label(ax,"abc"[j],x=-.225 if not j else -.135,y=1.21)
    handles=[Line2D([],[],marker="o",color=c,ls="",ms=4,label=n) for n,c in YEO7_COLORS.items() if n in set(maps[maps.atlas==400].network)]
    fig.legend(handles=handles,loc="upper center",bbox_to_anchor=(.51,.997),ncol=len(handles),handletextpad=.14,columnspacing=1.1,frameon=False,fontsize=6.6)
    mid=outer[1].subgridspec(1,2,width_ratios=[1,1.04],wspace=.62)
    ax=fig.add_subplot(mid[0,0])
    panel_label(ax,"d",x=-.24,y=1.22)
    ax.set_title("Effect of excluding V1/V2",fontsize=8,pad=9)
    ax.axvline(0,ymax=.855,c="#939BA4",lw=.7,ls="--")
    labels=[]
    for i,name in enumerate(["COCO","ImageNet","A to B"]):
        for k,a in enumerate([400,200]):
            z=corr[(corr.scope==name)&(corr.atlas==a)].set_index("region")
            y=5-i*2-k
            v=z.loc["fixed","r"]; u=z.loc["no_V1V2","r"]
            c=[COL_BLUE,COL_TEAL][k]
            ax.plot([u,v],[y,y],c=c,lw=1.15)
            for xx,fc in [(v,c),(u,"white")]:ax.scatter(xx,y,s=26,c=fc,ec=c,lw=1,zorder=3)
            labels.append(f"{'IN' if i==1 else name}  {a}")
    ax.set_yticks(np.arange(6)[::-1],labels,fontsize=6.45);ax.tick_params(axis="y",length=0)
    ax.set(xlim=(-.25,1.07),ylim=(-.58,6.3),xticks=[-.2,0,.25,.5,.75,1],xlabel="NSD–NOD map correlation (r)")
    ax.legend(handles=[Line2D([],[],ls="",marker="o",mec=COL_SLATE,mfc=c,ms=4.4,label=l) for c,l in [(COL_SLATE,"All eligible"),("white","No V1/V2")]],loc="upper left",ncol=2,frameon=False,fontsize=6.5,handletextpad=.17,columnspacing=.65,borderaxespad=.1)
    ax=fig.add_subplot(mid[0,1])
    panel_label(ax,"e",x=-.325,y=1.22)
    ax.set_title("Fixed NSD predictions in NOD",fontsize=8,pad=9)
    g=trans[trans.region=="fixed"].sort_values(["scope","atlas"],ascending=[True,False])
    paired_models(ax,g,-2.5,.86,.8)
    ax.set_xlabel(r"Prediction $R^2$ in NOD")
    bot=outer[2].subgridspec(1,2,width_ratios=[1,1.04],wspace=.62)
    ax=fig.add_subplot(bot[0,0]);panel_label(ax,"f",x=-.24,y=1.22)
    ax.set_title("NOD RHI and AHBA PC1",fontsize=8,pad=9)
    ax.axvline(0,c="#747A83",ls="--",lw=.7)
    txt=[]
    for k,q in enumerate(bio.sort_values(["scope","atlas"],ascending=[True,False]).itertuples()):
        y=3-k
        c=COL_BLUE if q.atlas==400 else COL_TEAL
        ax.plot([0,q.r],[y,y],color=c,lw=1.1)
        ax.scatter(q.r,y,c=c if q.spatial_Holm_P<.05 else "white",ec=c,lw=1.25,s=35,zorder=4)
        ax.text(.08,y,f"{q.spatial_Holm_P:.4f}",ha="left",va="center",fontsize=6.7,color=COL_SLATE)
        txt.append(f"{'IN' if q.scope=='ImageNet' else 'COCO'}  {q.atlas}")
    ax.text(.08,3.7,"Adj. P",fontsize=6.4,color=COL_SLATE)
    ax.set(xlim=(-1,.43),xticks=[-1,-.75,-.5,-.25,0],ylim=(-.65,4),xlabel="Spatial correlation (r)")
    ax.set_yticks([3,2,1,0],txt,fontsize=6.5);ax.tick_params(axis="y",length=0)
    ax=fig.add_subplot(bot[0,1]);panel_label(ax,"g",x=-.325,y=1.22)
    ax.set_title("ImageNet participant contributions",fontsize=8,pad=9)
    sp=frame("s7_pls_subjects")
    vals=sp.pivot(index="subject",columns="atlas",values="weighted_sse_reduction")
    test=frame("s7_pls").set_index("atlas")
    for j,a in enumerate([400,200]):
        q=g[(g.atlas==a)&(g.scope=="ImageNet")].iloc[0]
        verify(vals[a].sum()/q.target_SS,q.delta,"Individual contributions")
        verify(test.loc[a,"delta_r2"],q.delta,"ImageNet transfer")
        ax.scatter(np.arange(len(vals))+(-.12 if j==0 else .12),vals[a],marker=["o","s"][j],s=22,c=[COL_BLUE,COL_TEAL][j],ec="white",lw=.35,label=f"{a}",zorder=4)
    for j,(a,b) in enumerate(vals[[400,200]].to_numpy()):
        ax.plot([j-.12,j+.12],[a,b],lw=.8,c="#939BA4")
    ax.set_ylim(-.006,vals.max().max()*1.34)
    ax.axhline(0,c="#888888",lw=.75,ls="--")
    ax.set_xticks(np.arange(len(vals)),[s.split("-")[-1] for s in vals.index],fontsize=6.3)
    ax.set_ylabel("Weighted SSE reduction",fontsize=7.1)
    ax.set_xlabel("NOD participant")
    ax.legend(loc="upper left",ncol=2,frameon=False,fontsize=6.4,handletextpad=.2,columnspacing=.7)
    ax.text(.99,.96,(f"Adj. P = {test.loc[400,'p_holm2']:.4f}" if test.loc[400,'p_holm2']==test.loc[200,'p_holm2'] else f"Adj. P (400, 200) = {test.loc[400,'p_holm2']:.4f}, {test.loc[200,'p_holm2']:.4f}"),ha="right",va="top",transform=ax.transAxes,fontsize=6.4)
    verify(test.loc[400,"p_holm2"],test.loc[200,"p_holm2"],"Sign test labels")
    return save_cb_figure(fig,fig_dir,"Fig6_NOD_Replication_and_Transfer")


def make_figs1(out_root: Path, fig_dir: Path, src_dir: Path) -> list[str]:
    s4e = out_root / "stage4e_audit_schaefer400"
    ct_df = pd.read_csv(s4e / "symmetric_celltypes_14_audit.csv")
    def cell_title(scope, label):
        c = ct_df[ct_df.scope.eq(scope)]
        hits = int((c.q_spin_x_BH_cScore < .05).sum())
        mask = frame("nsd_400_mask")
        n = int(mask.included.sum() if scope.startswith("Vis") else mask.sampled.sum())
        return f"{label} (n = {n}, {hits}/{len(c)} BH q < 0.05)"
    ct_df.to_csv(src_dir / "FigS1_CellTypes14_SymmetricAudit.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(W_DOUBLE, 3.7), sharey=True)
    scopes = [
        ("Whole_Cortex_RHI", "a", cell_title("Whole_Cortex_RHI", "All LH RHI")),
        ("VisResp_ge_0.02_RHI", "b", cell_title("VisResp_ge_0.02_RHI", "Visually responsive RHI")),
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
    fig.subplots_adjust(wspace=0.16)
    return save_cb_figure(fig, fig_dir, "FigS1_Cortical_14_CellTypes")



def write_workbook(source,dest):
    try:
        from openpyxl import Workbook
        from openpyxl.utils.dataframe import dataframe_to_rows
    except ImportError:
        note("openpyxl absent. The per-panel CSV files are complete.")
        return
    book=Workbook(write_only=True)
    for p in sorted(source.glob("*.csv")):
        ws=book.create_sheet(p.stem[:31])
        ws.freeze_panes="A2"
        for row in dataframe_to_rows(pd.read_csv(p,encoding="utf-8-sig"),index=False):
            ws.append(row)
    book.save(dest)


def main():
    global OPTIONS, DATA
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--nsd-root",type=Path,default=Path("data/nsd"))
    ap.add_argument("--out-root",type=Path,help="Stage 3 output. Default: NSD/newresult")
    ap.add_argument("--surface",type=Path,help="Explicit left fsaverage lh.inflated or infl_left.gii.gz")
    ap.add_argument("--sulc",type=Path,help="Optional matching lh.sulc or sulc_left.gii.gz")
    ap.add_argument("--dest",type=Path,help="Parent for a new time-stamped output directory")
    ap.add_argument("--data",type=Path,default=DATA)
    ap.add_argument("--only",nargs="+",choices=["1","2","3","4","5","6","S1"],default=["1","2","3","4","5","6","S1"])
    ap.add_argument("--formats",nargs="+",choices=["pdf","tif","png"],default=["pdf","tif","png"])
    ap.add_argument("--no-surface",action="store_true",help="Explicit parcel-centroid alternative")
    ap.add_argument("--require-local",action="store_true",help="Require Stage 3 surface, WHB and matching GMT when their panels are requested")
    ap.add_argument("--no-excel",action="store_true")
    ap.add_argument("--self-test",action="store_true",help="Check plotting tables and render data-only PNGs without using any local NSD files")
    OPTIONS=ap.parse_args()
    opt=OPTIONS
    DATA=(opt.data or (opt.nsd_root/"newresult"/"plot_data")).resolve()
    if not (DATA/"nsd_scores.csv").is_file():ap.error("Build the plotting tables first with tools/build_plot_data.py.")
    if opt.self_test:
        opt.formats=["png"];opt.no_surface=True;opt.require_local=False;opt.no_excel=True
        opt.nsd_root=DATA/"_no_external_data"
        opt.dest=opt.dest or Path(__file__).resolve().parent/"test_output"
    if opt.no_surface and opt.require_local:ap.error("Choose --no-surface or --require-local")
    opt.out_root=opt.out_root or opt.nsd_root/"newresult"
    setup_cb_style()
    parent=opt.dest or opt.out_root/"figures_cb_v5"
    parent.mkdir(exist_ok=True,parents=True)
    folder=parent/datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    source=folder/"source_data"
    source.mkdir(parents=True)
    print("Output:",folder,flush=True)
    todo={"1":lambda:make_fig1(opt.nsd_root,DATA,folder,source,not opt.no_surface),
          "2":lambda:make_fig2(DATA,folder,source),
          "3":lambda:make_fig3(DATA,folder,source),
          "5":lambda:make_fig5(DATA,folder,source),
          "6":lambda:make_fig6(DATA,folder,source),
          "S1":lambda:make_figs1(DATA,folder,source),
          "4":lambda:make_fig4(opt.nsd_root,DATA,folder,source)}
    files=[]
    for k,num in enumerate(opt.only,1):
        print(f"[{k}/{len(opt.only)}] Figure {num}",flush=True)
        files.extend(todo[num]())
    if not opt.no_excel:
        print("Writing source workbook...",flush=True)
        write_workbook(source,folder/"Source_Data_CB_v5.xlsx")
    inventory={p.relative_to(DATA).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in DATA.rglob("*") if p.is_file()}
    (folder/"run.json").write_text(json.dumps(dict(version="5.0",files=files,notes=NOTES,inputs=inventory,python=sys.version,
                     matplotlib=matplotlib.__version__,numpy=np.__version__,pandas=pd.__version__),indent=2),encoding="utf-8")
    print("Completed:",folder,flush=True)


if __name__=="__main__":
    main()
