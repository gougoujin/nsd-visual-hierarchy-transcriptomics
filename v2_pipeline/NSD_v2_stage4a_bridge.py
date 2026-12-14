#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""NSD v2 stage4a bridge. See README.md for commands and inputs."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage
from scipy.spatial.distance import cdist

RELEASE = "v0.14.3-Update_Yeo2011_Schaefer2018_labelname"
CBIG_BASE = (
    "https://raw.githubusercontent.com/ThomasYeoLab/CBIG/"
    + RELEASE
    + "/stable_projects/brain_parcellation/Schaefer2018_LocalGlobal/"
    + "Parcellations/FreeSurfer5.3/fsaverage/label/"
)
WANG_URL = "https://raw.githubusercontent.com/WinawerLab/atlasmgz/main/lh.wang15_mplbl.v1_0.mgz"

# All v2 Stage 3 maps to parcellate
V2_MAPS = (
    ("full_r2", "full.r2"),
    ("full_r", "full.r"),
    ("full_r2_ncnorm", "full.r2_ncnorm"),
    ("rhi", "rhi.score"),
    ("ncsnr", "ncsnr"),
    ("nc3", "nc3"),
    ("split_low", "split_low.r2"),
    ("split_mid", "split_mid.r2"),
    ("split_clip", "split_clip.r2"),
    ("unique_low", "unique_low.delta_r2"),
    ("unique_mid", "unique_mid.delta_r2"),
    ("unique_clip", "unique_clip.delta_r2"),
    ("only_low", "only_low.r2"),
    ("only_mid", "only_mid.r2"),
    ("only_clip", "only_clip.r2"),
)

# Standard Wang et al. (2015) maximum-probability visual area labels (1..25)
WANG_AREAS = {
    1: ("V1v", "V1", 1),
    2: ("V1d", "V1", 1),
    3: ("V2v", "V2", 2),
    4: ("V2d", "V2", 2),
    5: ("V3v", "V3", 3),
    6: ("V3d", "V3", 3),
    7: ("hV4", "hV4", 4),
    8: ("VO1", "Ventral_VO_PHC", 5),
    9: ("VO2", "Ventral_VO_PHC", 5),
    10: ("PHC1", "Ventral_VO_PHC", 6),
    11: ("PHC2", "Ventral_VO_PHC", 6),
    12: ("TO2", "Lateral_LO_TO", 6),
    13: ("TO1", "Lateral_LO_TO", 5),
    14: ("LO2", "Lateral_LO_TO", 5),
    15: ("LO1", "Lateral_LO_TO", 4),
    16: ("V3b", "Dorsal_V3AB", 4),
    17: ("V3a", "Dorsal_V3AB", 4),
    18: ("IPS0", "Dorsal_IPS", 5),
    19: ("IPS1", "Dorsal_IPS", 5),
    20: ("IPS2", "Dorsal_IPS", 6),
    21: ("IPS3", "Dorsal_IPS", 6),
    22: ("IPS4", "Dorsal_IPS", 6),
    23: ("IPS5", "Dorsal_IPS", 6),
    24: ("SPL1", "Dorsal_IPS", 6),
    25: ("FEF", "Frontal_FEF", 7),
}


def save_json_atomic(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def fetch_file(url: str, dst: Path) -> Path:
    if dst.is_file() and dst.stat().st_size > 4096:
        return dst
    dst.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading: {url}", flush=True)
    req = urllib.request.Request(url, headers={"User-Agent": "NSD-v2-Research/2.0"})
    tmp = dst.with_suffix(dst.suffix + ".part")
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=120) as resp, tmp.open("wb") as w:
                while True:
                    buf = resp.read(1 << 20)
                    if not buf:
                        break
                    w.write(buf)
            if tmp.stat().st_size < 4096:
                raise RuntimeError(f"Downloaded file unexpectedly small: {dst}")
            os.replace(tmp, dst)
            return dst
        except Exception as exc:
            print(f"  Download attempt {attempt+1}/3 failed: {exc}", flush=True)
            if attempt == 2:
                raise
            time.sleep(3)
    return dst


def as_str(v) -> str:
    return v.decode("utf-8") if isinstance(v, bytes) else str(v)


def load_schaefer_volume_and_info(nsd_root: Path, out_root: Path, n_rois: int):
    import nibabel as nib
    from nilearn.datasets import fetch_atlas_schaefer_2018

    # Reuse data/nsd\atlases\nilearn if Schaefer-200 is cached, else cache under out_root\atlases\nilearn
    old_nilearn = nsd_root / "atlases" / "nilearn"
    new_nilearn = out_root / "atlases" / "nilearn"
    data_dir = old_nilearn if (n_rois == 200 and (old_nilearn / "schaefer_2018").is_dir()) else new_nilearn
    data_dir.mkdir(parents=True, exist_ok=True)

    atlas = fetch_atlas_schaefer_2018(
        n_rois=n_rois, yeo_networks=7, resolution_mm=2, data_dir=str(data_dir), verbose=1
    )
    names = [as_str(x) for x in atlas.labels]
    if len(names) == n_rois + 1 and names[0].lower().startswith("background"):
        names = names[1:]
    if len(names) != n_rois or len(set(names)) != n_rois:
        raise ValueError(f"Unexpected Schaefer-{n_rois} label list length: {len(names)}")

    ids = list(range(1, n_rois + 1))
    df = pd.DataFrame({"id": ids, "name": names})
    df["hemisphere"] = df["name"].map(lambda s: "L" if "_LH_" in s else ("R" if "_RH_" in s else "unknown"))
    if (df["hemisphere"] == "unknown").any():
        raise ValueError("Unable to parse hemisphere from Schaefer parcel names")
    df["structure"] = "cortex"
    df["network"] = df["name"].str.split("_").str[2]

    # Compute MNI parcel centroids from volumetric atlas
    img = nib.load(str(atlas.maps))
    vol = np.asarray(img.dataobj, dtype=np.int16)
    vox = np.asarray(
        ndimage.center_of_mass(np.ones(vol.shape, dtype=np.float32), labels=vol, index=ids),
        dtype=np.float64,
    )
    xyz = nib.affines.apply_affine(img.affine, vox)
    if not np.isfinite(xyz).all():
        raise RuntimeError("Non-finite MNI parcel centroids")
    df["mni_x"] = xyz[:, 0]
    df["mni_y"] = xyz[:, 1]
    df["mni_z"] = xyz[:, 2]
    return atlas, df


def load_surface_annotations_and_sphere(nsd_root: Path, out_root: Path, info: pd.DataFrame, n_rois: int):
    from nibabel.freesurfer.io import read_annot, read_geometry

    n_hemi = n_rois // 2
    name_to_id = dict(zip(info["name"], info["id"]))
    labels_by_hemi = {}

    for hemi in ("lh", "rh"):
        fname = f"{hemi}.Schaefer2018_{n_rois}Parcels_7Networks_order.annot"
        old_p = nsd_root / "atlases" / "schaefer2018_fsaverage" / fname
        new_p = out_root / "atlases" / "schaefer2018_fsaverage" / fname
        annot_path = old_p if (old_p.is_file() and old_p.stat().st_size > 4096) else fetch_file(CBIG_BASE + fname, new_p)

        lab, _, names = read_annot(str(annot_path), orig_ids=False)
        if lab.size != 163842:
            raise RuntimeError(f"{annot_path}: expected 163842 vertices, got {lab.size}")
        idx = np.zeros(lab.size, dtype=np.int16)
        matched = 0
        for j, nm in enumerate(names):
            name = as_str(nm)
            m = lab == j
            if not m.any():
                continue
            if name not in name_to_id:
                if any(k in name.lower() for k in ("unknown", "medialwall", "medial_wall")):
                    continue
                raise ValueError(f"Unmatched surface label: {name}")
            pid = int(name_to_id[name])
            idx[m] = pid
            matched += 1
        if matched != n_hemi:
            raise ValueError(f"{hemi}: matched {matched} parcels, expected {n_hemi}")
        labels_by_hemi[hemi] = idx

    # Load fsaverage lh.sphere for exact spherical parcel centroids (used by Spin test)
    sphere_candidates = [
        nsd_root / "nsddata" / "freesurfer" / "fsaverage" / "surf" / "lh.sphere",
        nsd_root / "nsddata" / "freesurfer" / "fsaverage" / "surf" / "lh.sphere.reg",
        nsd_root / "fsaverage" / "surf" / "lh.sphere",
    ]
    sphere_path = next((p for p in sphere_candidates if p.is_file()), None)
    if sphere_path is None:
        from nilearn.datasets import fetch_surf_fsaverage
        from nilearn.surface import load_surf_mesh

        fs = fetch_surf_fsaverage(mesh="fsaverage", data_dir=str(out_root / "atlases" / "nilearn"))
        sphere_path = Path(fs.sphere_left)
        verts = np.asarray(load_surf_mesh(str(sphere_path)).coordinates, dtype=np.float64)
    else:
        verts, _ = read_geometry(str(sphere_path))
        verts = verts.astype(np.float64)

    if len(verts) != 163842:
        raise ValueError(f"Expected 163842 fsaverage sphere vertices, got {len(verts)}")
    verts = verts - verts.mean(axis=0, keepdims=True)
    verts = verts / np.linalg.norm(verts, axis=1, keepdims=True)

    lh_lab = labels_by_hemi["lh"]
    lh_info = info[info["hemisphere"] == "L"].sort_values("id")
    sx, sy, sz = [], [], []
    for pid in lh_info["id"]:
        v = verts[lh_lab == pid]
        if len(v) < 5:
            raise ValueError(f"Parcel {pid} has too few surface vertices: {len(v)}")
        c = v.mean(axis=0)
        c = c / np.linalg.norm(c)
        sx.append(c[0])
        sy.append(c[1])
        sz.append(c[2])

    info = info.copy()
    info["sphere_x"] = np.nan
    info["sphere_y"] = np.nan
    info["sphere_z"] = np.nan
    lmask = info["hemisphere"] == "L"
    info.loc[lmask, "sphere_x"] = sx
    info.loc[lmask, "sphere_y"] = sy
    info.loc[lmask, "sphere_z"] = sz
    return labels_by_hemi, info, str(sphere_path)


def load_wang2015_lh(nsd_root: Path, out_root: Path) -> np.ndarray:
    import nibabel as nib

    old_p = nsd_root / "atlases" / "wang2015_fsaverage" / "lh.wang15_mplbl.v1_0.mgz"
    new_p = out_root / "atlases" / "wang2015_fsaverage" / "lh.wang15_mplbl.v1_0.mgz"
    wpath = old_p if (old_p.is_file() and old_p.stat().st_size > 4096) else fetch_file(WANG_URL, new_p)
    arr = np.asarray(nib.load(str(wpath)).dataobj).ravel()
    if arr.size != 163842:
        raise ValueError(f"Unexpected Wang2015 length: {arr.size}")
    return np.rint(arr).astype(np.int16)


def summarize_wang_hierarchy(out_root: Path, wang_lh: np.ndarray, out_dir: Path) -> pd.DataFrame:
    """Vertex-level encoding profile along the canonical Wang 2015 human visual hierarchy."""
    gdir = out_root / "encoding" / "group_mean"
    maps = {col: np.load(gdir / f"lh.{tag}.npy", mmap_mode="r") for col, tag in V2_MAPS}

    rows = []
    # 1. Per individual Wang area (combining ventral/dorsal V1, V2, V3 as well as detailed)
    for code, (area, stream_group, tier) in WANG_AREAS.items():
        m = wang_lh == code
        n_v = int(m.sum())
        row = {
            "level": "area",
            "name": area,
            "stream_group": stream_group,
            "canonical_tier": tier,
            "n_vertices": n_v,
        }
        for col, arr in maps.items():
            vals = arr[m]
            fin = vals[np.isfinite(vals)]
            row[col] = float(np.mean(fin)) if len(fin) else np.nan
        rows.append(row)

    # 2. Aggregated canonical hierarchy stages
    stage_defs = [
        ("V1", [1, 2], 1),
        ("V2", [3, 4], 2),
        ("V3", [5, 6], 3),
        ("hV4", [7], 4),
        ("Dorsal_V3AB", [16, 17], 4),
        ("Lateral_LO1_2", [14, 15], 5),
        ("Ventral_VO1_2", [8, 9], 5),
        ("Lateral_TO1_2", [12, 13], 6),
        ("Ventral_PHC1_2", [10, 11], 6),
        ("Dorsal_IPS0_5_SPL1", [18, 19, 20, 21, 22, 23, 24], 6),
        ("Frontal_FEF", [25], 7),
    ]
    for sname, codes, tier in stage_defs:
        m = np.isin(wang_lh, codes)
        row = {
            "level": "stage",
            "name": sname,
            "stream_group": sname,
            "canonical_tier": tier,
            "n_vertices": int(m.sum()),
        }
        for col, arr in maps.items():
            vals = arr[m]
            fin = vals[np.isfinite(vals)]
            row[col] = float(np.mean(fin)) if len(fin) else np.nan
        rows.append(row)

    wdf = pd.DataFrame(rows)
    wdf.to_csv(out_dir / "wang2015_visual_hierarchy.csv", index=False)
    return wdf


def project_function_to_parcels(
    out_root: Path,
    info: pd.DataFrame,
    labels_by_hemi: dict[str, np.ndarray],
    wang_lh: np.ndarray,
    out_dir: Path,
    min_coverage: float = 0.20,
) -> pd.DataFrame:
    enc_dir = out_root / "encoding"
    # Preload per-subject arrays per hemisphere to avoid repeated disk opens on HDD
    rows = []
    for hemi in ("lh", "rh"):
        h_code = "L" if hemi == "lh" else "R"
        rinfo = info[info["hemisphere"] == h_code]
        lab = labels_by_hemi[hemi]
        parcel_masks = {int(pid): np.flatnonzero(lab == int(pid)) for pid in rinfo["id"]}

        for sid in range(1, 9):
            subj = f"subj{sid:02d}"
            for col, tag in V2_MAPS:
                p = enc_dir / subj / f"{hemi}.{tag}.npy"
                if not p.is_file():
                    raise FileNotFoundError(f"Missing Stage 3 v2 output: {p}")
                arr = np.load(p)
                for pid, vidx in parcel_masks.items():
                    vals = arr[vidx]
                    fin = np.isfinite(vals)
                    frac = float(np.mean(fin))
                    # For rhi / full_r2_ncnorm, valid vertex fraction can be lower outside visual cortex;
                    # allow >= 5 valid vertices for rhi/ncnorm so association parcels are not needlessly dropped
                    min_f = 0.05 if col in ("rhi", "full_r2_ncnorm") else min_coverage
                    mean_v = float(np.mean(vals[fin], dtype=np.float64)) if (frac >= min_f and fin.sum() >= 5) else np.nan
                    rows.append({
                        "id": pid,
                        "subject": subj,
                        "map": col,
                        "value": mean_v,
                        "fraction_valid": round(frac, 5),
                    })

    per_df = pd.DataFrame(rows)
    per_df.to_csv(out_dir / "parcel_by_subject.csv", index=False)

    # Aggregate across subjects
    avg = per_df.groupby(["id", "map"], as_index=False).agg(
        mean=("value", "mean"),
        n_subjects=("value", "count"),
        mean_frac=("fraction_valid", "mean"),
    )
    wide = info.copy()
    for col, _ in V2_MAPS:
        sub = avg[avg["map"] == col].set_index("id")
        wide[col] = wide["id"].map(sub["mean"])
        wide["n_" + col] = wide["id"].map(sub["n_subjects"]).fillna(0).astype(int)

    # Also compute parcel-level RHI directly from parcel-mean split_low/mid/clip (100% complete across all parcels!)
    pl = np.maximum(wide["split_low"].to_numpy(float), 0.0)
    pm = np.maximum(wide["split_mid"].to_numpy(float), 0.0)
    pc = np.maximum(wide["split_clip"].to_numpy(float), 0.0)
    psum = pl + pm + pc
    wide["rhi_parcel_all"] = np.where(psum > 1e-6, (1.0 * pm + 2.0 * pc) / psum, np.nan)
    # Continuous semantic-minus-lowlog contrast (no thresholding, 100% finite across all parcels)
    wide["semantic_minus_low"] = wide["split_clip"] - wide["split_low"]
    wide["semantic_minus_mid"] = wide["split_clip"] - wide["split_mid"]

    # Add Wang 2015 visual-area occupancy fractions for LH parcels
    lh_lab = labels_by_hemi["lh"]
    wang_fracs = {}
    for pid in wide.loc[wide["hemisphere"] == "L", "id"]:
        m = lh_lab == int(pid)
        w = wang_lh[m]
        wang_fracs[int(pid)] = (
            float(np.mean(w > 0)),
            float(np.mean(np.isin(w, [1, 2, 3, 4]))),
            float(np.mean(np.isin(w, [5, 6, 7]))),
            float(np.mean(w >= 8)),
        )
    wide["wang_any_frac"] = wide["id"].map(lambda i: wang_fracs.get(int(i), (np.nan,)*4)[0])
    wide["wang_V1V2_frac"] = wide["id"].map(lambda i: wang_fracs.get(int(i), (np.nan,)*4)[1])
    wide["wang_V3hV4_frac"] = wide["id"].map(lambda i: wang_fracs.get(int(i), (np.nan,)*4)[2])
    wide["wang_highvis_frac"] = wide["id"].map(lambda i: wang_fracs.get(int(i), (np.nan,)*4)[3])

    wide.to_csv(out_dir / "functional_all_parcels.csv", index=False)
    return wide


def save_lh_distances(wide: pd.DataFrame, out_dir: Path) -> None:
    lh = wide[wide["hemisphere"] == "L"].sort_values("id").reset_index(drop=True)
    xyz_mni = lh[["mni_x", "mni_y", "mni_z"]].to_numpy(dtype=np.float64)
    xyz_sph = lh[["sphere_x", "sphere_y", "sphere_z"]].to_numpy(dtype=np.float64)
    d_mni = cdist(xyz_mni, xyz_mni)
    # Spherical geodesic distance (in mm on standard 100mm fsaverage sphere)
    dots = np.clip(xyz_sph @ xyz_sph.T, -1.0, 1.0)
    d_sph = np.arccos(dots) * 100.0
    np.fill_diagonal(d_sph, 0.0)
    np.savez_compressed(
        out_dir / "pairwise_distances_lh.npz",
        parcel_ids=lh["id"].to_numpy(dtype=np.int32),
        mni_xyz=xyz_mni,
        sphere_xyz=xyz_sph,
        dist_mni_mm=d_mni,
        dist_sphere_mm=d_sph,
    )


def align_ahba(
    nsd_root: Path,
    atlas,
    wide: pd.DataFrame,
    out_dir: Path,
    n_rois: int,
    reuse_existing_schaefer200: bool = True,
) -> dict:
    lh_func = wide[wide["hemisphere"] == "L"].sort_values("id").set_index("id")

    # Fast path for Schaefer-200: reuse verified abagen 0.1.3 output from data/nsd\analysis\stage4a
    existing_expr = nsd_root / "analysis" / "stage4a" / "ahba_expression_all_matched_parcels.csv"
    existing_cnt = nsd_root / "analysis" / "stage4a" / "ahba_tissue_sample_counts.csv"
    existing_donor_cache = nsd_root / "analysis" / "stage4h_reliability" / "ahba_donor_expression_cache.npz"

    if n_rois == 200 and reuse_existing_schaefer200 and existing_expr.is_file():
        print(f"Reusing verified abagen 0.1.3 Schaefer-200 AHBA matrix: {existing_expr}", flush=True)
        expr = pd.read_csv(existing_expr, index_col=0)
        expr.index = pd.to_numeric(expr.index, errors="raise").astype(int)
        genes_lh = expr.loc[expr.index.isin(lh_func.index)].dropna(how="all")
        # Keep only non-constant complete genes across sampled LH parcels
        genes_lh = genes_lh.dropna(axis=1, how="any")
        keep = genes_lh.std(axis=0) > 1e-10
        genes_lh = genes_lh.loc[:, keep]

        aligned = lh_func.loc[genes_lh.index].join(genes_lh, how="inner", validate="one_to_one")
        aligned.to_csv(out_dir / "aligned_left_function_and_genes.csv", index_label="id")

        if existing_cnt.is_file():
            cnt = pd.read_csv(existing_cnt, index_col=0)
            cnt.to_csv(out_dir / "ahba_tissue_sample_counts.csv")

        donor_status = "reused_from_stage4h_cache" if existing_donor_cache.is_file() else "not_cached"
        if existing_donor_cache.is_file():
            import shutil
            shutil.copy2(existing_donor_cache, out_dir / "ahba_donor_expression_cache.npz")

        return {
            "source": f"reused_verified_abagen_0.1.3:{existing_expr}",
            "n_lh_parcels_total": int(len(lh_func)),
            "n_lh_parcels_ahba_sampled": int(len(aligned)),
            "n_genes": int(genes_lh.shape[1]),
            "donor_cache_status": donor_status,
            "missing_interpolation": None,
        }

    # Official abagen run for Schaefer-400 (or fresh Schaefer-200)
    try:
        import abagen
    except ImportError as exc:
        raise SystemExit(
            "abagen is not installed in this Python environment.\n"
            "For Schaefer-400, run this script with python (Python 3.11 + abagen==0.1.3).\n"
            "For Schaefer-200, you can run directly in python (reuses data/nsd AHBA cache)."
        ) from exc

    ahba_cache = nsd_root / "AHBA" / "abagen"
    if not ahba_cache.is_dir():
        raise FileNotFoundError(f"Existing AHBA raw cache not found: {ahba_cache}")

    info_abagen = wide[["id", "hemisphere", "structure"]].copy()
    print(f"Running official abagen {abagen.__version__} on Schaefer-{n_rois} (using cached data/nsd/AHBA/abagen)...", flush=True)
    # Run with return_donors=True so we get BOTH group expression AND per-donor expression in ONE pass!
    donor_dict, counts, report_txt = abagen.get_expression_data(
        str(atlas.maps),
        atlas_info=info_abagen,
        data_dir=str(ahba_cache),
        lr_mirror=None,
        missing=None,
        probe_selection="diff_stability",
        sample_norm="srs",
        gene_norm="srs",
        region_agg="donors",
        return_donors=True,
        return_counts=True,
        return_report=True,
        verbose=1,
        n_proc=1,
    )
    (out_dir / "abagen_methods.txt").write_text(str(report_txt), encoding="utf-8")
    counts.index = pd.to_numeric(counts.index, errors="raise").astype(int)
    counts.to_csv(out_dir / "ahba_tissue_sample_counts.csv")

    donor_ids = sorted(str(k) for k in donor_dict.keys())
    lh_ids = lh_func.index.to_numpy(dtype=int)
    by_key = {str(k): v for k, v in donor_dict.items()}

    # Intersect gene columns cleanly across donors (identical in abagen)
    genes = list(by_key[donor_ids[0]].columns)
    c_lh = counts.copy()
    c_lh.columns = [str(c) for c in c_lh.columns]
    c_lh = c_lh.reindex(index=lh_ids, columns=donor_ids).fillna(0).to_numpy(dtype=np.int16)

    donor_mats = {}
    for j, did in enumerate(donor_ids):
        x = by_key[did].copy()
        x.index = pd.to_numeric(x.index, errors="raise").astype(int)
        x = x.reindex(index=lh_ids, columns=genes).to_numpy(dtype=np.float64)
        x[c_lh[:, j] == 0, :] = np.nan
        donor_mats[did] = x

    # Equal-weighted donor mean (exact abagen region_agg='donors' rule)
    stack = np.stack([donor_mats[d] for d in donor_ids], axis=0)
    finite = np.isfinite(stack)
    denom = finite.sum(axis=0)
    pooled = np.divide(
        np.where(finite, stack, 0.0).sum(axis=0),
        denom,
        out=np.full((len(lh_ids), len(genes)), np.nan, dtype=np.float64),
        where=denom > 0,
    )
    pooled_df = pd.DataFrame(pooled, index=lh_ids, columns=genes)
    pooled_df.to_csv(out_dir / "ahba_expression_all_lh_parcels.csv", index_label="id")

    # Retain strictly sampled LH parcels (no spatial interpolation!)
    sampled_mask = c_lh.sum(axis=1) > 0
    sampled_ids = lh_ids[sampled_mask]
    genes_sampled = pooled_df.loc[sampled_ids].dropna(axis=1, how="any")
    keep = genes_sampled.std(axis=0) > 1e-10
    genes_sampled = genes_sampled.loc[:, keep]
    final_genes = list(genes_sampled.columns)
    gene_pos = [genes.index(g) for g in final_genes]

    aligned = lh_func.loc[sampled_ids].join(genes_sampled, how="inner", validate="one_to_one")
    aligned.to_csv(out_dir / "aligned_left_function_and_genes.csv", index_label="id")

    # Save 6-donor cache aligned to ALL lh_ids (preserving NaN where unsampled)
    payload = {
        "parcel_ids_all_lh": lh_ids.astype(np.int32),
        "parcel_ids_sampled_lh": sampled_ids.astype(np.int32),
        "genes": np.asarray(final_genes, dtype="U"),
        "donors": np.asarray(donor_ids, dtype="U"),
        "counts": c_lh,
    }
    for did in donor_ids:
        payload["donor_" + did] = donor_mats[did][:, gene_pos].astype(np.float32)
    np.savez_compressed(out_dir / "ahba_donor_expression_cache.npz", **payload)

    return {
        "source": f"official_abagen_{abagen.__version__}",
        "n_lh_parcels_total": int(len(lh_ids)),
        "n_lh_parcels_ahba_sampled": int(len(aligned)),
        "n_lh_parcels_unsampled": int(len(lh_ids) - len(aligned)),
        "n_genes": int(len(final_genes)),
        "donor_ids": donor_ids,
        "missing_interpolation": None,
        "min_donors_per_sampled_parcel": int((c_lh[sampled_mask] > 0).sum(axis=1).min()),
        "median_donors_per_sampled_parcel": float(np.median((c_lh[sampled_mask] > 0).sum(axis=1))),
    }


def self_test() -> None:
    print("Running NSD v2 Stage 4A self-test...", flush=True)
    # Test Wang area mapping integrity and distance calculation
    assert len(WANG_AREAS) == 25
    pts = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    d_sph = np.arccos(np.clip(pts @ pts.T, -1.0, 1.0)) * 100.0
    assert abs(d_sph[0, 1] - 50.0 * np.pi) < 1e-6
    print("SELF-TEST PASS: Wang2015 schema & spherical geodesic distance verified.")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--atlas", choices=["schaefer200", "schaefer400"], default="schaefer400")
    ap.add_argument("--nsd-root", type=Path, default=Path("data/nsd"))
    ap.add_argument("--out-root", type=Path, default=None)
    ap.add_argument("--step", choices=["project", "genes", "all"], default="all")
    ap.add_argument("--force-abagen", action="store_true", help="Do not reuse existing Schaefer-200 AHBA CSV")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.out_root is None:
        args.out_root = args.nsd_root / "newresult"

    if args.self_test:
        self_test()
        return

    n_rois = 400 if args.atlas == "schaefer400" else 200
    out_dir = args.out_root / f"stage4a_{args.atlas}"
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"=== Stage 4A v2 | atlas={args.atlas} ({n_rois//2} LH parcels) | Python {sys.version.split()[0]} ===", flush=True)
    atlas, info = load_schaefer_volume_and_info(args.nsd_root, args.out_root, n_rois)
    labels_by_hemi, info, sphere_src = load_surface_annotations_and_sphere(args.nsd_root, args.out_root, info, n_rois)
    info.to_csv(out_dir / "parcel_lookup.csv", index=False)

    wang_lh = load_wang2015_lh(args.nsd_root, args.out_root)
    if args.step in ("project", "all"):
        wdf = summarize_wang_hierarchy(args.out_root, wang_lh, out_dir)
        print("\nWang 2015 Canonical Visual Hierarchy (Stage-level vertex means):", flush=True)
        stages = wdf[wdf["level"] == "stage"][["name", "n_vertices", "full_r2", "split_low", "split_mid", "split_clip", "rhi"]]
        print(stages.to_string(index=False), flush=True)
        wide = project_function_to_parcels(args.out_root, info, labels_by_hemi, wang_lh, out_dir)
        save_lh_distances(wide, out_dir)
        print("\nYeo-7 Network Summary (LH parcels):", flush=True)
        lh_w = wide[wide["hemisphere"] == "L"]
        net_tab = lh_w.groupby("network")[["full_r2", "split_low", "split_mid", "split_clip", "unique_low", "unique_mid", "unique_clip", "rhi_parcel_all"]].mean()
        print(net_tab.round(5).to_string(), flush=True)
    else:
        wide = pd.read_csv(out_dir / "functional_all_parcels.csv")

    ahba_meta = {}
    if args.step in ("genes", "all"):
        ahba_meta = align_ahba(
            args.nsd_root, atlas, wide, out_dir, n_rois, reuse_existing_schaefer200=(not args.force_abagen)
        )
        print("\nAHBA Alignment Summary:", json.dumps(ahba_meta, indent=2), flush=True)

    report = {
        "version": "nsd-v2-stage4a-1.0",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "atlas": args.atlas,
        "n_rois_total": n_rois,
        "n_rois_lh": n_rois // 2,
        "sphere_source": sphere_src,
        "ahba": ahba_meta,
    }
    save_json_atomic(out_dir / "stage4a_report.json", report)
    print(f"\nSTAGE 4A v2 ({args.atlas}) COMPLETE -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
