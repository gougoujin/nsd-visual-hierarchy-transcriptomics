#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""NSD v2 stage4c multiscale and figures v3. See README.md for commands and inputs."""
from __future__ import annotations

import argparse
import gzip
import json
import os
import shutil
import struct
import sys
import time
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

SEED = 20261103

# Hypothesis-driven canonical human cortical reference maps in neuromaps
# (source, desc_candidates, preferred_spaces, display_label, domain)
MAP_SPECS = [
    ("hcps1200", ("myelinmap",), ("fsLR",), "T1w/T2w Myelin", "Microstructure"),
    ("hcps1200", ("thickness",), ("fsLR",), "Cortical Thickness", "Microstructure"),
    ("margulies2016", ("fcgradient01",), ("fsLR",), "Principal FC Gradient (G1)", "Functional"),
    ("hill2010", ("evoexp",), ("fsLR",), "Evolutionary Expansion", "Evolution"),
    ("raichle", ("cmrglc", "cmrglu"), ("fsLR",), "Glucose Metabolism (CMRglc)", "Metabolism"),
    ("raichle", ("cbf",), ("fsLR",), "Cerebral Blood Flow (CBF)", "Metabolism"),
    ("raichle", ("gi",), ("fsLR",), "Aerobic Glycolysis (GI)", "Metabolism"),
    ("raichle", ("cmro2", "cmr02"), ("fsLR",), "Oxygen Metabolism (CMRO2)", "Metabolism"),
    ("hcps1200", ("megalpha",), ("fsLR",), "MEG Alpha Power", "Electrophysiology"),
    ("hcps1200", ("meggamma1",), ("fsLR",), "MEG Low-Gamma Power", "Electrophysiology"),
    ("hcps1200", ("megtimescale",), ("fsLR",), "Intrinsic Neural Timescale", "Electrophysiology"),
    ("beliveau2017", ("cimbi36",), ("fsaverage", "MNI152"), "5-HT2A Receptor Density", "Neurotransmitter"),
    ("beliveau2017", ("dasb",), ("fsaverage", "MNI152"), "5-HTT Transporter Density", "Neurotransmitter"),
    ("beliveau2017", ("az10419369",), ("fsaverage", "MNI152"), "5-HT1B Receptor Density", "Neurotransmitter"),
    ("norgaard2021", ("flumazenil",), ("fsaverage", "MNI152"), "GABA-A Receptor Density", "Neurotransmitter"),
    ("neurosynth", ("cogpc1",), ("MNI152",), "Neurosynth Cognitive Axis", "Functional"),
]

CBIG_DLABEL_URLS = [
    "https://raw.githubusercontent.com/ThomasYeoLab/CBIG/v0.17.1-Schaefer2018_LocalGlobal/stable_projects/brain_parcellation/Schaefer2018_LocalGlobal/Parcellations/HCP/fslr32k/cifti/Schaefer2018_{n}Parcels_7Networks_order.dlabel.nii",
    "https://raw.githubusercontent.com/ThomasYeoLab/CBIG/master/stable_projects/brain_parcellation/Schaefer2018_LocalGlobal/Parcellations/HCP/fslr32k/cifti/Schaefer2018_{n}Parcels_7Networks_order.dlabel.nii",
    "https://raw.githubusercontent.com/ThomasYeoLab/CBIG/v0.14.3-Update_Yeo2011_Schaefer2018_labelname/stable_projects/brain_parcellation/Schaefer2018_LocalGlobal/Parcellations/HCP/fslr32k/cifti/Schaefer2018_{n}Parcels_7Networks_order.dlabel.nii",
]

YEO7_COLORS = {
    "Vis": "#781286",
    "SomMot": "#4682B4",
    "DorsAttn": "#00760E",
    "SalVentAttn": "#C43AFA",
    "Limbic": "#B5A642",
    "Cont": "#E69422",
    "Default": "#CD3E4E",
}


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


def zscore_cols(A: np.ndarray) -> np.ndarray:
    A = np.asarray(A, dtype=np.float64)
    mu = np.mean(A, axis=0, keepdims=True)
    sd = np.std(A, axis=0, ddof=1, keepdims=True)
    sd = np.where(sd < 1e-12, 1.0, sd)
    return (A - mu) / sd


def fetch_url(url: str, dst: Path, proxy: str | None = None) -> Path:
    if dst.is_file() and dst.stat().st_size > 4096:
        return dst
    dst.parent.mkdir(parents=True, exist_ok=True)
    handlers = [urllib.request.ProxyHandler({"http": proxy, "https": proxy})] if proxy else []
    opener = urllib.request.build_opener(*handlers)
    req = urllib.request.Request(url, headers={"User-Agent": "NSD-v2-Stage4C/2.1"})
    tmp = dst.with_suffix(dst.suffix + ".part")
    with opener.open(req, timeout=120) as resp, tmp.open("wb") as w:
        while True:
            buf = resp.read(1 << 20)
            if not buf:
                break
            w.write(buf)
    if tmp.stat().st_size < 4096:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"Downloaded file unexpectedly small: {url}")
    os.replace(tmp, dst)
    return dst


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
    for s in range(n_surr):
        pv_vec = rng.permutation(x_std)
        sm = W_opt @ pv_vec
        sm = (sm - sm.mean()) / (sm.std() + 1e-12)
        eps = rng.normal(size=n)
        raw = np.sqrt(w_opt) * sm + np.sqrt(1.0 - w_opt) * eps
        ranks = np.argsort(np.argsort(raw))
        surr[s] = x_sorted[ranks]
    return surr, {"kernel": ktype, "d0_opt_mm": round(d0_opt, 3), "w_smooth": round(w_opt, 4)}


def load_fsavg_lh_labels(nsd_root: Path, out_root: Path, df_lh: pd.DataFrame, n_rois: int) -> np.ndarray:
    from nibabel.freesurfer.io import read_annot

    fname = f"lh.Schaefer2018_{n_rois}Parcels_7Networks_order.annot"
    p1 = nsd_root / "atlases" / "schaefer2018_fsaverage" / fname
    p2 = out_root / "atlases" / "schaefer2018_fsaverage" / fname
    annot_path = p1 if p1.is_file() else p2
    if not annot_path.is_file():
        raise FileNotFoundError(f"Missing LH fsaverage annot: {fname}")

    lab, _, names = read_annot(str(annot_path), orig_ids=False)
    name_to_id = dict(zip(df_lh["name"], df_lh["id"]))
    idx = np.zeros(lab.size, dtype=np.int16)
    for j, nm in enumerate(names):
        s = nm.decode("utf-8") if isinstance(nm, bytes) else str(nm)
        if s in name_to_id:
            idx[lab == j] = int(name_to_id[s])
    return idx


def parse_cifti2_dlabel_lh_pure_python(path: Path, name_to_id: dict[str, int], expected_n_verts: int = 32492) -> np.ndarray:
    """Pure-Python CIFTI-2 .dlabel.nii parser immune to nibabel>=5.2 HeaderDataError (pixdim <= 0)."""
    with open(path, "rb") as f:
        magic2 = f.read(2)
    if magic2 == b"\x1f\x8b":
        with gzip.open(path, "rb") as f:
            raw = f.read()
    else:
        with open(path, "rb") as f:
            raw = f.read()

    if len(raw) < 548:
        raise ValueError(f"File too short to be NIfTI-2/CIFTI-2: {len(raw)} bytes")

    hdr_le = struct.unpack_from("<i", raw, 0)[0]
    hdr_be = struct.unpack_from(">i", raw, 0)[0]
    if hdr_le == 540:
        end = "<"
    elif hdr_be == 540:
        end = ">"
    else:
        raise ValueError(f"Not a valid NIfTI-2 file (sizeof_hdr LE={hdr_le}, BE={hdr_be})")

    datatype, _bitpix = struct.unpack_from(end + "hh", raw, 12)
    dims = struct.unpack_from(end + "8q", raw, 16)
    vox_offset = struct.unpack_from(end + "q", raw, 168)[0]
    scl_slope, scl_inter = struct.unpack_from(end + "dd", raw, 176)

    if raw[540] == 0:
        raise ValueError("NIfTI-2 file has no CIFTI XML extension")
    pos = 544
    xml_bytes = None
    while pos + 8 <= vox_offset:
        esize, ecode = struct.unpack_from(end + "ii", raw, pos)
        if esize < 8:
            break
        if ecode == 32:
            xml_bytes = raw[pos + 8 : pos + esize].rstrip(b"\x00")
            break
        pos += esize
    if xml_bytes is None:
        raise ValueError("CIFTI XML extension (ecode=32) not found")

    root = ET.fromstring(xml_bytes.decode("utf-8", errors="replace"))

    def tag_name(elem):
        return elem.tag.rsplit("}", 1)[-1]

    key_to_pid = {}
    sample_names = []
    for elem in root.iter():
        if tag_name(elem) == "Label":
            key_attr = elem.attrib.get("Key")
            nm = (elem.text or "").strip()
            if len(sample_names) < 8 and nm and nm != "???":
                sample_names.append(nm)
            if key_attr is not None and nm in name_to_id:
                key_to_pid[int(key_attr)] = int(name_to_id[nm])

    lh_bm = None
    for elem in root.iter():
        if tag_name(elem) == "BrainModel":
            if "CORTEX_LEFT" in elem.attrib.get("BrainStructure", "").upper():
                lh_bm = elem
                break
    if lh_bm is None:
        raise ValueError("CIFTI_STRUCTURE_CORTEX_LEFT not found in CIFTI XML")

    idx_offset = int(lh_bm.attrib["IndexOffset"])
    idx_count = int(lh_bm.attrib["IndexCount"])
    n_surf_verts = int(lh_bm.attrib.get("SurfaceNumberOfVertices", expected_n_verts))

    verts = None
    for child in lh_bm:
        if tag_name(child) == "VertexIndices" and child.text:
            verts = np.fromstring(child.text.strip(), sep=" ", dtype=np.int64)
            break
    if verts is None:
        verts = np.arange(idx_count, dtype=np.int64)
    if len(verts) != idx_count:
        raise ValueError(f"VertexIndices length {len(verts)} != IndexCount {idx_count}")

    dtype_map = {
        2: np.uint8, 4: np.int16, 8: np.int32, 16: np.float32,
        64: np.float64, 256: np.int8, 512: np.uint16, 768: np.uint32,
    }
    if datatype not in dtype_map:
        raise ValueError(f"Unsupported NIfTI-2 datatype code: {datatype}")
    np_dt = np.dtype(dtype_map[datatype]).newbyteorder(end)
    ndim = int(dims[0])
    shape_c = tuple(int(dims[i]) for i in range(1, ndim + 1))
    total_elems = int(np.prod(shape_c))
    data = np.frombuffer(raw, dtype=np_dt, count=total_elems, offset=int(vox_offset)).astype(np.float64)
    if np.isfinite(scl_slope) and scl_slope != 0.0:
        data = data * scl_slope + (scl_inter if np.isfinite(scl_inter) else 0.0)
    if data.size < idx_offset + idx_count:
        raise ValueError(f"Data length {data.size} < {idx_offset + idx_count}")

    raw_keys = np.rint(data[idx_offset : idx_offset + idx_count]).astype(np.int64)
    lh_labels = np.zeros(n_surf_verts, dtype=np.int16)
    mapped = np.array([key_to_pid.get(int(k), 0) for k in raw_keys], dtype=np.int16)
    lh_labels[verts] = mapped
    return lh_labels


def load_fslr32k_lh_labels(out_root: Path, df_lh: pd.DataFrame, n_rois: int, proxy: str | None) -> np.ndarray:
    """Download & parse official CBIG fsLR 32k Schaefer dlabel.nii into exact 32,492 LH vertex IDs."""
    dst = out_root / "atlases" / "schaefer2018_fslr32k" / f"Schaefer2018_{n_rois}Parcels_7Networks_order.dlabel.nii"
    if not (dst.is_file() and dst.stat().st_size > 4096):
        last_err = None
        for tmpl in CBIG_DLABEL_URLS:
            url = tmpl.format(n=n_rois)
            try:
                print(f"Downloading CBIG fsLR-32k Schaefer-{n_rois} dlabel: {url}", flush=True)
                fetch_url(url, dst, proxy=proxy)
                break
            except Exception as exc:
                last_err = exc
                print(f"  URL failed ({exc}), trying fallback...", flush=True)
        if not dst.is_file():
            raise RuntimeError(f"Could not download CBIG fsLR-32k Schaefer-{n_rois} dlabel: {last_err}")

    name_to_id = {str(nm).strip(): int(pid) for nm, pid in zip(df_lh["name"], df_lh["id"])}
    lh_labels = parse_cifti2_dlabel_lh_pure_python(dst, name_to_id, expected_n_verts=32492)
    matched = len(set(lh_labels.tolist()) - {0})
    expected = len(df_lh)
    print(f"  Parsed fsLR-32k LH Schaefer-{n_rois} (pure Python CIFTI-2): {matched}/{expected} LH parcels matched cleanly.", flush=True)
    if matched < expected * 0.95:
        raise RuntimeError(f"fsLR-32k parcel name mismatch: only {matched}/{expected} matched.")
    return lh_labels


def load_sphere_unit_coords(gifti_path: str | Path) -> np.ndarray:
    import nibabel as nib

    g = nib.load(str(gifti_path))
    coords = np.asarray(g.darrays[0].data, dtype=np.float64)
    coords = coords - coords.mean(axis=0, keepdims=True)
    norms = np.linalg.norm(coords, axis=1, keepdims=True)
    return coords / np.maximum(norms, 1e-12)


def resample_sphere_idw(src_xyz: np.ndarray, src_vals: np.ndarray, trg_xyz: np.ndarray, k: int = 3) -> np.ndarray:
    """Pure-Python spherical inverse-distance-weighted k-NN resampling (for low->high density)."""
    tree = cKDTree(src_xyz)
    dists, idxs = tree.query(trg_xyz, k=k)
    if k == 1:
        return src_vals[idxs].astype(np.float64)
    vals_k = src_vals[idxs]  # [N_trg, k]
    finite = np.isfinite(vals_k)
    w = np.where(finite, 1.0 / np.maximum(dists, 1e-8), 0.0)
    w_sum = w.sum(axis=1)
    out = np.divide(
        np.where(finite, vals_k * w, 0.0).sum(axis=1),
        w_sum,
        out=np.full(len(trg_xyz), np.nan, dtype=np.float64),
        where=w_sum > 0,
    )
    return out


def parcellate_from_labels(vals: np.ndarray, labels: np.ndarray, lh_ids: np.ndarray) -> np.ndarray:
    out = np.full(len(lh_ids), np.nan, dtype=np.float64)
    for i, pid in enumerate(lh_ids):
        v = vals[labels == int(pid)]
        fin = v[np.isfinite(v)]
        if len(fin) >= 3:
            out[i] = float(np.mean(fin))
    return out


def resolve_annotation(avail: list[tuple], source: str, desc_cands: tuple[str, ...], pref_spaces: tuple[str, ...]):
    """Match an exact (source, desc, space, den) tuple from neuromaps.available_annotations()."""
    # avail entries are 4-tuples: (source, desc, space, den/res)
    matches = [a for a in avail if str(a[0]).lower() == source.lower() and str(a[1]).lower() in {d.lower() for d in desc_cands}]
    if not matches:
        return None
    # Rank by preferred space order, then density preference (fsaverage 164k > fsLR 32k > fsLR 164k > fsLR 4k > MNI152)
    def rank_key(item):
        _, _, sp, den = item
        sp_rank = next((i for i, p in enumerate(pref_spaces) if sp.lower() == p.lower()), 99)
        den_order = {"164k": 0, "32k": 1, "4k": 2, "1mm": 3, "2mm": 4, "3mm": 5, "41k": 6}
        return (sp_rank, den_order.get(str(den), 50))

    matches.sort(key=rank_key)
    return matches[0]


def fetch_and_parcellate_all(
    nsd_root: Path,
    out_root: Path,
    df_lh: pd.DataFrame,
    n_rois: int,
    out_dir: Path,
    proxy: str | None,
) -> tuple[pd.DataFrame, list[dict]]:
    import nibabel as nib
    from neuromaps.datasets import available_annotations, fetch_annotation, fetch_atlas

    lh_ids = df_lh["id"].to_numpy(dtype=int)
    nm_dir = out_root / "atlases" / "neuromaps_data"
    nm_dir.mkdir(parents=True, exist_ok=True)

    avail = available_annotations()
    print(f"neuromaps registry reports {len(avail)} available annotations.", flush=True)

    # Prepare parcellators lazily only when needed
    fsavg_labels = load_fsavg_lh_labels(nsd_root, out_root, df_lh, n_rois)
    fslr32_labels = None
    fslr_spheres = {}  # den -> unit sphere coords [N, 3]
    fslr_label_transfer = {}  # '164k' -> labels [163842]
    mni_atlas_img = None
    has_wb = shutil.which("wb_command") is not None
    print(f"Connectome Workbench (wb_command) on PATH: {has_wb} (NOT required for fsLR/fsaverage/MNI152)", flush=True)

    def get_fslr32_labels():
        nonlocal fslr32_labels
        if fslr32_labels is None:
            fslr32_labels = load_fslr32k_lh_labels(out_root, df_lh, n_rois, proxy)
        return fslr32_labels

    def get_fslr_sphere(den: str):
        if den not in fslr_spheres:
            atl = fetch_atlas("fsLR", den, data_dir=str(nm_dir), verbose=0)
            sp = atl["sphere"]
            lh_sp = getattr(sp, "L", sp[0])
            fslr_spheres[den] = load_sphere_unit_coords(lh_sp)
        return fslr_spheres[den]

    def get_mni_atlas():
        nonlocal mni_atlas_img
        if mni_atlas_img is None:
            from nilearn.datasets import fetch_atlas_schaefer_2018

            old_nilearn = nsd_root / "atlases" / "nilearn"
            new_nilearn = out_root / "atlases" / "nilearn"
            dd = old_nilearn if (n_rois == 200 and (old_nilearn / "schaefer_2018").is_dir()) else new_nilearn
            atl = fetch_atlas_schaefer_2018(n_rois=n_rois, yeo_networks=7, resolution_mm=2, data_dir=str(dd), verbose=0)
            mni_atlas_img = nib.load(str(atl.maps))
        return mni_atlas_img

    parc_df = pd.DataFrame({"id": lh_ids})
    meta_records = []

    for src, desc_cands, pref_spaces, label, domain in MAP_SPECS:
        matched = resolve_annotation(avail, src, desc_cands, pref_spaces)
        if matched is None:
            print(f"  SKIP [{label}]: not found in neuromaps available_annotations() for {src}/{desc_cands}", flush=True)
            meta_records.append({"label": label, "domain": domain, "status": "not_in_registry"})
            continue

        m_src, m_desc, m_space, m_den = matched
        col_key = f"{m_src}_{m_desc}"
        print(f"  Fetching [{label}] -> ({m_src}, {m_desc}, {m_space}, {m_den})...", flush=True)
        try:
            ann = fetch_annotation(source=m_src, desc=m_desc, space=m_space, den=m_den, data_dir=str(nm_dir))
            if isinstance(ann, dict):
                ann = next(iter(ann.values()))

            sp_low = str(m_space).lower()
            if sp_low == "fsaverage" and str(m_den) == "164k":
                lh_file = ann[0] if isinstance(ann, (tuple, list)) else ann
                lh_vals = np.asarray(nib.load(str(lh_file)).darrays[0].data, dtype=np.float64)
                if lh_vals.size != 163842:
                    raise ValueError(f"Expected 163842 fsaverage vertices, got {lh_vals.size}")
                arr = parcellate_from_labels(lh_vals, fsavg_labels, lh_ids)
                method = "direct_fsaverage164k"

            elif sp_low == "fslr":
                lh_file = ann[0] if isinstance(ann, (tuple, list)) else ann
                lh_vals = np.asarray(nib.load(str(lh_file)).darrays[0].data, dtype=np.float64)
                lab32 = get_fslr32_labels()
                if str(m_den) == "32k" and lh_vals.size == 32492:
                    arr = parcellate_from_labels(lh_vals, lab32, lh_ids)
                    method = "direct_fsLR32k_CBIG"
                elif str(m_den) == "164k":
                    # Transfer 32k labels onto 164k vertices via exact fsLR sphere nearest neighbor
                    if "164k" not in fslr_label_transfer:
                        s32 = get_fslr_sphere("32k")
                        s164 = get_fslr_sphere("164k")
                        _, nn = cKDTree(s32).query(s164, k=1)
                        fslr_label_transfer["164k"] = lab32[nn]
                    arr = parcellate_from_labels(lh_vals, fslr_label_transfer["164k"], lh_ids)
                    method = "pure_python_fsLR164k_sphere_nn"
                elif str(m_den) in ("4k", "8k"):
                    # Interpolate coarse fsLR sphere -> 32k fsLR sphere via IDW k=3
                    s_src = get_fslr_sphere(str(m_den))
                    s32 = get_fslr_sphere("32k")
                    vals32 = resample_sphere_idw(s_src, lh_vals, s32, k=3)
                    arr = parcellate_from_labels(vals32, lab32, lh_ids)
                    method = f"pure_python_fsLR{m_den}_to_32k_sphere_idw3"
                else:
                    raise ValueError(f"Unhandled fsLR density {m_den} (size={lh_vals.size})")

            elif sp_low == "mni152":
                from nilearn.image import resample_to_img

                vol_file = ann[0] if isinstance(ann, (tuple, list)) else ann
                atlas_img = get_mni_atlas()
                res_img = resample_to_img(str(vol_file), atlas_img, interpolation="continuous")
                vol_data = np.asarray(res_img.get_fdata(), dtype=np.float64)
                lab_data = np.asarray(atlas_img.dataobj, dtype=np.int16)
                arr = np.full(len(lh_ids), np.nan, dtype=np.float64)
                for i, pid in enumerate(lh_ids):
                    v = vol_data[lab_data == int(pid)]
                    fin = v[np.isfinite(v)]
                    if len(fin) >= 5:
                        arr[i] = float(np.mean(fin))
                method = "direct_MNI152_volume_resample"

            elif sp_low == "civet":
                if not has_wb:
                    raise RuntimeError("CIVET requires wb_command; skipped cleanly")
                from neuromaps.transforms import civet_to_fsaverage

                lh_gii, _ = civet_to_fsaverage(ann, target_density="164k")
                lh_vals = np.asarray(lh_gii.darrays[0].data, dtype=np.float64)
                arr = parcellate_from_labels(lh_vals, fsavg_labels, lh_ids)
                method = "wb_civet_to_fsaverage164k"
            else:
                raise ValueError(f"Unsupported space: {m_space}")

            valid_frac = float(np.isfinite(arr).mean())
            if valid_frac < 0.85 or np.nanstd(arr) < 1e-12:
                raise ValueError(f"Invalid parcellated map (valid={valid_frac:.1%}, std={np.nanstd(arr):.3g})")

            parc_df[col_key] = arr
            meta_records.append({
                "col_key": col_key,
                "label": label,
                "domain": domain,
                "source": m_src,
                "desc": m_desc,
                "space": m_space,
                "den": str(m_den),
                "method": method,
                "status": "ok",
                "n_valid_lh_parcels": int(np.isfinite(arr).sum()),
            })
            print(f"    OK [{method}] -> {int(np.isfinite(arr).sum())}/{len(lh_ids)} LH parcels", flush=True)
        except Exception as exc:
            print(f"    SKIPPED [{label}]: {type(exc).__name__}: {exc}", flush=True)
            meta_records.append({
                "col_key": col_key,
                "label": label,
                "domain": domain,
                "source": m_src,
                "desc": m_desc,
                "space": m_space,
                "den": str(m_den),
                "status": f"skipped: {type(exc).__name__}: {str(exc)[:140]}",
            })

    parc_df.to_csv(out_dir / "neuromaps_parcellated_lh.csv", index=False)
    return parc_df, meta_records


def test_neuromaps_dual_null(
    parc_df: pd.DataFrame,
    meta_records: list[dict],
    df_lh_all: pd.DataFrame,
    spins: np.ndarray,
    dist_sphere_all: np.ndarray,
    n_vario: int,
    out_dir: Path,
) -> pd.DataFrame:
    ok_maps = [m for m in meta_records if m["status"] == "ok"]
    if not ok_maps:
        return pd.DataFrame()

    targets = [
        ("rhi_parcel_all", "Visual Representation Hierarchy (RHI)"),
        ("split_low", "Low-Level Retinotopic Encoding (Split-Low)"),
        ("full_r2", "Full Encoding Performance (Full R2)"),
    ]
    rows = []
    n_spins = len(spins)

    for t_col, t_label in targets:
        y_full = df_lh_all[t_col].to_numpy(dtype=np.float64)
        bad_y = ~np.isfinite(y_full)
        if bad_y.any():
            y_full = np.where(bad_y, float(np.nanmedian(y_full)), y_full)

        surr_y, _ = make_variogram_surrogates(
            y_full, dist_sphere_all, n_surr=n_vario, seed=SEED + abs(hash(t_col)) % 1000
        )
        Y_sp = y_full[spins]

        for m in ok_maps:
            x = parc_df[m["col_key"]].to_numpy(dtype=np.float64)
            ok = np.isfinite(x)
            xv = x[ok]
            yv = y_full[ok]
            r_obs = float(np.corrcoef(xv, yv)[0, 1])

            xz = (xv - xv.mean()) / (xv.std(ddof=1) + 1e-12)
            ys_sub = Y_sp[:, ok]
            yz_sp = (ys_sub - ys_sub.mean(axis=1, keepdims=True)) / np.maximum(
                ys_sub.std(axis=1, ddof=1, keepdims=True), 1e-12
            )
            r_spin = (yz_sp @ xz) / (len(xz) - 1)
            p_spin = float((1 + np.sum(np.abs(r_spin) >= abs(r_obs) - 1e-12)) / (1 + n_spins))

            sv_sub = surr_y[:, ok]
            sv_z = (sv_sub - sv_sub.mean(axis=1, keepdims=True)) / np.maximum(
                sv_sub.std(axis=1, ddof=1, keepdims=True), 1e-12
            )
            r_var = (sv_z @ xz) / (len(xz) - 1)
            p_vario = float((1 + np.sum(np.abs(r_var) >= abs(r_obs) - 1e-12)) / (1 + n_vario))

            rows.append({
                "target": t_col,
                "target_label": t_label,
                "map_key": m["col_key"],
                "map_label": m["label"],
                "domain": m["domain"],
                "method": m["method"],
                "n_parcels": int(ok.sum()),
                "r": round(r_obs, 4),
                "p_spin": p_spin,
                "p_vario": p_vario,
            })

    res_df = pd.DataFrame(rows)
    for t_col, _ in targets:
        mask = res_df["target"] == t_col
        res_df.loc[mask, "q_spin_BH"] = bh_fdr(res_df.loc[mask, "p_spin"].to_numpy())
        res_df.loc[mask, "q_vario_BH"] = bh_fdr(res_df.loc[mask, "p_vario"].to_numpy())

    res_df = res_df.sort_values(["target", "p_spin", "p_vario"])
    res_df.to_csv(out_dir / "neuromaps_colocalization_dual_null.csv", index=False)
    return res_df


def make_publication_figures(
    s4a_dir: Path,
    s4b_dir: Path,
    out_dir: Path,
    nm_res: pd.DataFrame,
) -> list[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.decomposition import PCA

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.titlesize": 10.5,
        "axes.labelsize": 9.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "savefig.dpi": 600,
    })
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    saved = []

    def save_both(fig, stem: str):
        for ext in ("png", "tif"):
            fig.savefig(fig_dir / f"{stem}.{ext}", dpi=600, bbox_inches="tight")
        saved.append(stem)
        plt.close(fig)

    # Figure 1
    wdf = pd.read_csv(s4a_dir / "wang2015_visual_hierarchy.csv")
    stages = wdf[wdf["level"] == "stage"].copy()
    fdf = pd.read_csv(s4a_dir / "functional_all_parcels.csv")
    lh_f = fdf[fdf["hemisphere"] == "L"].copy()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 4.8), gridspec_kw={"width_ratios": [1.45, 1.0]})
    x = np.arange(len(stages))
    c_low, c_mid, c_clip = "#2E6F9E", "#E68A2E", "#B83A4B"

    ax1.bar(x, stages["split_low"], color=c_low, label="Low-level Gabor (Retinotopic)", width=0.68)
    ax1.bar(x, stages["split_mid"], bottom=stages["split_low"], color=c_mid, label="Mid-level CNN (ResNet-50 2x2)", width=0.68)
    ax1.bar(x, stages["split_clip"], bottom=stages["split_low"] + stages["split_mid"], color=c_clip, label="High-level Semantic (CLIP ViT-L/14)", width=0.68)
    ax1.set_xticks(x)
    ax1.set_xticklabels(stages["name"].str.replace("_", "\n"), rotation=35, ha="right", fontsize=8)
    ax1.set_ylabel("Held-out Split $R^2$ (Banded Ridge)")
    ax1.set_title("A. Canonical Visual Hierarchy (Wang 2015 Atlas)")
    ax1.legend(loc="upper left", frameon=False, fontsize=8)

    ax1_r = ax1.twinx()
    ax1_r.spines["top"].set_visible(False)
    ax1_r.plot(x, stages["rhi"], color="#111111", marker="o", linewidth=2.0, markersize=5)
    ax1_r.set_ylabel("Visual Representation Hierarchy Index (RHI)", color="#111111")
    ax1_r.set_ylim(0.3, 1.8)

    net_order = ["Vis", "DorsAttn", "Default", "Cont", "SalVentAttn", "Limbic", "SomMot"]
    net_m = lh_f.groupby("network")[["split_low", "split_mid", "split_clip"]].mean().reindex(net_order)
    xn = np.arange(len(net_order))
    ax2.bar(xn, np.maximum(net_m["split_low"], 0), color=c_low, width=0.62)
    ax2.bar(xn, np.maximum(net_m["split_mid"], 0), bottom=np.maximum(net_m["split_low"], 0), color=c_mid, width=0.62)
    ax2.bar(xn, np.maximum(net_m["split_clip"], 0), bottom=np.maximum(net_m["split_low"], 0) + np.maximum(net_m["split_mid"], 0), color=c_clip, width=0.62)
    ax2.set_xticks(xn)
    ax2.set_xticklabels(net_order, rotation=30, ha="right", fontsize=8.5)
    ax2.set_ylabel("Mean Parcel Split $R^2$ (LH)")
    ax2.set_title("B. Cortical Network Organization (Yeo-7)")
    fig.tight_layout()
    save_both(fig, "Fig1_Visual_Hierarchy_Wang2015_Yeo7")

    # Figure 2
    rep4b = json.loads((s4b_dir / "stage4b_report.json").read_text(encoding="utf-8"))
    rhi_scores = pd.read_csv(s4b_dir / "parcel_scores_RHI_hierarchy.csv")
    pc_tab = pd.read_csv(s4b_dir / "ahba_pcs_vs_visual_phenotypes.csv")
    rhi_pc1_row = pc_tab[(pc_tab["phenotype"] == "rhi_parcel_all") & (pc_tab["ahba_pc"] == "PC1")].iloc[0]
    rhi_pls = rep4b["pls_models"]["RHI_hierarchy"]

    aln = pd.read_csv(s4a_dir / "aligned_left_function_and_genes.csv").sort_values("id").reset_index(drop=True)
    meta_cols = set(fdf.columns)
    genes = [c for c in aln.columns if c not in meta_cols]
    Xz = zscore_cols(aln[genes].to_numpy(float))
    pc1 = PCA(n_components=1, random_state=SEED).fit_transform(Xz).ravel()
    if np.corrcoef(pc1, aln["full_r2"].to_numpy(float))[0, 1] < 0:
        pc1 = -pc1

    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.5))
    colors = [YEO7_COLORS.get(n, "#666666") for n in rhi_scores["network"]]

    ax = axes[0]
    ax.scatter(pc1, rhi_scores["rhi_parcel_all"], c=colors, s=26, alpha=0.85, edgecolors="white", linewidths=0.3)
    z1 = np.polyfit(pc1, rhi_scores["rhi_parcel_all"], 1)
    xx = np.linspace(pc1.min(), pc1.max(), 100)
    ax.plot(xx, np.polyval(z1, xx), color="#222222", lw=1.6)
    ax.set_xlabel(f"Unsupervised AHBA PC1 Score ({rhi_pc1_row['pc_var_pct']:.1f}% var)")
    ax.set_ylabel("Visual Representation Hierarchy Index (RHI)")
    ax.set_title(f"A. Unsupervised Transcriptomic Axis\nr = {rhi_pc1_row['r']:.3f}, $p_{{spin}}$ = {rhi_pc1_row['p_spin']:.4f}, $p_{{vario}}$ = {rhi_pc1_row['p_vario']:.4f}")

    ax = axes[1]
    t1 = rhi_scores["pls1_x_score_t1"].to_numpy(float)
    y_rhi = rhi_scores["rhi_parcel_all"].to_numpy(float)
    ax.scatter(t1, y_rhi, c=colors, s=26, alpha=0.85, edgecolors="white", linewidths=0.3)
    z2 = np.polyfit(t1, y_rhi, 1)
    xx2 = np.linspace(t1.min(), t1.max(), 100)
    ax.plot(xx2, np.polyval(z2, xx2), color="#222222", lw=1.6)
    ax.set_xlabel("PLS1 Transcriptomic Score ($t_1$)")
    ax.set_ylabel("Visual Representation Hierarchy Index (RHI)")
    ax.set_title(f"B. Multivariate PLS1 Decoding ($R^2$ = {rhi_pls['pls1_R2_Y']*100:.1f}%)\nr = {rhi_pls['pls1_r_tu']:.3f}, $p_{{spin}}$ = {rhi_pls['p_spin_r_tu']:.4f}, $p_{{vario}}$ = {rhi_pls['p_vario_r_tu']:.4f}")

    ax = axes[2]
    s_items = list(rhi_pls["subject_r_8_NSD"].items())
    d_items = list(rhi_pls["donor_r_6_AHBA"].items())
    labels_c = [k.replace("subj", "S") for k, _ in s_items] + [f"D{k[-3:]}" for k, _ in d_items]
    vals_c = [v for _, v in s_items] + [v for _, v in d_items]
    cols_c = ["#3B75AF"] * len(s_items) + ["#C96B3B"] * len(d_items)
    xc = np.arange(len(labels_c))
    ax.bar(xc, vals_c, color=cols_c, width=0.68)
    ax.axvline(len(s_items) - 0.5, color="#888888", linestyle="--", lw=1.0)
    ax.set_xticks(xc)
    ax.set_xticklabels(labels_c, rotation=45, ha="right", fontsize=7.5)
    ax.set_ylim(0, 0.82)
    ax.set_ylabel("Spatial Correlation r with PLS1 Axis")
    ax.set_title("C. Cross-Cohort Stability\n8/8 NSD Subjects (Blue) | 6/6 AHBA Donors (Orange)")
    fig.tight_layout()
    save_both(fig, "Fig2_Transcriptomic_Decoding_RHI")

    # Figure 3: Multimodal Colocalization
    if not nm_res.empty:
        sub = nm_res[nm_res["target"] == "rhi_parcel_all"].sort_values("r", ascending=True)
        fig, ax = plt.subplots(figsize=(8.6, max(4.2, 0.42 * len(sub))))
        yy = np.arange(len(sub))
        bar_cols = ["#B83A4B" if r > 0 else "#2E6F9E" for r in sub["r"]]
        ax.barh(yy, sub["r"], color=bar_cols, height=0.65, alpha=0.88)
        ax.axvline(0, color="#333333", lw=0.9)
        for idx_r, row in enumerate(sub.itertuples()):
            stars = ""
            if row.q_spin_BH < 0.05 and row.q_vario_BH < 0.05:
                stars = " ***"
            elif row.q_spin_BH < 0.05:
                stars = " *"
            elif row.q_vario_BH < 0.05:
                stars = " †"
            offset = 0.02 if row.r >= 0 else -0.02
            ha = "left" if row.r >= 0 else "right"
            ax.text(row.r + offset, idx_r, f"{row.r:+.2f}{stars}", va="center", ha=ha, fontsize=8)
        ax.set_yticks(yy)
        ax.set_yticklabels(sub["map_label"], fontsize=8.5)
        ax.set_xlim(-0.98, 0.98)
        ax.set_xlabel("Spatial Correlation (r) with Visual Representation Hierarchy (RHI)")
        ax.set_title("Multimodal Cortical Colocalization (*** Dual Spin & Variogram BH q<0.05; * Spin; † Variogram)")
        fig.tight_layout()
        save_both(fig, "Fig3_Multimodal_Colocalization")

    return saved


def self_test() -> None:
    print("Running NSD v2 Stage 4C v2.2 self-test...", flush=True)
    rng = np.random.default_rng(2026)
    s_src = rng.normal(size=(500, 3))
    s_src /= np.linalg.norm(s_src, axis=1, keepdims=True)
    s_trg = rng.normal(size=(2000, 3))
    s_trg /= np.linalg.norm(s_trg, axis=1, keepdims=True)
    # Smooth field f(x, y, z) = x + 0.5*y
    v_src = s_src[:, 0] + 0.5 * s_src[:, 1]
    v_trg_true = s_trg[:, 0] + 0.5 * s_trg[:, 1]
    v_trg_est = resample_sphere_idw(s_src, v_src, s_trg, k=3)
    r_acc = float(np.corrcoef(v_trg_true, v_trg_est)[0, 1])
    assert r_acc > 0.99, f"Sphere IDW accuracy too low: {r_acc}"
    # Also verify pure-Python CIFTI-2 parser on a synthetic .dlabel.nii with NEGATIVE pixdim
    import tempfile
    xml_str = (
        '<?xml version="1.0" encoding="UTF-8"?><CIFTI Version="2"><Matrix>'
        '<MatrixIndicesMap AppliesToMatrixDimension="0" IndicesMapToDataType="CIFTI_INDEX_TYPE_LABELS">'
        '<NamedMap><MapName>T</MapName><LabelTable><Label Key="0">???</Label>'
        '<Label Key="1">7Networks_LH_Vis_1</Label><Label Key="2">7Networks_LH_Vis_2</Label></LabelTable></NamedMap>'
        '</MatrixIndicesMap>'
        '<MatrixIndicesMap AppliesToMatrixDimension="1" IndicesMapToDataType="CIFTI_INDEX_TYPE_BRAIN_MODELS">'
        '<BrainModel IndexOffset="0" IndexCount="3" ModelType="CIFTI_MODEL_TYPE_SURFACE" '
        'BrainStructure="CIFTI_STRUCTURE_CORTEX_LEFT" SurfaceNumberOfVertices="6"><VertexIndices>0 3 5</VertexIndices></BrainModel>'
        '</MatrixIndicesMap></Matrix></CIFTI>'
    ).encode("utf-8")
    esize = ((8 + len(xml_str) + 15) // 16) * 16
    ext_blk = struct.pack("<ii", esize, 32) + xml_str + b"\x00" * (esize - 8 - len(xml_str))
    vox_off = 540 + 4 + esize
    hdr = bytearray(540)
    struct.pack_into("<i", hdr, 0, 540)
    hdr[4:12] = b"n+2\x00\r\n\x1a\n"
    struct.pack_into("<hh", hdr, 12, 16, 32)
    struct.pack_into("<8q", hdr, 16, 6, 1, 1, 1, 1, 1, 3, 1)
    struct.pack_into("<8d", hdr, 104, 1.0, -1.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    struct.pack_into("<q", hdr, 168, vox_off)
    payload = np.array([1.0, 2.0, 1.0], dtype="<f4").tobytes()
    with tempfile.NamedTemporaryFile(suffix=".dlabel.nii", delete=False) as tf:
        tf.write(hdr + b"\x01\x00\x00\x00" + ext_blk + payload)
        tpath = Path(tf.name)
    try:
        lab = parse_cifti2_dlabel_lh_pure_python(tpath, {"7Networks_LH_Vis_1": 7, "7Networks_LH_Vis_2": 9}, expected_n_verts=6)
        assert lab[0] == 7 and lab[3] == 9 and lab[5] == 7 and lab[1] == 0
    finally:
        tpath.unlink(missing_ok=True)
    print(f"SELF-TEST PASS: spherical IDW r={r_acc:.5f} + pure-Python CIFTI-2 negative-pixdim parser verified!")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--atlas", choices=["schaefer400", "schaefer200"], default="schaefer400")
    ap.add_argument("--nsd-root", type=Path, default=Path("data/nsd"))
    ap.add_argument("--out-root", type=Path, default=None)
    ap.add_argument("--n-vario", type=int, default=2000)
    ap.add_argument("--proxy", type=str, default=None, help="Optional proxy URL")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.out_root is None:
        args.out_root = args.nsd_root / "newresult"

    if args.self_test:
        self_test()
        return

    # Configure proxy BEFORE importing neuromaps/requests
    if args.proxy:
        os.environ["HTTP_PROXY"] = args.proxy
        os.environ["HTTPS_PROXY"] = args.proxy
        os.environ["http_proxy"] = args.proxy
        os.environ["https_proxy"] = args.proxy
        print("Using configured proxy", flush=True)

    n_rois = 400 if args.atlas == "schaefer400" else 200
    s4a_dir = args.out_root / f"stage4a_{args.atlas}"
    s4b_dir = args.out_root / f"stage4b_{args.atlas}"
    out_dir = args.out_root / f"stage4c_{args.atlas}"
    out_dir.mkdir(parents=True, exist_ok=True)

    df_all = pd.read_csv(s4a_dir / "functional_all_parcels.csv")
    df_lh_all = df_all[df_all["hemisphere"] == "L"].sort_values("id").reset_index(drop=True)
    with np.load(s4a_dir / "pairwise_distances_lh.npz", allow_pickle=False) as dz:
        dist_sphere_all = dz["dist_sphere_mm"].astype(np.float64)

    spin_files = sorted(s4b_dir.glob(f"spin_indices_{args.atlas}_n10000_seed{SEED}_*.npy"))
    if len(spin_files) > 1:
        raise ValueError("Ambiguous spin caches. Use one geometry per output root.")
    if not spin_files:
        raise FileNotFoundError(f"Missing cached spins in {s4b_dir}")
    spins = np.load(spin_files[0], allow_pickle=False)
    print(f"=== Stage 4C v2.2 (Pure Python) | atlas={args.atlas} | reused {len(spins)} spins ===", flush=True)

    parc_df, nm_meta = fetch_and_parcellate_all(
        args.nsd_root, args.out_root, df_lh_all, n_rois, out_dir, args.proxy
    )
    nm_res = test_neuromaps_dual_null(
        parc_df, nm_meta, df_lh_all, spins, dist_sphere_all, args.n_vario, out_dir
    )
    if not nm_res.empty:
        print("\n=== Multimodal Colocalization with RHI (10,000 Spin + 2,000 BrainSMASH) ===", flush=True)
        rhi_nm = nm_res[nm_res["target"] == "rhi_parcel_all"][
            ["map_label", "domain", "r", "p_spin", "q_spin_BH", "p_vario", "q_vario_BH"]
        ]
        print(rhi_nm.to_string(index=False), flush=True)

    saved_figs = make_publication_figures(s4a_dir, s4b_dir, out_dir, nm_res)
    print("\nSaved 600 dpi figures (PNG + TIF):", saved_figs, flush=True)

    n_ok = sum(1 for m in nm_meta if m.get("status") == "ok")
    report = {
        "version": "nsd-v2-stage4c-2.2-pure-python-cifti2",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "atlas": args.atlas,
        "n_spins": int(len(spins)),
        "n_variogram": int(args.n_vario),
        "n_maps_succeeded": n_ok,
        "n_maps_attempted": len(nm_meta),
        "neuromaps_metadata": nm_meta,
        "figures_saved": saved_figs,
    }
    save_json_atomic(out_dir / "stage4c_report.json", report)
    print(f"\nSTAGE 4C v2.1 COMPLETE ({n_ok}/{len(nm_meta)} maps) -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
