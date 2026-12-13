#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""NSD Stage 4B: exploratory out-of-sample value of AHBA expression.

Compatible with the Stage 4A Python 3.11 environment. No new downloads are
needed if Schaefer-2018 atlas is already cached from Stage 4A.

Question answered here (EXPLORATORY): Do 10 unsupervised AHBA expression PCs
help predict NSD visual-functional phenotypes beyond Yeo-7 network identity and
coarse MNI-space regional position, under spatial-blocked cross-validation?

This is NOT a test that controls a validated classical visual hierarchy, nor a
spatial-autocorrelation-corrected gene-association significance test.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from sklearn.preprocessing import StandardScaler

OUTCOMES = ("full", "unique_middle", "unique_clip")
FUNCTIONS = ("full", "unique_low", "unique_early", "unique_middle", "unique_clip")
METADATA = {"id", "name", "hemisphere", "structure", "network"}
METADATA.update(FUNCTIONS)
METADATA.update("n_" + v for v in FUNCTIONS)
SEED = 20261103


def atomic_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.part")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def read_input(root: Path):
    path = root / "analysis" / "stage4a" / "aligned_left_function_and_genes.csv"
    if not path.is_file():
        raise FileNotFoundError(f"Stage 4A aligned data not found: {path}")
    df = pd.read_csv(path)
    required = {"id", "name", "network", "hemisphere", *OUTCOMES}
    if not required.issubset(set(df.columns)):
        raise ValueError(f"Missing required columns: {sorted(required-set(df.columns))}")
    if df.columns.duplicated().any():
        raise ValueError("Duplicate columns detected")
    if df.id.duplicated().any():
        raise ValueError("Duplicate Schaefer parcel IDs detected")
    if len(df) < 50:
        raise ValueError(f"Only {len(df)} parcels; require at least 50 for this exploratory model")
    if df.hemisphere.ne("L").any():
        raise ValueError("This analysis is restricted to the left hemisphere")
    df = df.sort_values("id").reset_index(drop=True)
    genes = [col for col in df.columns if col not in METADATA]
    if len(genes) < 1000:
        raise ValueError(f"Only {len(genes)} gene columns found; verify Stage 4A output")
    X = df[genes].to_numpy(dtype=np.float32, copy=True)
    Y = df[list(OUTCOMES)].to_numpy(dtype=np.float64, copy=True)
    if not np.isfinite(X).all() or not np.isfinite(Y).all():
        raise ValueError("Nonfinite gene or functional values: inspect aligned input")
    const = (np.std(X, axis=0) < 1e-10)
    if const.any():
        print(f"Note: removing {const.sum()} constant genes", flush=True)
        X = X[:, ~const]
        genes = [name for name, keep in zip(genes, ~const) if keep]
    return df, genes, X, Y


def mni_centroids_from_cached_atlas(root: Path, ids: np.ndarray) -> np.ndarray:
    try:
        import nibabel as nib
        from nilearn.datasets import fetch_atlas_schaefer_2018
    except ImportError as exc:
        raise RuntimeError("Use the Stage 4A Python 3.11 environment with nilearn/nibabel") from exc
    atlas = fetch_atlas_schaefer_2018(
        n_rois=200, yeo_networks=7, resolution_mm=2,
        data_dir=str(root / "atlases" / "nilearn"), verbose=0)
    img = nib.load(str(atlas.maps))
    labels = np.asarray(img.dataobj).astype(np.int16, copy=False)
    w = np.ones(labels.shape, dtype=np.float32)
    vox_centers = np.asarray(ndimage.center_of_mass(w, labels=labels, index=ids.tolist()), dtype=float)
    if vox_centers.shape != (len(ids), 3) or not np.isfinite(vox_centers).all():
        raise RuntimeError("Unable to compute MNI coordinates for all matching parcels")
    xyz = nib.affines.apply_affine(img.affine, vox_centers)
    return np.asarray(xyz, dtype=float)


def read_optional_hierarchy(path: Path | None, ids: np.ndarray) -> tuple[np.ndarray | None, dict]:
    if path is None:
        return None, {"included": False,
                      "warning": "No independent classical visual hierarchy map supplied; "
                                 "network identity + XYZ is NOT equivalent to a validated visual hierarchy."}
    tab = pd.read_csv(path)
    if not {"id", "hierarchy"}.issubset(tab.columns):
        raise ValueError("Hierarchy file must contain exactly named columns 'id' and 'hierarchy'")
    if tab.id.duplicated().any():
        raise ValueError("Duplicate parcel IDs in hierarchy file")
    a = tab.set_index("id").reindex(ids)["hierarchy"].to_numpy(dtype=float)
    if not np.isfinite(a).all():
        raise ValueError("Hierarchy values missing or nonfinite for some included parcels")
    return a[:, None], {"included": True, "source_file": str(path),
                        "note": "User-provided hierarchy; provenance/independence must be documented."}


def folds_from_xyz(xyz: np.ndarray, n_folds: int, seed: int):
    # The blocks are geometrically contiguous-ish in MNI space; not a cortical
    # surface spin test. No outcome or gene values are used to construct folds.
    z = StandardScaler().fit_transform(xyz)
    labels = KMeans(n_clusters=n_folds, n_init=30, random_state=seed).fit_predict(z)
    sizes = np.bincount(labels, minlength=n_folds)
    if (sizes < 5).any():
        raise ValueError(f"A spatial block has fewer than five parcels: {sizes.tolist()}. "
                         "Use fewer --folds (e.g., 4).")
    return labels


def baseline_features(df: pd.DataFrame, xyz: np.ndarray, hierarchy: np.ndarray | None):
    # One-hot network columns are a broad macroscale confound control, not a
    # direct measure of the canonical visual cortical hierarchy.
    net = pd.get_dummies(df["network"], prefix="net", dtype=float)
    features = np.concatenate([net.to_numpy(dtype=float), xyz], axis=1)
    names = list(net.columns) + ["mni_x", "mni_y", "mni_z"]
    if hierarchy is not None:
        features = np.column_stack([features, hierarchy])
        names.append("independent_hierarchy")
    return features, names


def model_cv(X: np.ndarray, Y: np.ndarray, base: np.ndarray,
             labels: np.ndarray, networks: np.ndarray,
             n_pcs: int, alpha: float, seed: int):
    n = len(Y)
    p0 = np.full_like(Y, np.nan, dtype=float)
    p1 = np.full_like(Y, np.nan, dtype=float)
    details = []
    for f in sorted(np.unique(labels)):
        train = np.flatnonzero(labels != f)
        test = np.flatnonzero(labels == f)
        if len(train) <= n_pcs + 2:
            raise ValueError("Not enough training parcels for requested PCA dimensions")
        # Every transform including expression PCA is fitted ONLY on training parcels.
        base_scale = StandardScaler().fit(base[train])
        btr = base_scale.transform(base[train])
        bte = base_scale.transform(base[test])
        gene_scale = StandardScaler().fit(X[train])
        xtr = gene_scale.transform(X[train])
        xte = gene_scale.transform(X[test])
        pcs = PCA(n_components=n_pcs, svd_solver="randomized", random_state=seed)
        gtr = pcs.fit_transform(xtr)
        gte = pcs.transform(xte)
        pc_scale = StandardScaler().fit(gtr)
        gtr = pc_scale.transform(gtr)
        gte = pc_scale.transform(gte)
        augtr = np.column_stack((btr, gtr))
        augte = np.column_stack((bte, gte))
        # Fit the SAME fixed Ridge penalty for each model (pre-specified here),
        # without using outer test predictions for tuning.
        model0 = Ridge(alpha=alpha).fit(btr, Y[train])
        model1 = Ridge(alpha=alpha).fit(augtr, Y[train])
        p0[test] = model0.predict(bte)
        p1[test] = model1.predict(augte)
        unseen = sorted(set(networks[test]) - set(networks[train]))
        details.append({"fold": int(f), "train_parcels": int(len(train)),
                        "test_parcels": int(len(test)),
                        "test_networks": ",".join(sorted(set(networks[test]))),
                        "unseen_networks_in_training": ",".join(unseen),
                        "gene_pca_variance_explained": float(pcs.explained_variance_ratio_.sum())})
        print(f"Fold {f+1}/{len(np.unique(labels))}: {len(train)} train, "
              f"{len(test)} test, gene-PC variance={100*pcs.explained_variance_ratio_.sum():.1f}%",
              flush=True)
    if not np.isfinite(p0).all() or not np.isfinite(p1).all():
        raise RuntimeError("Some parcels are missing out-of-fold predictions")
    summaries = []
    per_fold = []
    for j, outcome in enumerate(OUTCOMES):
        y, a, b = Y[:, j], p0[:, j], p1[:, j]
        r20, r21 = r2_score(y, a), r2_score(y, b)
        sse0, sse1 = np.sum((y-a)**2), np.sum((y-b)**2)
        gain = float(r21 - r20)
        summaries.append({"outcome": outcome,
                          "n_parcels": int(n),
                          "baseline_oof_r2": float(r20),
                          "with_genes_oof_r2": float(r21),
                          "delta_oof_r2": gain,
                          "relative_mse_reduction": float((sse0-sse1)/sse0) if sse0 > 0 else None,
                          "interpretation": "exploratory, no spatial-null p-value"})
        for f in sorted(np.unique(labels)):
            m = (labels == f)
            per_fold.append({"outcome": outcome, "fold": int(f),
                             "test_n": int(m.sum()),
                             "baseline_r2": float(r2_score(y[m], a[m])),
                             "with_genes_r2": float(r2_score(y[m], b[m])),
                             "delta_r2": float(r2_score(y[m], b[m])-r2_score(y[m], a[m]))})
    return p0, p1, summaries, per_fold, details


def donor_sample_qc(root: Path, ids: np.ndarray):
    p = root / "analysis" / "stage4a" / "ahba_tissue_sample_counts.csv"
    if not p.is_file():
        return {"available": False}
    counts = pd.read_csv(p, index_col=0)
    counts.index = pd.to_numeric(counts.index, errors="coerce")
    counts = counts.reindex(ids)
    cnt = counts.select_dtypes(include=[np.number]).fillna(0).to_numpy()
    if cnt.shape[1] == 0:
        return {"available": True, "warning": "No numeric donor columns found"}
    donors = (cnt > 0).sum(axis=1)
    samples = cnt.sum(axis=1)
    return {"available": True, "donor_columns": int(cnt.shape[1]),
            "donor_count_min": int(donors.min()),
            "donor_count_median": float(np.median(donors)),
            "parcels_with_less_than_2_donors": int(np.sum(donors < 2)),
            "total_samples_min": int(samples.min()),
            "total_samples_median": float(np.median(samples))}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=Path("."), help="Project root (default: current ./data/nsd)")
    ap.add_argument("--folds", type=int, default=5, help="MNI centroid spatial blocks (default 5)")
    ap.add_argument("--gene-pcs", type=int, default=10, help="AHBA principal components, fixed in advance")
    ap.add_argument("--alpha", type=float, default=10.0, help="Fixed Ridge alpha for both models")
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--centroids-csv", type=Path,
                    help="Optional cached centroids CSV with id,mni_x,mni_y,mni_z (for reproducibility)")
    ap.add_argument("--hierarchy-csv", type=Path,
                    help="Optional independently sourced atlas covariate with id,hierarchy")
    args = ap.parse_args()
    if not 3 <= args.folds <= 8 or not 1 <= args.gene_pcs <= 30 or args.alpha <= 0:
        ap.error("Check folds (3..8), gene-pcs (1..30), and alpha (>0)")
    root = args.root.resolve()
    out = root / "analysis" / "stage4b"
    out.mkdir(parents=True, exist_ok=True)
    df, genes, X, Y = read_input(root)
    ids = df.id.to_numpy(dtype=int)
    if args.centroids_csv:
        coords = pd.read_csv(args.centroids_csv).set_index("id")
        xyz = coords.reindex(ids)[["mni_x", "mni_y", "mni_z"]].to_numpy(dtype=float)
        if not np.isfinite(xyz).all():
            raise ValueError("Centroids CSV incomplete")
    else:
        xyz = mni_centroids_from_cached_atlas(root, ids)
    hierarchy, hierarchy_meta = read_optional_hierarchy(args.hierarchy_csv, ids)
    if args.hierarchy_csv is None:
        print("NOTICE: classical visual hierarchy has NOT been measured or controlled; "
              "the current baseline is network + MNI position only.", flush=True)
    folds = folds_from_xyz(xyz, args.folds, args.seed)
    base, base_cols = baseline_features(df, xyz, hierarchy)
    if len(Y)-np.max(np.bincount(folds)) <= args.gene_pcs+2:
        raise ValueError("Too few training parcels for requested --gene-pcs")
    pred0, pred1, summary, per_fold, details = model_cv(
        X, Y, base, folds, df.network.to_numpy(), args.gene_pcs, args.alpha, args.seed)
    output = df[["id", "name", "network"]].copy()
    output["fold"] = folds + 1
    output[["mni_x", "mni_y", "mni_z"]] = xyz
    for j, name in enumerate(OUTCOMES):
        output[name + "_observed"] = Y[:, j]
        output[name + "_base_pred"] = pred0[:, j]
        output[name + "_gene_pred"] = pred1[:, j]
    output.to_csv(out / "out_of_fold_predictions.csv", index=False)
    pd.DataFrame(summary).to_csv(out / "cv_results.csv", index=False)
    pd.DataFrame(per_fold).to_csv(out / "fold_results.csv", index=False)
    pd.DataFrame(details).to_csv(out / "fold_geometry.csv", index=False)
    df.groupby("network", observed=True)[list(OUTCOMES)].agg(["mean", "std", "count"]).to_csv(
        out / "network_descriptives.csv")
    qc = {"n_parcels": int(len(df)), "n_genes_nonconstant": int(len(genes)),
          "n_subjects_per_parcel_min": int(df[["n_" + x for x in OUTCOMES]].min().min()),
          "network_counts": {str(k): int(v) for k,v in df.network.value_counts().items()},
          "gene_expression_nonfinite_count": int(np.size(X)-np.isfinite(X).sum()),
          "donor_sample_qc": donor_sample_qc(root, ids)}
    report = {"status": "COMPLETE_EXPLORATORY_ONLY", "analysis": "NSD Stage4B AHBA spatial-block CV",
              "python": sys.version.split()[0], "data_qc": qc,
              "model": {"targets": list(OUTCOMES),
                        "spatial_folds": int(args.folds),
                        "spatial_fold_method": "K-means clusters of MNI centroid XYZ; NOT spin permutation",
                        "seed": int(args.seed),
                        "baseline_covariates": base_cols,
                        "expression_pcs": int(args.gene_pcs),
                        "pca_fit": "training folds only", "ridge_alpha": float(args.alpha),
                        "gene_pca_variance_explained_mean": float(np.mean([d["gene_pca_variance_explained"] for d in details]))},
              "independent_visual_hierarchy": hierarchy_meta,
              "cv_results": summary,
              "cautions": [
                  "This is exploratory out-of-sample prediction, not an inference/significance test.",
                  "Spatial K-means folds reduce leakage but do not provide a spatial-autocorrelation preserving null.",
                  "7-network labels and position are NOT substitutes for a validated visual hierarchy map.",
                  "100 regions are not 100 independent biological subjects; NSD and AHBA donors differ.",
                  "High-dimensional AHBA PCA may omit transcriptomic variation relevant to the target.",
                  "Never interpret model improvement as causal gene mechanisms."]}
    atomic_json(out / "stage4b_report.json", report)
    print("\nOutput:", out, flush=True)
    for item in summary:
        print(f" {item['outcome']:>14s}: baseline R2={item['baseline_oof_r2']:+.4f}  "
              f"+AHBA R2={item['with_genes_oof_r2']:+.4f}  "
              f"delta={item['delta_oof_r2']:+.4f}", flush=True)
    print("STAGE 4B COMPLETE (EXPLORATORY; NOT SPATIAL-NULL SIGNIFICANCE)", flush=True)


if __name__ == "__main__":
    main()
