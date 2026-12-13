#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Stage 4D: Schaefer left-surface parcel spin null + BH FDR, alongside parametric BH.

Scientific use: exploratory / sensitivity analysis, not retrospective replacement
of the previously declared stage4C global-FWER significance criterion.

PowerShell at ./results
    & .\\.venv_ahba\\Scripts\\python.exe .\\NSD_stage4d_spin_fdr.py --root . --smoke
    & .\\.venv_ahba\\Scripts\\python.exe .\\NSD_stage4d_spin_fdr.py --root . --n-perm 10000

If needed, add --sphere path/to/fsaverage/lh.sphere (FreeSurfer) or .gii file.
Requires numpy, pandas, scipy, nibabel, nilearn (all already used in Stage4A/C).
"""
from __future__ import annotations
import argparse
import hashlib
import json
import math
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from scipy.optimize import linear_sum_assignment
from scipy.spatial.transform import Rotation
from scipy import stats

OUTCOMES = ('unique_clip', 'unique_middle', 'full')
FEATURES = ('full', 'unique_low', 'unique_early', 'unique_middle', 'unique_clip')
META = {'id', 'name', 'hemisphere', 'structure', 'network', *FEATURES,
        *('n_' + a for a in FEATURES)}
SEED = 20261103


def save_json(path: Path, report: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.part')
    temp.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')
    os.replace(temp, path)


def bh(p):
    p = np.asarray(p, float).ravel()
    if not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
        raise ValueError('BH input p contains invalid values')
    order = np.argsort(p)
    v = p[order] * len(p) / np.arange(1, len(p) + 1)
    v = np.minimum.accumulate(v[::-1])[::-1]
    out = np.empty(len(p), float)
    out[order] = np.clip(v, 0, 1)
    return out


def get_input(root: Path, smoke: bool):
    infile = root / 'analysis' / 'stage4a' / 'aligned_left_function_and_genes.csv'
    if not infile.is_file():
        raise FileNotFoundError(f'Cannot find Stage4A matrix: {infile}')
    df = pd.read_csv(infile).sort_values('id').reset_index(drop=True)
    required = {'id', 'name', 'hemisphere', 'network', *OUTCOMES}
    if not required.issubset(df.columns) or df.id.duplicated().any():
        raise ValueError('Wrong or duplicated Stage4A columns / IDs')
    if len(df) != 100 or not df.hemisphere.eq('L').all():
        raise ValueError('Expected exactly 100 Schaefer-200 left parcels')
    genes = [c for c in df.columns if c not in META]
    if len(genes) < 1000:
        raise ValueError('Expected >1000 gene columns; check input CSV')
    if smoke:
        genes = genes[:200]
    g = df[genes].to_numpy(dtype=np.float64)
    y = df[list(OUTCOMES)].to_numpy(dtype=np.float64)
    if not np.isfinite(g).all() or not np.isfinite(y).all():
        raise ValueError('Input contains missing/nonfinite gene or phenotype values')
    keep = g.std(axis=0) > 1e-10
    g = g[:, keep]
    genes = [x for x, k in zip(genes, keep) if k]
    return infile, df, genes, g, y


def mni_centroids(root: Path, ids: np.ndarray):
    # Reuse EXACT MNI coordinates from Stage4C when present.
    candidate = root / 'analysis' / 'stage4c' / 'parcel_visual_phenotypes_and_coordinates.csv'
    if candidate.is_file():
        df = pd.read_csv(candidate).set_index('id')
        vals = df.reindex(ids)[['mni_x', 'mni_y', 'mni_z']].to_numpy(float)
        if vals.shape == (len(ids), 3) and np.isfinite(vals).all():
            return vals, str(candidate)
    import nibabel as nib
    from scipy import ndimage
    from nilearn.datasets import fetch_atlas_schaefer_2018
    atlas = fetch_atlas_schaefer_2018(n_rois=200, yeo_networks=7, resolution_mm=2,
                                      data_dir=str(root/'atlases'/'nilearn'), verbose=0)
    img = nib.load(str(atlas.maps))
    lab = np.asarray(img.dataobj, dtype=np.int16)
    pts = np.asarray(ndimage.center_of_mass(np.ones_like(lab),
                                             labels=lab, index=ids.tolist()), float)
    xyz = nib.affines.apply_affine(img.affine, pts)
    if not np.isfinite(xyz).all():
        raise RuntimeError('No valid MNI parcel centroids')
    return xyz, str(atlas.maps)


def nuisance_q(network, xyz):
    dum = pd.get_dummies(network, prefix='network', drop_first=True, dtype=float)
    pos = (xyz - xyz.mean(axis=0)) / np.maximum(xyz.std(axis=0), 1e-12)
    cov = np.column_stack([np.ones(len(xyz)), dum.to_numpy(float), pos])
    if np.linalg.matrix_rank(cov) != cov.shape[1]:
        raise ValueError('Nuisance covariate rank deficient')
    q, _ = np.linalg.qr(cov, mode='reduced')
    return q, ['intercept', *dum.columns.tolist(), 'mni_x_z', 'mni_y_z', 'mni_z_z']


def sphere_coordinates(root, names, ids, surface_path):
    # Annotation comes from the exact CBIG version used in Stage4A.
    import nibabel as nib
    from nibabel.freesurfer.io import read_annot, read_geometry
    annot = root/'atlases'/'schaefer2018_fsaverage'/'lh.Schaefer2018_200Parcels_7Networks_order.annot'
    if not annot.is_file():
        raise FileNotFoundError(f'Stage4A surface annot not found: {annot}')
    lab, _, ann_names = read_annot(str(annot), orig_ids=False)
    if surface_path:
        sphere_path = Path(surface_path).expanduser().resolve()
    else:
        likely = [
            root/'nsddata'/'freesurfer'/'fsaverage'/'surf'/'lh.sphere',
            root/'nsddata'/'freesurfer'/'fsaverage'/'surf'/'lh.sphere.reg',
            root/'fsaverage'/'surf'/'lh.sphere',
            root/'freesurfer'/'fsaverage'/'surf'/'lh.sphere',
        ]
        sphere_path = next((p for p in likely if p.is_file()), None)
        if sphere_path is None:
            from nilearn.datasets import fetch_surf_fsaverage
            fs = fetch_surf_fsaverage(mesh='fsaverage', data_dir=str(root/'atlases'/'nilearn'))
            sphere_path = Path(fs.sphere_left)
    if not sphere_path.is_file():
        raise FileNotFoundError(f'Sphere is missing: {sphere_path}')
    if sphere_path.suffix.lower() == '.gii':
        from nilearn.surface import load_surf_mesh
        v = np.asarray(load_surf_mesh(str(sphere_path)).coordinates, float)
    else:
        v, _ = read_geometry(str(sphere_path))
        v = v.astype(float)
    if len(v) != 163842 or len(lab) != len(v):
        raise ValueError(f'fsaverage high-res 163842 vertices needed, got {len(v)} and {len(lab)}')
    v -= v.mean(axis=0)
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    ann_lookup = {name.decode('utf-8') if isinstance(name, bytes) else str(name): i
                  for i, name in enumerate(ann_names)}
    centroids = []
    for name in names:
        if name not in ann_lookup:
            raise ValueError(f'Surface annotation lacks parcel: {name}')
        idx = ann_lookup[name]
        vec = v[lab == idx]
        if len(vec) < 15:
            raise ValueError(f'Too few vertices in parcel {name}: {len(vec)}')
        mean = vec.mean(axis=0)
        if np.linalg.norm(mean) < 0.1:
            raise ValueError(f'Unreliable spherical parcel centroid {name}')
        centroids.append(mean / np.linalg.norm(mean))
    sphere_xyz = np.array(centroids, float)
    if sphere_xyz.shape != (100, 3) or not np.isfinite(sphere_xyz).all():
        raise ValueError('Bad spherical centroids')
    return sphere_xyz, {'annotation': str(annot), 'sphere': str(sphere_path),
                        'method':'normalized spherical average of vertex coordinates per parcel'}


def make_spins(xyz_sphere, n_perm, seed, cache: Path):
    if cache.is_file():
        old = np.load(cache, allow_pickle=False)
        if old.shape == (n_perm, len(xyz_sphere)) and np.all(np.sort(old,axis=1) == np.arange(len(xyz_sphere))):
            print(f'  Reusing cached {n_perm} surface spins: {cache}', flush=True)
            return old
    print(f'  Generating {n_perm} spherical rotations with one-to-one Hungarian matching...', flush=True)
    rng = np.random.default_rng(seed)
    spins = np.empty((n_perm, len(xyz_sphere)), dtype=np.int16)
    originals = np.arange(len(xyz_sphere))
    for k in range(n_perm):
        rot = Rotation.random(random_state=rng).as_matrix()
        shifted = xyz_sphere @ rot.T
        cost = 1.0 - np.clip(shifted @ xyz_sphere.T, -1.0, 1.0)
        src, target = linear_sum_assignment(cost)
        row = np.empty(len(xyz_sphere), dtype=np.int16)
        row[target] = src  # target-position -> original-position
        if not np.array_equal(np.sort(row), originals):
            raise RuntimeError('Rotation did not yield one-to-one assignment')
        spins[k] = row
        if (k+1) % 2000 == 0 or k+1 == n_perm:
            print(f'    generated {k+1}/{n_perm}', flush=True)
    temp = cache.with_name(cache.name + '.part')
    with temp.open('wb') as f:
        np.save(f, spins)
    os.replace(temp, cache)
    return spins


def spin_pvalues(g_res, y_res, q, obs, spins, batch=100):
    n, ng = g_res.shape
    m = y_res.shape[1]
    normg = g_res / np.maximum(np.linalg.norm(g_res, axis=0, keepdims=True), 1e-15)
    normg = np.asarray(normg, dtype=np.float32, order='F')
    abs_obs = np.abs(obs).astype(np.float32)
    counts = np.zeros((ng, m), dtype=np.int64)
    for s in range(0, len(spins), batch):
        b = min(batch, len(spins)-s)
        maps = y_res[spins[s:s+b]].transpose(1, 2, 0).reshape(n, m*b)
        maps = maps - q @ (q.T @ maps)
        norm = np.linalg.norm(maps, axis=0)
        if np.any(norm < 1e-12):
            raise RuntimeError('Degenerate rotated phenotype residual')
        maps = np.asarray(maps / norm, dtype=np.float32, order='F')
        r = (normg.T @ maps).reshape(ng, m, b)
        counts += np.sum(np.abs(r) >= abs_obs[:,:,None] - 1e-7, axis=2)
        if (s+b) % 1000 < batch or s+b == len(spins):
            print(f'    tested {s+b}/{len(spins)} spins', flush=True)
    return (1 + counts) / (1 + len(spins))


def main():
    a = argparse.ArgumentParser(description=__doc__,formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    a.add_argument('--root', type=Path, default=Path('.'))
    a.add_argument('--n-perm', type=int, default=10000)
    a.add_argument('--batch', type=int, default=100)
    a.add_argument('--seed', type=int, default=SEED)
    a.add_argument('--sphere', default=None, help='Optional fsaverage lh.sphere or sphere_left.gii path')
    a.add_argument('--smoke', action='store_true', help='200 genes / 100 rotations / synthetic sphere. NO SCIENTIFIC RESULTS')
    args = a.parse_args()
    if args.batch < 1 or args.batch > 500:
        a.error('--batch must be in [1,500]')
    if args.n_perm < 1000 and not args.smoke:
        a.error('For full testing use >=1000 rotations')
    root = args.root.resolve()
    out = root/'analysis'/('stage4d_spin_smoke' if args.smoke else 'stage4d_spin_fdr')
    out.mkdir(parents=True, exist_ok=True)
    nperm = 100 if args.smoke else args.n_perm
    src, df, genes, g, y = get_input(root,args.smoke)
    print(f'Input: {len(df)} left Schaefer parcels / {len(genes)} genes / {len(OUTCOMES)} phenotypes',flush=True)
    xyz, coord_src = mni_centroids(root, df.id.to_numpy(dtype=int))
    q, covnames = nuisance_q(df.network,xyz)
    gr = g - q@(q.T@g)
    yr = y - q@(q.T@y)
    v = np.linalg.norm(gr, axis=0)
    keep = v > 1e-9
    gr = gr[:,keep]
    genes = [gene for gene,flag in zip(genes,keep) if flag]
    gx = gr / np.linalg.norm(gr,axis=0)
    yy = yr / np.linalg.norm(yr,axis=0)
    obs = gx.T @ yy
    dfree = len(df) - q.shape[1] - 1
    p_standard = 2*stats.t.sf(np.abs(obs)*np.sqrt(dfree/np.maximum(1-obs*obs,1e-12)),df=dfree)
    if args.smoke:
        rng = np.random.default_rng(123)
        sphere = rng.normal(size=(len(df),3))
        sphere /= np.linalg.norm(sphere,axis=1,keepdims=True)
        geom_meta = {'method':'SYNTHETIC coordinates, smoke only'}
    else:
        sphere, geom_meta = sphere_coordinates(root, df.name.tolist(), df.id.to_numpy(int), args.sphere)
    cachehash = hashlib.sha256(sphere.tobytes()).hexdigest()[:12]
    cache = out/f'spin_indices_n{nperm}_seed{args.seed}_geom{cachehash}.npy'
    spins = make_spins(sphere,nperm,args.seed,cache)
    unique_spins = len(np.unique(spins,axis=0))
    p_spin = spin_pvalues(gr,yr,q,obs,spins,batch=args.batch)
    bh_standard = np.column_stack([bh(p_standard[:,j]) for j in range(len(OUTCOMES))])
    bh_spin = np.column_stack([bh(p_spin[:,j]) for j in range(len(OUTCOMES))])
    global_bh = bh(p_spin.ravel()).reshape(p_spin.shape)
    rows = []
    summary = []
    for j, outcome in enumerate(OUTCOMES):
        frame = pd.DataFrame({'outcome':outcome, 'gene':genes,
             'partial_r_network_xyz':obs[:,j],
             'p_parametric':p_standard[:,j],
             'q_parametric_bh':bh_standard[:,j],
             'p_spin_two_sided':p_spin[:,j],
             'q_spin_bh_within_outcome':bh_spin[:,j],
             'q_spin_bh_global_3outcomes':global_bh[:,j]})
        frame.sort_values(['p_spin_two_sided','gene'],inplace=True)
        frame.to_csv(out/f'genes_{outcome}_spin_fdr.csv',index=False)
        rows.append(frame)
        summary.append({
          'outcome':outcome,
          'n_standard_bh_significant_05':int((frame.q_parametric_bh < .05).sum()),
          'n_spin_bh_within_outcome_significant_05':int((frame.q_spin_bh_within_outcome < .05).sum()),
          'n_spin_bh_global_3outcomes_significant_05':int((frame.q_spin_bh_global_3outcomes < .05).sum()),
          'top_gene_by_spin_p':str(frame.iloc[0].gene),
          'top_gene_r':float(frame.iloc[0].partial_r_network_xyz),
          'top_gene_spin_p':float(frame.iloc[0].p_spin_two_sided),
          'top_gene_spin_bh_q':float(frame.iloc[0].q_spin_bh_within_outcome),
        })
        print(f"  {outcome}: ordinary BH hits={summary[-1]['n_standard_bh_significant_05']}, "
              f"spin BH hits={summary[-1]['n_spin_bh_within_outcome_significant_05']}",flush=True)
    allres = pd.concat(rows,ignore_index=True)
    allres.to_csv(out/'all_gene_spin_fdr.csv',index=False)
    hits = allres[allres.q_spin_bh_within_outcome < .05]
    hits.to_csv(out/'spin_bh_fdr05_hits.csv',index=False)
    # Always include these specific candidates for direct Stage4C comparison.
    candidates = allres[allres.gene.isin(['CRYZL2P','APC','CCDC102B'])]
    candidates.to_csv(out/'three_candidate_comparison.csv',index=False)
    m = len(genes)
    pmin = 1/(nperm+1)
    report = {
      'status':'SMOKE_TEST_NOT_FOR_INFERENCE' if args.smoke else 'COMPLETE_SPIN_FDR_SENSITIVITY',
      'created_utc':datetime.now(timezone.utc).isoformat(),
      'python':sys.version.split()[0], 'n_parcels':len(df), 'n_genes':m,
      'outcomes':list(OUTCOMES), 'covariates':covnames,
      'classical_visual_hierarchy_included':False,
      'input':str(src), 'input_sha256':hashlib.sha256(src.read_bytes()).hexdigest(),
      'mni_centroids_source':coord_src, 'spherical_geometry':geom_meta,
      'spin':{'method':'left hemisphere spherical parcel-centroid rotations, Hungarian one-to-one',
              'n_permutations':nperm,'seed':args.seed,'unique_permutation_assignments':unique_spins,
              'p_minimum':pmin,
              'important_resolution_warning':(
                  f'With {m} genes, a single isolated hit cannot reach within-outcome BH q<0.05 '
                  f'unless p < 0.05/{m}={0.05/m:.4g}; empirical p min is {pmin:.4g}. '
                  'A null FDR hit list at this spin count is not proof of absence of association.'
               )},
      'multiple_comparisons':{
         'q_parametric_bh':'ordinary t-test BH within each outcome',
         'q_spin_bh_within_outcome':'BH of empirical spin p over all genes for each outcome',
         'q_spin_bh_global_3outcomes':'BH of empirical spin p over all genes times three phenotypes'},
      'results':summary,
      'interpretation':[
        'This is a post hoc SENSITIVITY analysis, not a new pre-registered primary endpoint.',
        'Spin permutations preserve approximate spherical cortical topology, not exact autocorrelation.',
        'Spinning residuals and reprojecting onto fixed nuisance covariates is an approximate conditional test.',
        'Only left hemisphere Schaefer-200 parcels are available; no bilateral spin matching.',
        'No independent classical visual hierarchy was controlled.',
        'Do not choose between plain BH, spin BH and Stage4C MSR/FWER solely by significance.',
        'Gene donor reliability and gene co-expression specificity are not established.'
      ],
      'output_dir':str(out)
    }
    save_json(out/'stage4d_report.json',report)
    print('Saved results:',out,flush=True)
    if args.smoke:
        print('Smoke test uses synthetic spherical geometry; NEVER use its p-values scientifically.',flush=True)
    else:
        print('Compare alongside original Stage4C MSR / global FWER, do not selectively replace.',flush=True)


if __name__ == '__main__':
    main()
