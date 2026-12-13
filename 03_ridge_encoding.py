#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""NSD Stage 3: image-feature -> subject-wise fsaverage surface encoding.

Input: Stage-1 trial_image_index CSVs, Stage-2 .npy visual features,
       fsaverage GLMdenoise_RR per-session .mgh betas and ncsnr files.
Output: held-out image prediction R2, drop-one-group delta R2, JSON logs.

No preselected anatomical ROI: all fsaverage cortical vertices that meet
an ncsnr quality threshold can be fitted. Test images are shared image IDs
shown 3 times to all 8 subjects (detected from the actual trial CSVs).

The model is a predictive spatial phenotype, not a causal feature map.
"""
from __future__ import annotations

import argparse
import json
import os
import time
import warnings
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from tqdm import tqdm

GROUPS = (
    ('low', 'low_level.npy', 78, 78),
    ('early', 'cnn_early.npy', 64, 64),
    ('middle', 'cnn_middle.npy', 256, 64),
    ('clip', 'clip_semantic.npy', 512, 128),
)
SPLIT_NAMES = ('train', 'val', 'test')
BETA_VARIANT = 'betas_fithrf_GLMdenoise_RR'
ALPHAS_PER_SAMPLE = [0.001, 0.01, 0.1, 1.0, 10.0]


def save_json(path: Path, obj: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding='utf-8')
    os.replace(tmp, path)


def load_features(root: Path):
    folder = root / 'analysis' / 'features'
    result = {}
    for group, filename, expected_dim, _ in GROUPS:
        path = folder / filename
        if not path.is_file():
            raise FileNotFoundError(f'Missing stage2 feature: {path}')
        arr = np.load(path, mmap_mode='r')
        if arr.ndim != 2 or arr.shape[1] != expected_dim:
            raise ValueError(f'{path}: shape={arr.shape}, expected [73000,{expected_dim}]')
        result[group] = arr
    totals = {v.shape[0] for v in result.values()}
    if len(totals) != 1:
        raise ValueError(f'Different numbers of images in feature matrices: {totals}')
    for progress in ['low_progress.json', 'cnn_progress.json', 'clip_progress.json']:
        p = folder / progress
        if not p.exists():
            raise FileNotFoundError(f'Stage2 completion record missing: {p}')
        d = json.loads(p.read_text(encoding='utf-8'))
        if not d.get('completed') or d.get('next_index') != len(next(iter(result.values()))):
            raise RuntimeError(f'Stage2 not completed: {p}: {d}')
    print('Stage2 features verified:', ', '.join(f'{k}={v.shape}' for k,v in result.items()), flush=True)
    return result


def get_trial_table(root: Path, sid: int) -> pd.DataFrame:
    path = root / 'analysis' / 'trial_image_index' / f'subj{sid:02d}_trial_to_image.csv'
    if not path.is_file():
        raise FileNotFoundError(path)
    df = pd.read_csv(path, low_memory=False)
    required = ['nsd_image_index_0based','session_1based','beta_trial_in_session_0based','is_shared1000_design']
    missing = set(required) - set(df.columns)
    if missing:
        raise ValueError(f'{path} missing columns: {missing}')
    if df['nsd_image_index_0based'].isna().any():
        raise ValueError(f'{path} has NaN image indexes')
    # The report was verified against the original experiment design, so we preserve its exact row order.
    session = df['session_1based'].to_numpy(dtype=np.int64)
    t = df['beta_trial_in_session_0based'].to_numpy(dtype=np.int64)
    for ss in np.unique(session):
        ts = t[session == ss]
        if not np.array_equal(ts, np.arange(ts.size)):
            raise ValueError(f'{path}: session {ss} beta trial order incorrect')
    return df


def choose_common_test_ids(root: Path, subjects: list[int], require_eight: bool=True) -> list[int]:
    """515 shared images presented >=3x to *each* subject in NSD proper."""
    scans = range(1,9) if require_eight else subjects
    common = None
    for sid in scans:
        df = get_trial_table(root, sid)
        shared = df.loc[df['is_shared1000_design'].astype(bool),'nsd_image_index_0based'].to_numpy(np.int64)
        counts = Counter(shared.tolist())
        full = {int(i) for i, n in counts.items() if n >= 3}
        common = full if common is None else common & full
    ids = sorted(common or [])
    if require_eight and len(ids) != 515:
        raise RuntimeError(f'Expected 515 fully repeated shared test images across 8 subjects, got {len(ids)}. '
                           'Please inspect trial mapping and official split before fitting.')
    if len(ids) < 2:
        raise RuntimeError(f'Too few common held-out images: {len(ids)}')
    return ids


def make_split(df: pd.DataFrame, test_ids: list[int], seed: int, val_fraction: float):
    ids = df['nsd_image_index_0based'].to_numpy(np.int64)
    is_test = np.isin(ids, test_ids)
    train_candidates = np.unique(ids[~is_test])
    rng = np.random.default_rng(seed)
    shuffled = rng.permutation(train_candidates)
    n_val = max(1, round(len(shuffled)*val_fraction))
    val_ids = shuffled[:n_val]
    is_val = ~is_test & np.isin(ids, val_ids)
    is_train = ~is_test & ~is_val
    splits = np.full(ids.size, -1, dtype=np.int8)
    splits[is_train] = 0
    splits[is_val] = 1
    splits[is_test] = 2
    assert np.all(splits >= 0)
    assert all(np.sum(splits == i) >= 1 for i in range(3))
    # Images in one fold cannot appear in any other fold.
    sets = [set(ids[splits == i].tolist()) for i in range(3)]
    assert not any(sets[a] & sets[b] for a,b in [(0,1),(0,2),(1,2)])
    return ids, splits


def build_feature_design(arrays: dict, ids: np.ndarray, splits: np.ndarray,
                         pca_dims: dict, seed: int):
    train_ids = np.unique(ids[splits == 0])
    matrices = []
    slices = {}
    notes = {}
    cursor = 0
    for name, _, expected, _ in GROUPS:
        raw = arrays[name]
        if ids.min() < 0 or ids.max() >= raw.shape[0]:
            raise ValueError(f'Image ID out of range for {name}')
        learn = np.asarray(raw[train_ids], dtype=np.float32)
        all_trials = np.asarray(raw[ids], dtype=np.float32)
        if not np.isfinite(learn).all() or not np.isfinite(all_trials).all():
            raise ValueError(f'NaN/Inf found in {name}. Please review stage2 output.')
        mean = learn.mean(0, dtype=np.float64).astype(np.float32)
        scale = learn.std(0, dtype=np.float64).astype(np.float32)
        scale[scale < 1.e-7] = 1
        learn = (learn - mean) / scale
        all_trials = (all_trials - mean) / scale
        k = min(pca_dims[name], expected, learn.shape[0]-1)
        if k < 1:
            raise RuntimeError(f'Insufficient training examples for {name}')
        if k < expected:
            pca = PCA(n_components=k, svd_solver='randomized', random_state=seed)
            pca.fit(learn)
            all_trials = pca.transform(all_trials).astype(np.float32)
            explained = float(pca.explained_variance_ratio_.sum())
        else:
            explained = 1.0
        # Final scale using TRAIN trials only (not validation/test) so alpha is interpretable.
        tr = all_trials[splits == 0]
        loc = tr.mean(0, dtype=np.float64).astype(np.float32)
        sd = tr.std(0, dtype=np.float64).astype(np.float32)
        sd[sd < 1.e-7] = 1
        all_trials = (all_trials - loc) / sd
        matrices.append(np.ascontiguousarray(all_trials,dtype=np.float32))
        slices[name] = np.arange(cursor,cursor+k,dtype=np.int64)
        cursor += k
        notes[name] = {'input_dim': expected, 'output_dim': k, 'pca_variance_retained': round(explained,5)}
    X = np.ascontiguousarray(np.concatenate(matrices,axis=1),dtype=np.float32)
    return X, slices, notes


def models_from_slices(slices: dict):
    keys = list(slices)
    full = np.concatenate(list(slices.values()))
    models = {'full': full}
    for group in keys:
        models[f'without_{group}'] = np.concatenate([slices[k] for k in keys if k != group])
    for group in keys:
        models[f'only_{group}'] = slices[group]
    return models


def load_beta(path: Path, expected_t: int, expected_vertices: int) -> np.ndarray:
    img = nib.load(str(path), mmap=True)
    if img.shape != (expected_vertices,1,1,expected_t):
        raise ValueError(f'Unexpected beta shape for {path}: {img.shape}, '
                         f'expected {(expected_vertices,1,1,expected_t)}')
    # fsaverage mgh: already %BOLD signal change; DO NOT divide by 300.
    return np.asarray(img.dataobj, dtype=np.float32).reshape(expected_vertices,expected_t)


def adjusted_y(raw: np.ndarray, train: np.ndarray, zscore: bool):
    """Session demeaning/scaling using *training-only* rows; no test response leak."""
    finite = np.isfinite(raw)
    counts = finite[:,train].sum(1,keepdims=True)
    safe = np.where(finite,raw,0.)
    mu = (safe[:,train].sum(1,keepdims=True,dtype=np.float64) / np.maximum(counts,1)).astype(np.float32)
    y = np.where(finite, raw, mu) - mu
    if zscore:
        sd = np.sqrt((y[:,train]**2).mean(1,keepdims=True,dtype=np.float64)).astype(np.float32)
        sd[sd < 1.e-5] = 1
        y /= sd
    return np.ascontiguousarray(y,dtype=np.float32), (~finite).sum(1).astype(np.int32)


def sufficient_stats(root, sid, hemi, df, X, splits, test_ids, qcthresh,
                     zscore, max_vertices, max_sessions):
    subject = f'subj{sid:02d}'
    base = root / 'nsddata_betas' / 'ppdata' / subject / 'fsaverage' / BETA_VARIANT
    ncsnr_path = base / f'{hemi}.ncsnr.mgh'
    if not ncsnr_path.is_file():
        raise FileNotFoundError(ncsnr_path)
    ns = np.asarray(nib.load(str(ncsnr_path)).dataobj,dtype=np.float32).reshape(-1)
    n_vertices = len(ns)
    valid = np.flatnonzero(np.isfinite(ns) & (ns >= qcthresh))
    if len(valid) == 0:
        raise RuntimeError(f'{subject} {hemi}: no vertices satisfy ncsnr >= {qcthresh}')
    if max_vertices is not None:
        if max_vertices < 1: raise ValueError('max_vertices must be positive')
        # Spread sample over the surface rather than taking first vertices only.
        valid = valid[np.linspace(0,len(valid)-1,min(max_vertices,len(valid)),dtype=int)]
    n = len(valid)
    d = X.shape[1]
    # Split-specific cross-products; no full trial-by-vertex array retained.
    xty = np.zeros((2,d,n),dtype=np.float32)
    xx = np.zeros((2,d,d),dtype=np.float64)
    y2 = np.zeros((2,n),dtype=np.float64)
    # Hold-out shared images are averaged across repeated trials for better SNR.
    test_ids_arr = np.asarray(test_ids,dtype=np.int64)
    test_sum = np.zeros((len(test_ids_arr),n),dtype=np.float32)
    test_counts = np.zeros(len(test_ids_arr),dtype=np.int32)
    missing_per_vertex = np.zeros(n,dtype=np.int64)
    ntrials_processed = 0
    sessions = df['session_1based'].unique().tolist()
    if max_sessions is not None:
        sessions = sessions[:max_sessions]
    for sess in tqdm(sessions,desc=f'{subject}/{hemi} sessions',unit='session'):
        loc = np.flatnonzero(df['session_1based'].to_numpy() == sess)
        beta_trials = df.iloc[loc]['beta_trial_in_session_0based'].to_numpy(np.int64)
        if not np.array_equal(beta_trials, np.arange(len(beta_trials))):
            raise RuntimeError(f'{subject} session {sess}: trial order is not 0..n-1')
        path = base / f'{hemi}.betas_session{int(sess):02d}.mgh'
        if not path.is_file():
            raise FileNotFoundError(path)
        Yfull = load_beta(path,len(loc),n_vertices)
        Y = np.array(Yfull[valid,:],dtype=np.float32,copy=True)
        del Yfull
        sk = splits[loc]
        Y, bad = adjusted_y(Y,sk==0,zscore)
        missing_per_vertex += bad
        local_x = X[loc,:]
        for part in [0,1]:
            use = sk == part
            if not np.any(use): continue
            A = np.ascontiguousarray(local_x[use,:],dtype=np.float32)
            B = np.ascontiguousarray(Y[:,use].T,dtype=np.float32)
            xx[part] += np.asarray(A.T @ A,dtype=np.float64)
            xty[part] += A.T @ B
            y2[part] += np.sum(B.astype(np.float64)**2,axis=0)
        test_pos = np.flatnonzero(sk==2)
        if len(test_pos):
            image_idxs = df.iloc[loc[test_pos]]['nsd_image_index_0based'].to_numpy(np.int64)
            # test_ids_arr is sorted so searchsorted is exact for valid test IDs.
            rows = np.searchsorted(test_ids_arr,image_idxs)
            if np.any(rows >= len(test_ids_arr)) or not np.array_equal(test_ids_arr[rows],image_idxs):
                raise RuntimeError('Unexpected test image ID')
            np.add.at(test_sum,rows,Y[:,test_pos].T)
            np.add.at(test_counts,rows,1)
        ntrials_processed += len(loc)
        del Y
    if np.min(test_counts) < 1:
        if max_sessions is None:
            raise RuntimeError(f'{subject}: {int((test_counts<1).sum())} shared test images not found')
    observed = test_counts > 0
    if observed.sum() < 2:
        raise RuntimeError(f'{subject}: only {observed.sum()} distinct test images in chosen sessions')
    test_mean = np.ascontiguousarray(test_sum[observed] / test_counts[observed,None],dtype=np.float32)
    # For any image, the stimulus-derived features are identical on repeated presentations.
    ids_all = df['nsd_image_index_0based'].to_numpy(np.int64)
    positions = {int(i):int(np.flatnonzero(ids_all==i)[0]) for i in test_ids_arr[observed]}
    Xtest = np.ascontiguousarray(X[[positions[int(i)] for i in test_ids_arr[observed]]],dtype=np.float32)
    y2_test = np.sum(test_mean.astype(np.float64)**2,axis=0)
    xty_test = Xtest.T @ test_mean
    xx_test = np.asarray(Xtest.T @ Xtest,dtype=np.float64)
    # Prediction evaluation baseline is 0 after training-only session centering.
    qc = (missing_per_vertex / ntrials_processed) <= 0.05
    return {'xty':xty,'xx':xx,'y2':y2,'xty_test':xty_test,'xx_test':xx_test,
            'y2_test':y2_test,'vertices':valid,'n_vertices':n_vertices,'n_test_images':int(observed.sum()),
            'n_train_trials':int((splits[:len(df)]==0).sum()) if max_sessions is None else int(np.sum([np.sum(splits[np.flatnonzero(df['session_1based']==s)]==0) for s in sessions])),
            'n_val_trials':int((splits[:len(df)]==1).sum()) if max_sessions is None else int(np.sum([np.sum(splits[np.flatnonzero(df['session_1based']==s)]==1) for s in sessions])),
            'n_test_trials':int(test_counts.sum()), 'qc_mask':qc, 'test_repetitions':test_counts[observed].tolist()}


def do_ridge(A, B, alpha):
    m = A.shape[0]
    return np.linalg.solve(A + alpha*np.eye(m,dtype=A.dtype),B)


def predict_r2(xx, xty, y2, weight):
    # SSE = ||Y||² - 2*trace(W' X'Y) + trace(W' X'X W)
    W = weight.astype(np.float64,copy=False)
    proj = xx @ W
    ss = y2 - 2*np.sum(W*xty,axis=0,dtype=np.float64) + np.sum(W*proj,axis=0,dtype=np.float64)
    yy = np.maximum(y2,1e-12)
    return 1.0 - ss/yy


def fit_models(stats, X, slices, pca_notes, seed, alpha_grid, val_count):
    model_cols = models_from_slices(slices)
    valid = stats['vertices']
    qcmask = stats['qc_mask']
    nvert = stats['n_vertices']
    # Validation alpha is selected on a reproducible sample of measurable vertices.
    rng = np.random.default_rng(seed)
    candidates = np.flatnonzero(qcmask & (stats['y2'][1] > 1e-8))
    if not len(candidates): raise RuntimeError('No valid validation vertices after QC')
    sample = rng.choice(candidates,size=min(len(candidates),val_count),replace=False)
    results = {}
    settings = {}
    ntrain = max(stats['n_train_trials'],1)
    for label, idx in tqdm(model_cols.items(),desc='Ridge model variants',unit='model'):
        a_tr = stats['xx'][0][np.ix_(idx,idx)]
        a_val = stats['xx'][1][np.ix_(idx,idx)]
        a_trainval = a_tr+a_val
        z_tr = stats['xty'][0][idx]
        z_val = stats['xty'][1][idx]
        z_trainval = z_tr + z_val
        a_test = stats['xx_test'][np.ix_(idx,idx)]
        z_test = stats['xty_test'][idx]
        scores = []
        for rel in alpha_grid:
            alpha = float(rel)*ntrain
            weights_small = do_ridge(a_tr,z_tr[:,sample].astype(np.float64),alpha)
            rv = predict_r2(a_val,z_val[:,sample],stats['y2'][1,sample],weights_small)
            scores.append(float(np.nanmean(rv)))
        chosen = int(np.argmax(scores))
        # Refit on training + validation, evaluate ONCE on the never-used test images.
        final_alpha = alpha_grid[chosen]*max(stats['n_train_trials']+stats['n_val_trials'],1)
        weights = do_ridge(a_trainval,z_trainval.astype(np.float64),final_alpha)
        r2 = predict_r2(a_test,z_test,stats['y2_test'],weights).astype(np.float32)
        r2[~qcmask] = np.nan
        total_map = np.full(nvert,np.nan,dtype=np.float32)
        total_map[valid] = r2
        results[label] = total_map
        settings[label] = {'dims':int(len(idx)), 'alpha_relative_selected':float(alpha_grid[chosen]),
                           'validation_mean_r2_by_alpha':{str(alpha_grid[i]):round(v,6) for i,v in enumerate(scores)},
                           'positive_test_r2_fraction':float(np.mean(r2[np.isfinite(r2)]>0)) if np.isfinite(r2).any() else None,
                           'mean_test_r2':float(np.nanmean(r2)) if np.isfinite(r2).any() else None}
    # Unique information, defined as withheld group vs the full model on same test images.
    for name in slices:
        results[f'unique_{name}'] = (results['full'] - results[f'without_{name}']).astype(np.float32)
    return results, settings


def export_results(out, result, subjson, hemi):
    out.mkdir(parents=True,exist_ok=True)
    for name, arr in result.items():
        dest=out/f'{hemi}.{name}.r2.npy' if not name.startswith('unique_') else out/f'{hemi}.{name}.delta_r2.npy'
        np.save(dest,arr)
    save_json(out/f'{hemi}.fit_summary.json',subjson)


def write_group_mean(root, subjects, pca_dims, split_info):
    folder = root / 'analysis' / 'encoding'
    out = folder / 'group_mean'
    out.mkdir(parents=True,exist_ok=True)
    names = ['full',*[f'without_{n}' for n,_,_,_ in GROUPS],*[f'only_{n}' for n,_,_,_ in GROUPS],
             *[f'unique_{n}' for n,_,_,_ in GROUPS]]
    for hemi in ['lh','rh']:
        for name in names:
            filename = f'{hemi}.{name}.delta_r2.npy' if name.startswith('unique_') else f'{hemi}.{name}.r2.npy'
            arrays=[]
            for s in subjects:
                p = folder/f'subj{s:02d}'/filename
                if not p.exists(): raise FileNotFoundError(p)
                arrays.append(np.load(p,mmap_mode='r'))
            stack = np.stack(arrays,axis=0).astype(np.float32)
            nums = np.isfinite(stack).sum(axis=0)
            avg = np.divide(np.nansum(stack,axis=0),nums,out=np.full(stack.shape[1],np.nan,dtype=np.float32),where=nums>0)
            np.save(out/filename,avg)
    save_json(out/'group_summary.json',{'subjects':subjects,'created_utc':datetime.now(timezone.utc).isoformat(),
               'split':split_info,'pca_dims':pca_dims, 'note':'Arithmetic mean of signed held-out R2 / delta-R2 at matching fsaverage vertices.'})
    print('Group maps:',out,flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument('--root',type=Path,default=Path('./data/nsd'))
    ap.add_argument('--subjects',type=int,nargs='+',default=[1,2,3,4,5,6,7,8])
    ap.add_argument('--ncsnr-min',type=float,default=0.05,help='Reliability QC, not an anatomical ROI')
    ap.add_argument('--seed',type=int,default=20261103)
    ap.add_argument('--val-fraction',type=float,default=0.10)
    ap.add_argument('--pca-dims',type=str,default='78,64,64,128',help='low,early,middle,clip')
    ap.add_argument('--alpha-grid',type=str,default='0.001,0.01,0.1,1,10')
    ap.add_argument('--alpha-vertices',type=int,default=350)
    ap.add_argument('--max-sessions',type=int,default=None,help='Fast dry-run; output goes into _smoke folder')
    ap.add_argument('--max-vertices',type=int,default=None,help='Fast dry-run; output goes into _smoke folder')
    ap.add_argument('--no-session-zscore',action='store_true')
    ap.add_argument('--force',action='store_true',help='Overwrite existing finished subject outputs')
    ap.add_argument('--synthetic-test',action='store_true',help='ONLY for bundled synthetic unit tests')
    a=ap.parse_args()
    if not 0<a.val_fraction<0.5: ap.error('val_fraction must be between 0 and 0.5')
    if a.alpha_vertices<1: ap.error('alpha-vertices must >=1')
    if any(s<1 or s>8 for s in a.subjects): ap.error('subjects must be integers 1..8')
    subjects=sorted(set(a.subjects))
    dims=[int(v) for v in a.pca_dims.split(',')]
    if len(dims)!=4 or any(v<=0 for v in dims): ap.error('pca-dims requires four positive integers')
    pca_dims=dict(zip([x[0] for x in GROUPS],dims))
    alpha_grid=[float(v) for v in a.alpha_grid.split(',')]
    if not alpha_grid or any(v<=0 for v in alpha_grid): ap.error('alpha-grid must contain positive numbers')
    root=a.root.resolve()
    arrays=load_features(root)
    if a.synthetic_test:
        # Generated local test data have intentionally fewer than 73k images/8 subjects.
        test_ids=choose_common_test_ids(root,subjects,require_eight=False)
    else:
        test_ids=choose_common_test_ids(root,subjects,require_eight=True)
    test_notes={'n_common_test_images':len(test_ids),'split_method':'shared images with >=3 exposures for all 8 subjects',
                'validation_fraction_unique_non_test_images':a.val_fraction,
                'seed':a.seed}
    print('Held-out shared test images:',len(test_ids),flush=True)
    smoke=a.max_sessions is not None or a.max_vertices is not None or a.synthetic_test
    dest=root/'analysis'/'encoding'/('_smoke' if smoke else '')
    dest.mkdir(parents=True,exist_ok=True)
    config_path = dest/'stage3_config.json'
    new_config = {'subjects':subjects,'pca_dims':pca_dims,'split':test_notes,
                  'ncsnr_min':a.ncsnr_min,'zscore':not a.no_session_zscore,
                  'alpha_grid':alpha_grid,'alpha_vertices':a.alpha_vertices,
                  'beta_variant':BETA_VARIANT, 'smoke':smoke,
                  'max_sessions':a.max_sessions,'max_vertices':a.max_vertices}
    if config_path.exists() and not a.force:
        previous = json.loads(config_path.read_text(encoding='utf-8'))
        if previous != new_config:
            raise RuntimeError('Existing output uses a different Stage3 configuration. '
                               'Use the original arguments, or move the old analysis/encoding directory '
                               'aside and rerun. --force explicitly overwrites subject outputs.')
    save_json(config_path,new_config)
    for sid in subjects:
        out=dest/f'subj{sid:02d}'
        if not a.force and (out/'lh.fit_summary.json').exists() and (out/'rh.fit_summary.json').exists():
            print(f'SKIP subj{sid:02d} (already finished; --force to recompute)',flush=True)
            continue
        tab=get_trial_table(root,sid)
        if a.max_sessions is not None:
            tab=tab.loc[tab['session_1based']<=a.max_sessions].reset_index(drop=True)
        img_ids, splits=make_split(tab,test_ids,a.seed+sid,a.val_fraction)
        X,feature_slices,notes=build_feature_design(arrays,img_ids,splits,pca_dims,a.seed)
        print(f'\nsubj{sid:02d}: {len(img_ids)} trials, design={X.shape}, '
              f'splits={[(k,int((splits==i).sum())) for i,k in enumerate(SPLIT_NAMES)]}',flush=True)
        for hemi in ['lh','rh']:
            if not a.force and (out/f'{hemi}.fit_summary.json').exists():
                print('SKIP',sid,hemi,flush=True)
                continue
            stats=sufficient_stats(root,sid,hemi,tab,X,splits,test_ids,
                      a.ncsnr_min,not a.no_session_zscore,a.max_vertices,a.max_sessions)
            results,fit_notes=fit_models(stats,X,feature_slices,notes,a.seed+sid,alpha_grid,a.alpha_vertices)
            summary={'subject':f'subj{sid:02d}', 'hemi':hemi, 'created_utc':datetime.now(timezone.utc).isoformat(),
                  'trials':len(img_ids),'n_train_trials':stats['n_train_trials'],'n_validation_trials':stats['n_val_trials'],
                  'n_test_trials':stats['n_test_trials'],'n_test_distinct_images':stats['n_test_images'],
                  'n_vertices_modeled':len(stats['vertices']),'n_vertices_after_missing_qc':int(stats['qc_mask'].sum()),
                  'n_vertices_fsaverage':int(stats['n_vertices']), 'features':notes,'fit':fit_notes,
                  'metrics':'Held-out signed R2, using zero baseline after TRAIN-only per-session centering; '
                            'unique_<group> = R2(full) - R2(without_<group>) on identical test images.'}
            export_results(out,results,summary,hemi)
            print('SAVED',out,hemi,flush=True)
            del stats,results
        del X
    if not smoke and subjects == list(range(1,9)):
        if all((dest/f'subj{s:02d}'/'lh.fit_summary.json').exists() and (dest/f'subj{s:02d}'/'rh.fit_summary.json').exists() for s in subjects):
            write_group_mean(root,subjects,pca_dims,test_notes)
    print('STAGE3 COMPLETE',flush=True)


if __name__=='__main__':
    main()
