#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""NSD stage 1: local-only download audit, trial-to-image mapping, and image preview.

Usage (PowerShell):
  py -m pip install numpy scipy pandas h5py nibabel pillow
  py .\NSD_stage1_audit.py --root ./data/nsd

Works with fsaverage / betas_fithrf_GLMdenoise_RR downloaded in the prior workflow.
Never loads a complete session beta array or the whole image HDF5 into RAM.
"""
import argparse
import json
import re
from datetime import datetime, timezone
from pathlib import Path

import h5py
import nibabel as nib
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from scipy.io import loadmat

SUBJECT_SESSIONS = [40, 40, 32, 30, 40, 32, 40, 30]
BETA_VERSION = 'betas_fithrf_GLMdenoise_RR'


def shape_str(img):
    return 'x'.join(map(str, img.shape))


def get_image(h5, ix):
    arr = np.asarray(h5['imgBrick'][int(ix)], dtype=np.uint8)
    # Distributed NSD HDF5 imgBrick is [images, height, width, channels].
    if arr.ndim != 3:
        raise ValueError(f'Unexpected image dimensions {arr.shape}')
    if arr.shape[0] == 3 and arr.shape[-1] != 3:
        arr = np.moveaxis(arr, 0, -1)
    if arr.shape[-1] != 3:
        raise ValueError(f'Unexpected color image shape {arr.shape}')
    return Image.fromarray(arr, 'RGB')


def audit_manifest(root, report):
    manifest = root / '_manifest' / 'nsd_selected_objects.csv'
    if not manifest.exists():
        report['manifest'] = {'available': False, 'note': 'No S3 manifest, beta-specific checks still run.'}
        return
    m = pd.read_csv(manifest, encoding='utf-8-sig')
    if not {'Key', 'Bytes'}.issubset(m.columns):
        report['warnings'].append('Manifest exists but does not contain Key and Bytes columns')
        return
    problems = []
    count = 0
    for record in m.itertuples(index=False):
        p = root / Path(str(record.Key))
        try:
            expected = int(record.Bytes)
        except Exception:
            problems.append(f'Invalid size: {record.Key}')
            continue
        count += 1
        if not p.is_file():
            problems.append(f'MISSING: {record.Key}')
        elif p.stat().st_size != expected:
            problems.append(f'SIZE MISMATCH: {record.Key}: local={p.stat().st_size} expected={expected}')
    report['manifest'] = {
        'available': True, 'files_listed': count, 'files_with_size_or_existence_errors': len(problems),
        'first_problems': problems[:30],
        'note': 'Byte-size audit is not a cryptographic checksum.'
    }
    if problems:
        report['errors'].append(f'Manifest: {len(problems)} missing or wrong-sized files')


def audit_beta(root, report):
    total_expected = 0
    total_found = 0
    for i, n_sessions in enumerate(SUBJECT_SESSIONS, start=1):
        subj = f'subj{i:02d}'
        subdir = root / 'nsddata_betas' / 'ppdata' / subj / 'fsaverage' / BETA_VERSION
        expected = [subdir / f'{h}.betas_session{s:02d}.mgh'
                    for s in range(1, n_sessions + 1) for h in ('lh', 'rh')]
        missing = [str(p.relative_to(root)) for p in expected if not p.exists()]
        found = len(expected) - len(missing)
        total_expected += len(expected)
        total_found += found
        ncsnr = {h: (subdir / f'{h}.ncsnr.mgh').exists() for h in ('lh','rh')}
        item = {'sessions_expected': n_sessions, 'beta_files_expected': len(expected),
                'beta_files_found': found, 'missing_beta_files': missing[:10],
                'ncsnr_present': ncsnr}
        for s in [1, n_sessions]:
            p = subdir / f'lh.betas_session{s:02d}.mgh'
            if p.is_file():
                try:
                    header = nib.load(str(p))
                    item[f'lh_session{s:02d}_shape'] = shape_str(header)
                    if header.shape != (163842, 1, 1, 750):
                        report['errors'].append(f'Unexpected {subj} beta dimensions: {p.name}: {header.shape}')
                except Exception as exc:
                    report['errors'].append(f'Could not read beta header {p.name}: {exc}')
        for h, ok in ncsnr.items():
            if ok:
                try:
                    nc = nib.load(str(subdir / f'{h}.ncsnr.mgh'))
                    item[f'{h}_ncsnr_shape'] = shape_str(nc)
                    if nc.shape[0] != 163842:
                        report['errors'].append(f'Unexpected {subj} {h} ncsnr shape {nc.shape}')
                except Exception as exc:
                    report['errors'].append(f'Could not read {subj} {h} ncsnr: {exc}')
        if missing or not all(ncsnr.values()):
            report['errors'].append(f'{subj}: {len(missing)} missing beta files, NCSNR={ncsnr}')
        report['subjects'][subj] = item
    report['beta_files_total'] = {'expected': total_expected, 'found': total_found}


def prepare_trial_tables(root, report, preview_count):
    dpath = root / 'nsddata' / 'experiments' / 'nsd' / 'nsd_expdesign.mat'
    cpath = root / 'nsddata' / 'experiments' / 'nsd' / 'nsd_stim_info_merged.csv'
    hpath = root / 'nsddata_stimuli' / 'stimuli' / 'nsd' / 'nsd_stimuli.hdf5'
    for p in (dpath, cpath, hpath):
        if not p.exists():
            report['errors'].append(f'Missing essential file: {p}')
    if any(not p.exists() for p in (dpath,cpath,hpath)):
        return

    d = loadmat(dpath)
    order = np.asarray(d['masterordering']).reshape(-1).astype(np.int64)
    subjectim = np.asarray(d['subjectim'], dtype=np.int64)
    report['experiment_design'] = {'masterordering_shape': list(np.shape(d['masterordering'])),
                                   'subjectim_shape': list(subjectim.shape)}
    if order.size != 30000 or subjectim.shape != (8, 10000):
        report['errors'].append(f'Unexpected masterordering/subjectim sizes: {order.size} / {subjectim.shape}')
        return
    if order.min() < 1 or order.max() > 10000:
        report['errors'].append('masterordering values outside 1..10000')
        return
    if subjectim.min() < 1 or subjectim.max() > 73000:
        report['errors'].append('subjectim image IDs outside 1..73000')
        return

    meta = pd.read_csv(cpath)
    report['metadata'] = {'rows': len(meta), 'columns': list(meta.columns)}
    if len(meta) != 73000:
        report['errors'].append(f'Image metadata rows={len(meta)}; expected 73000')
    if 'nsdId' in meta.columns:
        meta = meta.set_index('nsdId', drop=True)
    else:
        report['warnings'].append('nsdId field missing: using CSV row positions to join image data')
        meta.index = np.arange(len(meta))
    if meta.index.min() == 1 and meta.index.max() == 73000:
        meta.index = meta.index - 1
        report['warnings'].append('Converted 1-based metadata index to 0-based')
    if not meta.index.is_unique:
        report['errors'].append('Duplicate metadata index; please inspect nsd_stim_info_merged.csv')
        return

    outdir = root / 'analysis' / 'trial_image_index'
    outdir.mkdir(parents=True, exist_ok=True)
    # Critical mapping: masterordering positions index subjectim, whose values index 73k HDF5.
    zero_order = order - 1
    for subj_id, sessions in enumerate(SUBJECT_SESSIONS):
        subj = f'subj{subj_id+1:02d}'
        n = 750 * sessions
        idx = np.arange(n, dtype=np.int64)
        img_ids = subjectim[subj_id, zero_order[:n]] - 1
        if img_ids.min() < 0 or img_ids.max() >= 73000:
            report['errors'].append(f'Out-of-range HDF5 image index for {subj}')
            continue
        table = pd.DataFrame({
            'subject': subj,
            'session_1based': idx // 750 + 1,
            'beta_trial_in_session_0based': idx % 750,
            'beta_trial_in_session_1based': idx % 750 + 1,
            'nsd_image_index_0based': img_ids,
            'nsd_image_ID_1based': img_ids + 1,
            'is_shared1000_design': zero_order[:n] < 1000,
        })
        col = [c for c in ('cocoId', 'cocoSplit', 'shared1000') if c in meta.columns]
        if col:
            table = table.join(meta[col], on='nsd_image_index_0based')
        dest = outdir / f'{subj}_trial_to_image.csv'
        table.to_csv(dest, index=False, encoding='utf-8-sig')
        report['subjects'][subj]['trials_mapped'] = n
        report['subjects'][subj]['distinct_images'] = int(len(np.unique(img_ids)))
        report['subjects'][subj]['shared_trials'] = int((zero_order[:n] < 1000).sum())
        report['subjects'][subj]['trial_map_csv'] = str(dest)

    with h5py.File(hpath, 'r') as h5:
        if 'imgBrick' not in h5:
            report['errors'].append('HDF5 dataset imgBrick missing')
            return
        brick = h5['imgBrick']
        report['stimuli'] = {'shape': list(brick.shape), 'dtype': str(brick.dtype)}
        if brick.shape[0] != 73000:
            report['errors'].append(f'HDF5 images={brick.shape[0]}; expected 73000')
            return
        if preview_count > 0:
            trial_imgs = subjectim[0, zero_order[:750]] - 1
            n = min(preview_count, 750)
            sampled = np.unique(trial_imgs[np.linspace(0, 749, n).round().astype(int)])
            tile = 230
            cols = min(4, len(sampled))
            rows = (len(sampled) + cols - 1) // cols
            sheet = Image.new('RGB', (cols * tile, rows * 250), 'white')
            draw = ImageDraw.Draw(sheet)
            for j, imgid in enumerate(sampled):
                im = get_image(h5, imgid)
                im.thumbnail((220, 220))
                x = (j % cols) * tile + 5
                y = (j // cols) * 250 + 5
                sheet.paste(im, (x, y))
                draw.text((x, y + 222), f'NSD image #{int(imgid)} (0-based)', fill='black')
            preview = root / 'analysis' / 'image_preview' / 'NSD_subj01_session01_sample.jpg'
            preview.parent.mkdir(parents=True, exist_ok=True)
            sheet.save(preview, quality=92)
            report['stimuli']['preview'] = str(preview)


def main():
    pa = argparse.ArgumentParser(description=__doc__)
    pa.add_argument('--root', type=Path, default=Path('./data/nsd'))
    pa.add_argument('--preview', type=int, default=12)
    a = pa.parse_args()
    root = a.root.resolve()
    if not root.exists():
        raise SystemExit(f'NSD root not found: {root}')
    report = {'timestamp_utc': datetime.now(timezone.utc).isoformat(),
              'root': str(root), 'subjects': {}, 'warnings': [], 'errors': []}
    print('1/3 Auditing local S3 manifest / file sizes...')
    audit_manifest(root, report)
    print('2/3 Auditing 8 subjects and beta headers...')
    audit_beta(root, report)
    print('3/3 Matching trials to images and creating a preview...')
    prepare_trial_tables(root, report, a.preview)
    dest = root / 'analysis' / 'QC'
    dest.mkdir(parents=True, exist_ok=True)
    outfile = dest / 'nsd_stage1_report.json'
    outfile.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
    print('\n=== NSD stage 1 results ===')
    print(f"Beta files: {report['beta_files_total']['found']}/{report['beta_files_total']['expected']}")
    if report.get('manifest', {}).get('available'):
        print('Manifest mismatch/missing:', report['manifest']['files_with_size_or_existence_errors'])
    print('Subject trial maps:', sum('trial_map_csv' in item for item in report['subjects'].values()), '/8')
    print('Errors:', len(report['errors']), '| Warnings:', len(report['warnings']))
    for m in report['errors'][:8]: print(' ERROR:', m)
    for m in report['warnings'][:5]: print(' WARNING:', m)
    print('Full report:', outfile)
    print('Image preview:', report.get('stimuli', {}).get('preview', 'Not produced'))
    if report['errors']:
        print('STATUS: NEEDS ATTENTION; do not proceed to encoding until resolved.')
        raise SystemExit(2)
    print('STATUS: PASS. Ready for visual feature extraction / encoding pipeline.')

if __name__ == '__main__':
    main()
