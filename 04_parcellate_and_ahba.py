#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Stage 4A: NSD fsaverage maps -> Schaefer-200 parcels -> AHBA expression.

Use the same Schaefer atlas release (v0.14.3) for surface annotation and
MNI volume. Main sample-aligned analysis is left hemisphere, with no mirroring.
No inference or gene enrichment is performed here.

Run: python NSD_stage4a_bridge.py --root ./data/nsd --step all
"""
from __future__ import annotations
import argparse
import json
import os
import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from nibabel.freesurfer.io import read_annot

MAPS = ('full', 'unique_low', 'unique_early', 'unique_middle', 'unique_clip')
MAJOR_MAPS = ('full', 'unique_middle', 'unique_clip')
RELEASE = 'v0.14.3-Update_Yeo2011_Schaefer2018_labelname'
CBIG_BASE = ('https://raw.githubusercontent.com/ThomasYeoLab/CBIG/' + RELEASE
             + '/stable_projects/brain_parcellation/Schaefer2018_LocalGlobal/'
             + 'Parcellations/FreeSurfer5.3/fsaverage/label/')


def emit_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    t = path.with_suffix('.tmp')
    t.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')
    os.replace(t, path)


def fetch_file(url, dst):
    if dst.exists() and dst.stat().st_size > 4096:
        return dst
    dst.parent.mkdir(parents=True, exist_ok=True)
    print('Downloading:', url, flush=True)
    req = urllib.request.Request(url, headers={'User-Agent':'NSD-AHBA-Research/1.0'})
    tmp = dst.with_suffix(dst.suffix + '.part')
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=120) as resp, tmp.open('wb') as w:
                while True:
                    buf=resp.read(1024*1024)
                    if not buf: break
                    w.write(buf)
            if tmp.stat().st_size < 4096:
                raise RuntimeError('File unexpectedly short: '+str(dst))
            tmp.replace(dst)
            return dst
        except Exception as exc:
            print(f'  Download failed ({attempt+1}/3): {exc}', flush=True)
            if attempt == 2: raise
            time.sleep(3)
    return dst


def as_str(v):
    return v.decode('utf-8') if isinstance(v,bytes) else str(v)


def atlas_info(root):
    from nilearn.datasets import fetch_atlas_schaefer_2018
    atlas = fetch_atlas_schaefer_2018(n_rois=200, yeo_networks=7, resolution_mm=2,
              data_dir=str(root/'atlases'/'nilearn'), verbose=1)
    names=[as_str(x) for x in atlas.labels]
    if len(names)==200:
        ids=list(range(1,201))
    elif len(names)==201 and names[0].lower().startswith('background'):
        ids=list(range(1,201))
        names=names[1:]
    else:
        raise ValueError('Unexpected Schaefer atlas names length: '+str(len(names)))
    if len(names)!=len(set(names)):
        raise ValueError('Duplicate Schaefer parcel names')
    df=pd.DataFrame({'id':ids,'name':names})
    df['hemisphere']=df.name.map(lambda s: 'L' if '_LH_' in s else ('R' if '_RH_' in s else 'unknown'))
    if (df.hemisphere=='unknown').any():
        raise ValueError('Unable to parse hemisphere from Schaefer names')
    df['structure']='cortex'
    df['network']=df.name.str.split('_').str[2]
    assert (df.hemisphere=='L').sum()==100 and (df.hemisphere=='R').sum()==100
    return atlas, df


def surface_labels(root, info):
    label_dir=root/'atlases'/'schaefer2018_fsaverage'
    name_to_id=dict(zip(info.name, info.id))
    index_by_hemi={}
    for hemi in ('lh','rh'):
        filename=f'{hemi}.Schaefer2018_200Parcels_7Networks_order.annot'
        path=fetch_file(CBIG_BASE + filename,label_dir/filename)
        lab, _, names=read_annot(str(path), orig_ids=False)
        if lab.size!=163842:
            raise RuntimeError(f'{hemi} .annot length={lab.size}, expected 163842')
        idx=np.zeros(lab.size, dtype=np.int16)
        count=0
        for j, nm in enumerate(names):
            name=as_str(nm)
            mask=lab==j
            if not mask.any(): continue
            if name not in name_to_id:
                # Unknown medial wall, etc. is excluded
                if any(x in name.lower() for x in ('unknown','medialwall','medial_wall')):
                    continue
                raise ValueError(f'Schaefer annotation name not in MNI atlas: {name}')
            parcel_id=name_to_id[name]
            if info.set_index('id').loc[parcel_id,'hemisphere'] != ('L' if hemi=='lh' else 'R'):
                raise ValueError('Hemisphere mismatch: '+name)
            idx[mask]=parcel_id
            count+=1
        if count!=100 or len(set(idx.tolist())-{0})!=100:
            raise ValueError(f'{hemi}: matched {count} parcels, expected 100; verify atlas version.')
        index_by_hemi[hemi]=idx
        print(f'{hemi} parcellation: {count} labels, {np.sum(idx>0)} vertices')
    return index_by_hemi


def summarize_function(root, info, labels, min_coverage, min_subjects):
    src=root/'analysis'/'encoding'
    out=root/'analysis'/'stage4a'
    out.mkdir(parents=True,exist_ok=True)
    rows=[]
    for hemi in ('lh','rh'):
        rinfo=info[info.hemisphere==('L' if hemi=='lh' else 'R')]
        index=labels[hemi]
        for pid in rinfo.id:
            mask=index==pid
            total=int(mask.sum())
            if total < 1: raise RuntimeError(f'Missing surface vertices: {pid}')
            for sid in range(1,9):
                subject=f'subj{sid:02d}'
                for metric in MAPS:
                    tag=f'{hemi}.{metric}.delta_r2.npy' if metric.startswith('unique_') else f'{hemi}.{metric}.r2.npy'
                    path=src/subject/tag
                    if not path.is_file(): raise FileNotFoundError(path)
                    arr=np.load(path,mmap_mode='r')
                    if arr.shape!=(163842,):
                        raise ValueError(f'{path} wrong shape {arr.shape}')
                    value=arr[mask]
                    valid=np.isfinite(value)
                    fraction=float(np.mean(valid))
                    mean=(float(np.mean(value[valid], dtype=np.float64))
                          if fraction>=min_coverage else np.nan)
                    rows.append({'id':int(pid),'subject':subject,'map':metric,
                                 'value':mean, 'fraction_valid':round(fraction,5),
                                 'n_vertices_parcel':total})
    per=pd.DataFrame(rows)
    per.to_csv(out/'parcel_by_subject.csv',index=False)
    avg=per.groupby(['id','map'],as_index=False).agg(
        mean=('value','mean'), n_subjects=('value','count'),
        mean_fraction_valid=('fraction_valid','mean'))
    # Pivot main features to wide format. Quality filter is on subject coverage, not on effect sign.
    wide=info.copy()
    for metric in MAPS:
        sm=avg[avg['map']==metric].set_index('id')
        wide[metric]=wide['id'].map(sm['mean'])
        wide['n_'+metric]=wide['id'].map(sm['n_subjects']).fillna(0).astype(int)
    wide.to_csv(out/'functional_200parcels_all.csv',index=False)
    req=wide['hemisphere'].eq('L')
    for metric in MAJOR_MAPS:
        req &= wide['n_'+metric]>=min_subjects
    ready=wide[req].copy()
    ready.to_csv(out/'functional_left_ready.csv',index=False)
    qc={'atlas':'Schaefer2018 200 parcels, 7 networks, v0.14.3',
        'min_subjects_per_parcel':min_subjects, 'min_valid_vertex_fraction_per_subject':min_coverage,
        'regions_total':200,'regions_left_ready':int(len(ready)),
        'regions_left_available_before_filter':100,
        'features':list(MAPS), 'primary_phenotypes':list(MAJOR_MAPS)}
    emit_json(out/'projection_report.json',qc)
    print('Saved functional parcellation:',out,'\nEligible left parcels:',len(ready))
    if len(ready)<25:
        print('WARNING: Fewer than 25 left regions have adequate functional coverage; '
              'inspect projection_report.json before gene modelling.')
    return ready


def genes_align(root, atlas, info, min_subjects):
    import abagen
    out=root/'analysis'/'stage4a'
    func=out/'functional_left_ready.csv'
    if not func.exists():
        raise FileNotFoundError('Please run --step project first: '+str(func))
    info_for_abagen=info[['id','hemisphere','structure']].copy()
    print('Preparing AHBA microarray data (downloads on first run).',flush=True)
    expression, counts, report=abagen.get_expression_data(
         str(atlas.maps), atlas_info=info_for_abagen, data_dir=str(root/'AHBA'/'abagen'),
         lr_mirror=None, missing=None, probe_selection='diff_stability',
         sample_norm='srs', gene_norm='srs', region_agg='donors',
         return_counts=True, return_report=True, verbose=1, n_proc=1)
    # No interpolation or artificial densification of unsampled parcels.
    expression.index=pd.to_numeric(expression.index,errors='raise').astype(int)
    counts.index=pd.to_numeric(counts.index,errors='raise').astype(int)
    expression.to_csv(out/'ahba_expression_all_matched_parcels.csv')
    counts.to_csv(out/'ahba_tissue_sample_counts.csv')
    (out/'abagen_methods.txt').write_text(str(report),encoding='utf-8')
    f=pd.read_csv(func)
    genes=expression.loc[expression.index.isin(f.id)].copy()
    # no missing genes for a parcel allowed; unmeasured parcels are absent.
    genes=genes.dropna(how='all')
    retained=f[f.id.isin(genes.index)].set_index('id').sort_index()
    genes=genes.reindex(retained.index)
    aligned=retained.join(genes,how='inner',validate='one_to_one')
    aligned.to_csv(out/'aligned_left_function_and_genes.csv',index_label='id')
    emit_json(out/'alignment_report.json',{
         'functional_left_parcels_ready':int(len(f)),
         'parcels_matched_to_AHBA':int(len(aligned)),
         'gene_columns':int(genes.shape[1]),
         'sample_counts_nonzero_parcels':int((counts.sum(axis=1)>0).sum()),
         'primary_outcomes':list(MAJOR_MAPS),
         'analysis_hemisphere':'left','mirror':None,'missing_interpolation':None,
         'interpretation':'spatial association across independent donor populations; not paired observations'})
    print('Aligned AHBA matrix:',aligned.shape,'\nSaved:',out/'aligned_left_function_and_genes.csv')
    if len(aligned)<20:
        print('WARNING: few parcels matched; a gene-wide regression would likely be unstable.')


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root',default='./data/nsd')
    ap.add_argument('--step',choices=['project','genes','all'],default='all')
    ap.add_argument('--min-subjects',type=int,default=6)
    ap.add_argument('--min-coverage',type=float,default=0.25)
    a=ap.parse_args()
    if not 1<=a.min_subjects<=8: ap.error('--min-subjects must be 1..8')
    if not 0<a.min_coverage<=1: ap.error('--min-coverage must be (0,1]')
    root=Path(a.root)
    if not root.is_dir(): raise FileNotFoundError(root)
    atlas, info=atlas_info(root)
    out=root/'analysis'/'stage4a'
    out.mkdir(parents=True,exist_ok=True)
    info.to_csv(out/'schaefer_parcel_lookup.csv',index=False)
    if a.step in ('project','all'):
        labels=surface_labels(root,info)
        summarize_function(root,info,labels,a.min_coverage,a.min_subjects)
    if a.step in ('genes','all'):
        genes_align(root,atlas,info,a.min_subjects)
    print('STAGE 4A COMPLETE')


if __name__=='__main__':
    main()
