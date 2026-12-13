#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""NSD Stage 4H: descriptive NSD-subject and AHBA-donor consistency.

Existing environment, from PS ./results>:
  & .\\.venv_ahba\\Scripts\\python.exe .\\NSD_stage4h_reliability.py --root . --self-test
  & .\\.venv_ahba\\Scripts\\python.exe .\\NSD_stage4h_reliability.py --root . --mode subjects
  & .\\.venv_ahba\\Scripts\\python.exe .\\NSD_stage4h_reliability.py --root . --mode donors

NO significance test / no new feature selection / no neural mechanism inference.
Main candidate fixed as CRYZL2P x unique_clip, 18 CLIP pathways defined
PREVIOUSLY in Stage 4F and carried forward into Stage 4G. Each GSEA ES is
descriptive in per-subject/per-donor maps and cannot 'validate' spatial GSEA.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

OUTCOMES = ('unique_clip', 'unique_middle', 'full')
META = {'id','name','hemisphere','structure','network',
        'full','unique_low','unique_early','unique_middle','unique_clip',
        'n_full','n_unique_low','n_unique_early','n_unique_middle','n_unique_clip'}
MAIN_GENE = 'CRYZL2P'
VERSION = '4h-1.1-donor-missing-qc'


def sha256(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1<<20), b''): h.update(b)
    return h.hexdigest()


def write_json(path,obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp=path.with_suffix('.json.part')
    temp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    os.replace(temp,path)


def load_base(root):
    path=root/'analysis'/'stage4a'/'aligned_left_function_and_genes.csv'
    if not path.exists(): raise FileNotFoundError(path)
    df=pd.read_csv(path).sort_values('id').reset_index(drop=True)
    if len(df)!=100 or df.id.duplicated().any() or not df.hemisphere.eq('L').all():
        raise ValueError('Expected 100 unique left hemisphere parcels from Stage4A')
    genes=[str(c) for c in df.columns if c not in META]
    if MAIN_GENE not in genes: raise ValueError('Main candidate CRYZL2P absent from expression matrix')
    G=df[genes].to_numpy(float)
    if not np.isfinite(G).all(): raise ValueError('Nonfinite AHBA group expression values')
    p=root/'analysis'/'stage4c'/'parcel_visual_phenotypes_and_coordinates.csv'
    if not p.exists(): raise FileNotFoundError(p)
    pos=pd.read_csv(p).set_index('id').reindex(df.id)
    xyz=pos[['mni_x','mni_y','mni_z']].to_numpy(float)
    if not np.isfinite(xyz).all(): raise ValueError('MNI parcel centroids missing')
    dum=pd.get_dummies(df.network,prefix='network',drop_first=True,dtype=float)
    xyz=(xyz-xyz.mean(axis=0))/np.maximum(xyz.std(axis=0),1e-12)
    X=np.column_stack([np.ones(len(df)),dum.to_numpy(float),xyz])
    if np.linalg.matrix_rank(X)<X.shape[1]: raise ValueError('Nuisance matrix rank deficiency')
    return df, genes, G, X, sha256(path)


def load_paths(root,genes):
    p=root/'analysis'/'stage4g_spatial_gsea'/'previous_CLIP_18_pathways_spatial_comparison.csv'
    if not p.exists(): raise FileNotFoundError(p)
    previous=pd.read_csv(p)
    if len(previous)!=18 or previous.gene_set.duplicated().any() or not previous.outcome.eq('unique_clip').all():
        raise ValueError('Stage4G should contain exactly the 18 original CLIP exploratory pathways')
    wanted=set(previous.gene_set)
    libraries=[('BP',root/'analysis'/'stage4f_pathways_modules'/'gmt'/'GO_Biological_Process_2025.gmt'),
               ('CC',root/'analysis'/'stage4f_pathways_modules'/'gmt'/'GO_Cellular_Component_2025.gmt')]
    gset={}
    gene_index={g:i for i,g in enumerate(genes)}
    for tag,lib in libraries:
        if not lib.exists(): raise FileNotFoundError(lib)
        with lib.open(encoding='utf-8-sig') as f:
            for line in f:
                fields=line.rstrip('\r\n').split('\t')
                if len(fields)<4: continue
                key=tag+'__'+fields[0].strip()
                if key not in wanted: continue
                available={v.split(',',1)[0].strip().upper() for v in fields[2:] if v.strip()}
                indices=np.asarray(sorted(gene_index[x] for x in available if x in gene_index),dtype=int)
                gset[key]=indices
    if set(gset)!=wanted:
        raise ValueError('GO library changed: missing original CLIP terms: '+str(sorted(wanted-set(gset))))
    # Keep EXACT prior member counts: prevents silent gene set library drift.
    for z in previous.itertuples():
        if len(gset[z.gene_set]) != int(z.n_ahba_genes):
            raise ValueError('GO pathway membership has changed since Stage4G: '+z.gene_set)
    return previous,gset


def partial_correlations(Y,G,X):
    """Compute phenotype (n,) against genes (n,g), adjusting fixed nuisances."""
    Q=np.linalg.qr(X,mode='reduced')[0]
    if np.linalg.matrix_rank(X)!=X.shape[1]:
        raise ValueError('Nuisance rank deficiency on selected parcels')
    Y=np.asarray(Y,float).reshape(-1)
    G=np.asarray(G,float)
    yr=Y-Q@(Q.T@Y)
    gr=G-Q@(Q.T@G)
    yn=np.linalg.norm(yr)
    gn=np.linalg.norm(gr,axis=0)
    with np.errstate(divide='ignore',invalid='ignore'):
        r=(yr@gr)/(yn*gn)
    r[(gn<1e-12)|(~np.isfinite(r))]=np.nan
    if yn<1e-12: r[:]=np.nan
    return np.clip(r,-1,1)


def weighted_gsea_es(scores, members):
    """Weighted running-sum GSEA ES (p=1), matches Stage4G definition."""
    x=np.asarray(scores,float)
    if not np.isfinite(x).all(): raise ValueError('GSEA scores contain NaNs')
    k=len(members);n=len(x)
    if not 1<k<n: return np.nan
    order=np.argsort(-x,kind='mergesort')
    mask=np.zeros(n,dtype=bool);mask[np.asarray(members,dtype=int)]=True
    hit=mask[order];w=np.abs(x[order]);h=w[hit].sum()
    if h<1e-20: return 0.0
    increments=np.where(hit,w/h,-1.0/(n-k))
    walk=np.cumsum(increments)
    hi=max(0.0,float(walk.max()));lo=min(0.0,float(walk.min()))
    return hi if hi>=-lo else lo


def pathway_es(scores,gsets):
    return {name:weighted_gsea_es(scores,idx) for name,idx in gsets.items()}


def add_es_rows(dest,entity,entity_id,es_values,prior,coverage,extra=None):
    prior_map=prior.set_index('gene_set')['observed_ES_weighted_p1']
    for key,value in es_values.items():
        orig=float(prior_map[key]);direction=np.sign(orig)
        row={'entity':entity,'entity_id':str(entity_id),'outcome':'unique_clip',
             'gene_set':key,'n_parcels':int(coverage),
             'ES':float(value) if np.isfinite(value) else np.nan,
             'stage4g_group_ES':orig,
             'direction_same_as_group':bool(np.sign(value)==direction) if np.isfinite(value) and value!=0 else np.nan}
        if extra: row.update(extra)
        dest.append(row)


def summarize_es(es_df,expected,who):
    rows=[]
    for prior in expected.itertuples():
        item=es_df[es_df.gene_set==prior.gene_set]
        z=item.ES.to_numpy(float)
        finite=np.isfinite(z)&(z!=0)
        cnt=int(finite.sum())
        match=int(np.sum(np.sign(z[finite])==np.sign(prior.observed_ES_weighted_p1)))
        rows.append({'unit':who,'gene_set':prior.gene_set,
                     'stage4g_group_ES':float(prior.observed_ES_weighted_p1),
                     'n_units_available':cnt,'n_same_direction':match,
                     'fraction_same_direction':(match/cnt if cnt else np.nan),
                     'ES_median':float(np.median(z[finite])) if cnt else np.nan,
                     'ES_min':float(np.min(z[finite])) if cnt else np.nan,
                     'ES_max':float(np.max(z[finite])) if cnt else np.nan})
    return pd.DataFrame(rows)


def run_subjects(root,out,df,genes,G,X,prior,gsets):
    path=root/'analysis'/'stage4a'/'parcel_by_subject.csv'
    if not path.exists(): raise FileNotFoundError('Stage4A did not save per-subject parcellation: '+str(path))
    s=pd.read_csv(path)
    required={'id','subject','map','value','fraction_valid'}
    if not required.issubset(s): raise ValueError('Stage4A parcel_by_subject columns missing '+str(required-set(s)))
    ids=df.id.to_numpy(dtype=int)
    subjects=[f'subj{i:02d}' for i in range(1,9)]
    gene_col=genes.index(MAIN_GENE)
    r_rows=[]; es_rows=[]; loo_rows=[]; coverage=[]
    per={}
    for phenotype in OUTCOMES:
        wide=s[s['map']==phenotype].pivot(index='id',columns='subject',values='value').reindex(ids)
        if not set(subjects).issubset(wide.columns): raise ValueError('Missing subject for '+phenotype)
        wide=wide[subjects]
        per[phenotype]=wide
        for sid in subjects:
            y=wide[sid].to_numpy(float)
            valid=np.isfinite(y)
            n=int(valid.sum()); coverage.append({'outcome':phenotype,'subject':sid,'n_valid_parcels':n})
            if n <= X.shape[1]+10:
                raise ValueError(f'{sid} {phenotype}: too few parcels ({n}) to assess reliability')
            r=partial_correlations(y[valid],G[valid],X[valid]);rc=float(r[gene_col])
            r_rows.append({'subject':sid,'outcome':phenotype,'n_parcels':n,'gene':MAIN_GENE,'partial_r':rc,
                           'same_sign_as_stage4c_clip':bool(rc>0) if phenotype=='unique_clip' else np.nan})
            if phenotype=='unique_clip':
                es=pathway_es(r,gsets)
                add_es_rows(es_rows,'NSD_subject',sid,es,prior,n)
        for sid in subjects:
            other=[c for c in subjects if c!=sid]
            group7=wide[other].mean(axis=1).to_numpy(float)
            valid=np.isfinite(group7)
            n=int(valid.sum())
            if n <= X.shape[1]+10: raise ValueError('LOO group insufficient parcels')
            rc=float(partial_correlations(group7[valid],G[valid][:,[gene_col]],X[valid])[0])
            loo_rows.append({'left_out_subject':sid,'outcome':phenotype,'gene':MAIN_GENE,
                             'n_parcels':n,'partial_r_group_of_remaining_7':rc})
    # Original Stage4A functional-wide map must match the parcel-by-subject input.
    diffs={}
    for phenotype in OUTCOMES:
        reconstructed=per[phenotype].mean(axis=1).to_numpy(float)
        stored=df[phenotype].to_numpy(float)
        maxdiff=float(np.max(np.abs(reconstructed-stored)))
        diffs[phenotype]=maxdiff
        if maxdiff>2e-6: raise RuntimeError('Subject maps do not reproduce Stage4A group map for '+phenotype)
    gene=pd.DataFrame(r_rows)
    es=pd.DataFrame(es_rows)
    loo=pd.DataFrame(loo_rows)
    gene.to_csv(out/'subject_CRYZL2P_partial_r.csv',index=False)
    es.to_csv(out/'subject_CLIP_18_pathway_ES.csv',index=False)
    loo.to_csv(out/'subject_leave_one_out_group_partial_r.csv',index=False)
    pd.DataFrame(coverage).to_csv(out/'subject_parcel_coverage.csv',index=False)
    consistency=summarize_es(es,prior,'NSD_subject')
    consistency.to_csv(out/'subject_pathway_direction_summary.csv',index=False)
    primary=gene[gene.outcome=='unique_clip'].copy()
    loo_clip=loo[loo.outcome=='unique_clip']
    report={'n_subjects':8,
            'CRYZL2P_clip_positive_subjects':int((primary.partial_r>0).sum()),
            'CRYZL2P_clip_r_by_subject':dict(zip(primary.subject,primary.partial_r)),
            'CRYZL2P_clip_group7_range':list(map(float,[loo_clip.partial_r_group_of_remaining_7.min(),loo_clip.partial_r_group_of_remaining_7.max()])),
            'parcel_mean_matches_Stage4A_max_abs_diff':diffs,
            'pathway_direction_summary_path':str(out/'subject_pathway_direction_summary.csv'),
            'caution':'Same NSD study and same AHBA reference; descriptive stability, not an independent replication'}
    print('NSD subjects: CRYZL2P +CLIP in',report['CRYZL2P_clip_positive_subjects'],'of 8 participants',flush=True)
    return report


def _prepare_donor_cache(root,out,df,genes,G,sha,force=False):
    cache=out/'ahba_donor_expression_cache.npz'
    if cache.exists() and not force:
        print('Using previously generated donor-level AHBA cache:',cache,flush=True)
        with np.load(cache,allow_pickle=False) as dat:
            if str(dat['input_sha'].item())!=sha: raise RuntimeError('Donor cache belongs to a different Stage4A matrix')
            cg=[str(v) for v in dat['genes']]
            if cg!=genes: raise RuntimeError('Donor cache gene columns mismatch')
            donor_ids=[str(x) for x in dat['donors']]
            mats={k:dat['donor_'+k].astype(float) for k in donor_ids}
            counts=dat['counts'].astype(int)
        if counts.shape!=(100,len(donor_ids)): raise ValueError('Donor cache sample counts shape mismatch')
        return donor_ids,mats,counts,cache

    print('Regenerating AHBA donor-level matrices from existing abagen raw-data cache.',flush=True)
    import abagen
    from nilearn.datasets import fetch_atlas_schaefer_2018
    atlas=fetch_atlas_schaefer_2018(n_rois=200,yeo_networks=7,resolution_mm=2,
         data_dir=str(root/'atlases'/'nilearn'),verbose=0)
    info_path=root/'analysis'/'stage4a'/'schaefer_parcel_lookup.csv'
    if not info_path.exists(): raise FileNotFoundError(info_path)
    info=pd.read_csv(info_path)[['id','hemisphere','structure']]
    expr,counts=abagen.get_expression_data(
        str(atlas.maps),atlas_info=info,data_dir=str(root/'AHBA'/'abagen'),
        lr_mirror=None,missing=None,probe_selection='diff_stability',
        sample_norm='srs',gene_norm='srs',region_agg='donors',
        return_donors=True,return_counts=True,verbose=1,n_proc=1)
    if not isinstance(expr,dict): raise TypeError('Expected donor-keyed dict from abagen return_donors=True')
    by_key={str(k):v for k,v in expr.items()}
    donor_ids=sorted(by_key)
    if len(donor_ids)!=6: raise RuntimeError(f'Expected six AHBA donors; got {donor_ids}')
    c=counts.copy();c.index=pd.to_numeric(c.index,errors='raise').astype(int)
    c.columns=[str(v) for v in c.columns]
    c=c.reindex(index=df.id.to_numpy(dtype=int),columns=donor_ids)
    if c.isna().any().any(): raise ValueError('Donor sample counts are incomplete')
    cm=c.to_numpy(dtype=int)
    # A donor can have a tissue sample assigned to a parcel while a particular
    # gene's normalized expression remains NaN. Missing expression is NOT zero.
    # Inf is a data error, not missingness: fail explicitly in that case.
    arrays={}; qc_rows=[]; gi=genes.index(MAIN_GENE)
    for j,key in enumerate(donor_ids):
        x=by_key[key].copy()
        x.index=pd.to_numeric(x.index,errors='raise').astype(int)
        x=x.reindex(index=df.id.to_numpy(dtype=int),columns=genes)
        data=x.to_numpy(float)
        sampled=(cm[:,j]>0)
        if np.isinf(data[sampled]).any():
            raise ValueError(f'Donor {key} contains Inf among sampled parcels; investigate the abagen output')
        data[~sampled,:]=np.nan
        sampled_data=data[sampled]
        missing=np.isnan(sampled_data)
        candidate_ok=sampled & np.isfinite(data[:,gi])
        qc_rows.append({'donor':key,
             'n_parcels_with_tissue_samples':int(sampled.sum()),
             'n_parcels_no_tissue_samples':int((~sampled).sum()),
             'n_nonfinite_gene_cells_among_sampled_parcels':int(missing.sum()),
             'n_sampled_parcels_with_any_nan_gene':int(missing.any(axis=1).sum()),
             'n_genes_with_any_nan_in_sampled_parcels':int(missing.any(axis=0).sum()),
             'n_sampled_parcels_with_finite_CRYZL2P':int(candidate_ok.sum()),
             'n_genes_complete_across_sampled_parcels':int((~missing.any(axis=0)).sum())})
        if missing.any():
            print(f'QC: donor {key}: {missing.sum()} missing gene×parcel cells '
                  f'within {sampled.sum()} sampled parcels; keeping NaN (never zero).',flush=True)
        arrays[key]=data
    pd.DataFrame(qc_rows).to_csv(out/'donor_expression_missingness_QC.csv',index=False)
    combined=np.stack([arrays[k] for k in donor_ids],axis=0)
    finite=np.isfinite(combined)
    denom=finite.sum(axis=0)
    # Equal-weighted donor aggregation, ignoring genuinely missing observations.
    pooled=np.divide(np.where(finite,combined,0).sum(axis=0),denom,
                     out=np.full_like(G,np.nan,dtype=float),where=denom>0)
    absent=int((denom==0).sum())
    discrepancy=np.abs(pooled-G)
    mismatch=float(np.nanmax(discrepancy)) if absent<len(G)*len(genes) else np.inf
    bad=np.argwhere((~np.isfinite(pooled)) | (discrepancy>2e-4))
    detail={'donor_ids':donor_ids,'n_unrepresented_gene_parcel_cells':absent,
            'group_reaggregation_max_abs_diff':mismatch,
            'n_gene_parcel_discrepancies_gt_2e-4':int(len(bad)),
            'first_bad_examples':[{'parcel_id':int(df.id.iloc[i]),'gene':genes[j],
                         'group':float(G[i,j]),'reaggregated':float(pooled[i,j])}
                          for i,j in bad[:12]]}
    write_json(out/'donor_aggregation_QC.json',detail)
    print('Group expression vs reaggregated 6 donors: max absolute difference =',mismatch,flush=True)
    if bad.size:
        raise RuntimeError('Donor reaggregation does not reproduce Stage4A group expression. '
                           'See donor_aggregation_QC.json and donor_expression_missingness_QC.csv. '
                           'Do not interpret donor comparisons before diagnosing this mismatch.')
    # Full gene-level cache preserves original probe selection / normalization provenance.
    payload={'input_sha':np.asarray(sha),'genes':np.asarray(genes,dtype='U'),
             'donors':np.asarray(donor_ids,dtype='U'),'counts':cm.astype(np.int16)}
    payload.update({'donor_'+k:arrays[k].astype(np.float32) for k in donor_ids})
    tmp=cache.with_suffix('.npz.part')
    with open(tmp,'wb') as f: np.savez_compressed(f,**payload)
    os.replace(tmp,cache)
    return donor_ids,arrays,cm,cache


def run_donors(root,out,df,genes,G,X,prior,gsets,sha,force=False,min_parcels=25):
    donor_ids,mats,counts,cache=_prepare_donor_cache(root,out,df,genes,G,sha,force)
    gi=genes.index(MAIN_GENE)
    gene_rows=[];es_rows=[];cov=[]
    for j,donor in enumerate(donor_ids):
        mask=counts[:,j]>0
        n=int(mask.sum()); total=int(counts[:,j].sum())
        cov.append({'donor':donor,'n_parcels_with_samples':n,'n_tissue_samples':total})
        print(f'AHBA donor {donor}: {n} of 100 left parcels, {total} tissue samples',flush=True)
        if n<min_parcels or n <= X.shape[1]+10:
            for phenotype in OUTCOMES:
                gene_rows.append({'donor':donor,'outcome':phenotype,'gene':MAIN_GENE,
                     'n_parcels':n,'n_samples':total,'partial_r':np.nan,'status':'insufficient_parcels'})
            continue
        dg=mats[donor][mask]
        # Genome-wide descriptive ranks require a common set of observed parcels;
        # exclude genes that are missing at ANY of those parcels, rather than filling 0.
        gene_finite=np.isfinite(dg).all(axis=0)
        gene_variable=np.nanstd(dg,axis=0)>1e-12
        valid_gene=gene_finite & gene_variable
        # For the prespecified single gene, use all its own finite parcels,
        # even if an unrelated gene is missing elsewhere in the matrix.
        candidate_mask=(counts[:,j]>0) & np.isfinite(mats[donor][:,gi])
        candidate_n=int(candidate_mask.sum())
        for phenotype in OUTCOMES:
            rr=np.full(len(genes),np.nan)
            if valid_gene.any():
                yy=df[phenotype].to_numpy(float)[mask]
                rr[valid_gene]=partial_correlations(yy,dg[:,valid_gene],X[mask])
            rc=np.nan
            status='candidate_missing_or_insufficient_parcels'
            if candidate_n>=min_parcels and candidate_n>X.shape[1]+10:
                rc=float(partial_correlations(df[phenotype].to_numpy(float)[candidate_mask],
                         mats[donor][candidate_mask,gi,None],X[candidate_mask])[0])
                status='ok' if np.isfinite(rc) else 'nonvariable_candidate'
            gene_rows.append({'donor':donor,'outcome':phenotype,'gene':MAIN_GENE,
                      'n_parcels':candidate_n,'n_sampled_parcels':n,
                      'n_samples':total,'partial_r':rc,'status':status})
            if phenotype=='unique_clip':
                keep=np.flatnonzero(np.isfinite(rr))
                idx={int(k):i for i,k in enumerate(keep)}
                es={}
                for key,mem in gsets.items():
                    selected=np.asarray([idx[int(z)] for z in mem if int(z) in idx],dtype=int)
                    es[key]=weighted_gsea_es(rr[keep],selected)
                add_es_rows(es_rows,'AHBA_donor',donor,es,prior,n,
                             {'n_genes_available':int(len(keep)),'n_samples':total})
    # Leave-one-donor-out pooled expression: all left regions are re-aggregated
    # from the OTHER five donors, without substituting zero for unobserved tissue.
    lod_rows=[]
    for excluded in donor_ids:
        others=[k for k in donor_ids if k!=excluded]
        with np.errstate(invalid='ignore'):
            remaining=np.nanmean(np.stack([mats[k][:,gi] for k in others],axis=0),axis=0)
        valid=np.isfinite(remaining)
        n=int(valid.sum())
        for phenotype in OUTCOMES:
            yy=df[phenotype].to_numpy(float)
            rc=(float(partial_correlations(yy[valid],remaining[valid,None],X[valid])[0])
                if n > X.shape[1]+10 else np.nan)
            lod_rows.append({'excluded_donor':excluded,'outcome':phenotype,
                             'gene':MAIN_GENE,'n_parcels':n,
                             'partial_r_remaining_5_donors':rc})
    pd.DataFrame(lod_rows).to_csv(out/'donor_leave_one_out_group_partial_r.csv',index=False)
    genes_df=pd.DataFrame(gene_rows)
    genes_df.to_csv(out/'donor_CRYZL2P_partial_r.csv',index=False)
    pd.DataFrame(cov).to_csv(out/'donor_sample_coverage.csv',index=False)
    es_df=pd.DataFrame(es_rows)
    es_df.to_csv(out/'donor_CLIP_18_pathway_ES.csv',index=False)
    consistency=summarize_es(es_df,prior,'AHBA_donor') if len(es_df) else pd.DataFrame()
    consistency.to_csv(out/'donor_pathway_direction_summary.csv',index=False)
    primary=genes_df[(genes_df.outcome=='unique_clip') & (genes_df.status=='ok')]
    rvals=primary.partial_r.to_numpy(float)
    lod_clip=pd.DataFrame(lod_rows);lod_clip=lod_clip[lod_clip.outcome=='unique_clip']
    summary={'CRYZL2P_clip_group5_range':list(map(float,[lod_clip.partial_r_remaining_5_donors.min(),lod_clip.partial_r_remaining_5_donors.max()])),
             'n_donors_available':len(donor_ids),'n_donors_eligible':int(len(primary)),
             'donor_ids':donor_ids,
             'CRYZL2P_clip_positive_donors':int((rvals>0).sum()),
             'CRYZL2P_clip_partial_r_per_donor':dict(zip(primary.donor,primary.partial_r)),
             'donor_parcel_coverage':cov,
             'min_eligible_parcels':min_parcels,
             'donor_cache':str(cache),
              'donor_missingness_qc':str(out/'donor_expression_missingness_QC.csv'),
              'donor_aggregation_qc':str(out/'donor_aggregation_QC.json'),
             'caution':'AHBA donor-specific correlations have unequal spatial masks and use common probe selection; descriptive evidence, not six independent replication cohorts'}
    print('AHBA donors: CRYZL2P +CLIP in',summary['CRYZL2P_clip_positive_donors'],
          'of',summary['n_donors_eligible'],'eligible donors',flush=True)
    return summary


def self_test():
    rng=np.random.default_rng(20261103)
    n=90;ng=1000
    X=np.column_stack([np.ones(n),rng.normal(size=(n,5))])
    gene=rng.normal(size=(n,ng)); y=.4*gene[:,3]+rng.normal(size=n)
    r=partial_correlations(y,gene,X)
    assert r.shape==(ng,) and r[3]>0.2
    # Independence of intercept after nuisance residualization
    y2=y+10*X[:,0]+3*X[:,1]
    r2=partial_correlations(y2,gene,X)
    assert np.max(np.abs(r-r2))<1e-9
    for m in [np.arange(10),np.arange(100,200),np.arange(700,850)]:
        es=weighted_gsea_es(r,m)
        assert -1-1e-12<=es<=1+1e-12
    # A set concentrated at the top must be positive.
    scores=np.arange(ng,0,-1,dtype=float)
    assert weighted_gsea_es(scores,np.arange(20))>0.99
    print('SELF-TEST PASS: residual partial-r, nuisance invariance, GSEA signed ES',flush=True)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root',type=Path,default=Path('.'))
    ap.add_argument('--mode',choices=('subjects','donors','all'),default='all')
    ap.add_argument('--min-donor-parcels',type=int,default=25)
    ap.add_argument('--force-donors',action='store_true',help='Recompute donor abagen matrices, not recommended if cache valid')
    ap.add_argument('--self-test',action='store_true')
    args=ap.parse_args()
    if args.self_test: self_test();return
    root=args.root.resolve()
    out=root/'analysis'/'stage4h_reliability'
    out.mkdir(parents=True,exist_ok=True)
    df,genes,G,X,sha=load_base(root)
    prior,gsets=load_paths(root,genes)
    print(f'Stage4H: {len(df)} parcels, {len(genes)} genes, {len(prior)} fixed CLIP pathways',flush=True)
    # Validate the group association and ES against frozen earlier outputs.
    yy=df.unique_clip.to_numpy(float)
    r=partial_correlations(yy,G,X)
    observed_r=float(r[genes.index(MAIN_GENE)])
    if abs(observed_r-0.4709243756465964)>2e-5:
        raise RuntimeError(f'CRYZL2P group association changed: r={observed_r}; '
                           'check original Stage4C covariates/data before continuing')
    old=prior.set_index('gene_set').observed_ES_weighted_p1
    observed={k:weighted_gsea_es(r,v) for k,v in gsets.items()}
    max_es_diff=max(abs(observed[k]-float(old[k])) for k in gsets)
    if max_es_diff>1e-5:
        raise RuntimeError('GSEA computation differs from frozen Stage4G; stop and inspect inputs')
    report={'status':'COMPLETE_DESCRIPTIVE_RELIABILITY','created_utc':datetime.now(timezone.utc).isoformat(),
            'version':VERSION,'python_runtime':'3.11 recommended',
            'input_sha256':sha,'n_parcels':len(df),'n_genes':len(genes),
            'fixed_candidate':MAIN_GENE,'fixed_pathway_count':len(prior),
            'group_CLIP_CRYZL2P_partial_r':observed_r,
            'group_GSEA_ES_reproduced_max_abs_difference':max_es_diff,
            'nuisances':['Yeo7 network labels','MNI XYZ'],
            'no_independent_visual_hierarchy':True,
            'no_new_statistical_significance_tests':True,
            'missing_data_rule':'Donor NaNs retained; per-gene complete-case only, zero never used for missingness',
            'limitations':['Subject effects use a shared AHBA reference, not independent transcriptomic samples',
                           'Donor effects reuse the same NSD group functional phenotype',
                           'AHBA donor spatial coverage varies and can induce selection effects',
                           '18 pathways previously selected from full GSEA; consistency is descriptive only',
                           'This cannot reverse negative spatial-BH results, demonstrate replication, or prove causality']}
    previous_path=out/'stage4h_report.json'
    if previous_path.exists():
        old=json.loads(previous_path.read_text(encoding='utf-8'))
        if old.get('input_sha256') == sha and old.get('version') in ('4h-1.0',VERSION):
            for section in ('subjects','donors'):
                if section in old: report[section]=old[section]
    if args.mode in ('subjects','all'):
        report['subjects']=run_subjects(root,out,df,genes,G,X,prior,gsets)
        write_json(out/'stage4h_report.json',report)
    if args.mode in ('donors','all'):
        report['donors']=run_donors(root,out,df,genes,G,X,prior,gsets,sha,
                                   args.force_donors,args.min_donor_parcels)
        write_json(out/'stage4h_report.json',report)
    report['status']='COMPLETE_DESCRIPTIVE_RELIABILITY' if ('subjects' in report and 'donors' in report) else 'PARTIAL_DESCRIPTIVE_RELIABILITY'
    write_json(out/'stage4h_report.json',report)
    print('DONE: '+str(out/'stage4h_report.json'),flush=True)


if __name__=='__main__':
    main()
