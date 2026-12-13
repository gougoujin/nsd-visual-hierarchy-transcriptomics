#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Stage 4G: spatial-spin NULL FOR GSEA ENRICHMENT SCORES, not mean GO expression.

Run in Windows PowerShell already at PS ./results>:
  & .\\.venv_ahba\\Scripts\\python.exe .\\NSD_stage4g_spatial_gsea.py --root . --self-test
  & .\\.venv_ahba\\Scripts\\python.exe .\\NSD_stage4g_spatial_gsea.py --root . --smoke
  & .\\.venv_ahba\\Scripts\\python.exe .\\NSD_stage4g_spatial_gsea.py --root . --n-spins 10000

Requires numpy, pandas, scipy, numba. Pin numba==0.57.1 for the established
Python 3.11 / NumPy 1.23.5 environment.

What this does:
  - reconstructs the SAME residualized partial-correlation gene ranking used
    in Stage4D / Stage4F;
  - evaluates the classic weighted-running-sum GSEA enrichment score (p=1);
  - for each PRECOMPUTED left hemisphere sphere spin, residualizes the rotated
    phenotype against the SAME nuisance covariates, rebuilds the entire gene
    ranking, and recomputes GSEA ES for ALL 2427 Stage4F-tested GO gene sets;
  - derives two-sided spatial empirical p, outcome-wise BH and all-three BH;
  - joins the earlier conventional GSEA as a side-by-side comparison;
  - preserves ALL previous results and checkpoints each batch for resume.

CAUTION: An exploratory, post-hoc sensitivity analysis. Brain parcel spins are
an approximate spatial null. This is NOT a replication sample or biological
proof. Never restrict multiplicity to the 18 previously significant pathways.
No independent canonical visual hierarchy covariate is included.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault('OPENBLAS_NUM_THREADS', '4')
import numpy as np
import pandas as pd

try:
    from numba import njit
except ImportError as exc:
    raise SystemExit("Missing numba. Run: & .\\.venv_ahba\\Scripts\\python.exe -m pip install 'numba==0.57.1'") from exc

VERSION = '4g-1.0'
OUTCOMES = ('unique_clip','unique_middle','full')
FEATURES = ('full','unique_low','unique_early','unique_middle','unique_clip')
META = {'id','name','hemisphere','structure','network',*FEATURES,
        *['n_'+f for f in FEATURES]}
GMT_NAMES = ('GO_Biological_Process_2025', 'GO_Cellular_Component_2025')


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for piece in iter(lambda: f.read(1 << 20), b''):
            h.update(piece)
    return h.hexdigest()


def save_json_atomic(path: Path, data: dict):
    tmp = path.with_suffix(path.suffix + '.part')
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    os.replace(tmp, path)


def bh(p):
    p = np.asarray(p, float)
    if not np.isfinite(p).all() or (p < 0).any() or (p > 1).any():
        raise ValueError('Invalid p for BH')
    idx = np.argsort(p, kind='mergesort')
    sortedq = p[idx] * p.size / (np.arange(p.size) + 1)
    sortedq = np.minimum.accumulate(sortedq[::-1])[::-1]
    q = np.empty(p.size)
    q[idx] = np.clip(sortedq, 0, 1)
    return q.reshape(p.shape)


@njit(cache=False)
def es_all_weighted(scores: np.ndarray, offsets: np.ndarray, members: np.ndarray):
    """Weighted GSEA ES on descending signed scores; O(k log k) per gene set.
    At each hit inspect both the pre-hit (after misses) and post-hit walk.
    The larger-magnitude extremum gives the signed ES; p=1 weights=abs(score).
    """
    n = len(scores)
    order = np.argsort(-scores)
    inverse = np.empty(n, np.int32)
    ranked_abs = np.empty(n, np.float64)
    for i in range(n):
        inverse[order[i]] = i
        ranked_abs[i] = abs(scores[order[i]])
    out = np.empty(len(offsets)-1, np.float64)
    for t in range(len(out)):
        a = offsets[t]; b = offsets[t+1]
        k = b-a
        if k == 0 or k >= n:
            out[t] = np.nan
            continue
        hits = np.empty(k, np.int32)
        for j in range(k):
            hits[j] = inverse[members[a+j]]
        hits.sort()
        sumhit = 0.0
        for j in range(k):
            sumhit += ranked_abs[hits[j]]
        if sumhit <= 1e-30:
            out[t] = 0.0
            continue
        missstep = 1.0 / (n-k)
        walk = 0.0
        hi = 0.0; lo = 0.0
        prev = -1
        for j in range(k):
            p = hits[j]
            walk -= (p-prev-1) * missstep
            if walk < lo: lo = walk
            if walk > hi: hi = walk
            walk += ranked_abs[p] / sumhit
            if walk > hi: hi = walk
            if walk < lo: lo = walk
            prev = p
        walk -= (n-prev-1) * missstep
        if walk < lo: lo = walk
        if walk > hi: hi = walk
        out[t] = hi if hi >= -lo else lo
    return out


def es_bruteforce(scores, members):
    """Independent slow reference for the exact running-sum definition."""
    order = np.argsort(-scores)
    is_hit = np.isin(order, list(members))
    w = np.abs(scores[order])
    k = int(is_hit.sum())
    walk = np.cumsum(np.where(is_hit, w/np.sum(w[is_hit]), -1/(len(scores)-k)))
    ma = max(0.0, float(walk.max())); mi = min(0.0, float(walk.min()))
    return ma if ma >= -mi else mi


def self_test():
    rng = np.random.default_rng(112)
    for n in (80, 300, 1000):
        scores = rng.normal(size=n)
        sets = []
        for _ in range(24):
            k = int(rng.integers(6, n//3))
            sets.append(np.sort(rng.choice(n, k, replace=False)).astype(np.int32))
        offsets = np.array([0]+list(np.cumsum([len(x) for x in sets])), dtype=np.int32)
        members = np.concatenate(sets)
        observed = es_all_weighted(scores, offsets, members)
        expected = np.array([es_bruteforce(scores,s) for s in sets])
        error = float(np.max(np.abs(observed-expected)))
        print(f'  ES reference n={n}: max absolute error {error:.3g}', flush=True)
        if error > 1e-10:
            raise AssertionError('Weighted GSEA ES does not match brute force')
    print('SELF-TEST PASS: exact weighted running-sum implementation', flush=True)


def load_base(root):
    path = root/'analysis'/'stage4a'/'aligned_left_function_and_genes.csv'
    df = pd.read_csv(path).sort_values('id').reset_index(drop=True)
    if len(df) != 100 or not df.hemisphere.eq('L').all() or df.id.duplicated().any():
        raise ValueError('Stage4A requires 100 unique left parcels')
    genes = [str(c) for c in df.columns if c not in META]
    G = df[genes].to_numpy(np.float64)
    Y = df[list(OUTCOMES)].to_numpy(np.float64)
    if len(genes)!=15633 or not np.isfinite(G).all() or not np.isfinite(Y).all():
        raise ValueError('Stage4A size or nonfinite values differ from Stage4D')
    return path, df, genes, G, Y


def build_covariates(root, df):
    posfile = root/'analysis'/'stage4c'/'parcel_visual_phenotypes_and_coordinates.csv'
    p = pd.read_csv(posfile).set_index('id').reindex(df.id.to_numpy())
    xyz = p[['mni_x','mni_y','mni_z']].to_numpy(np.float64)
    if not np.isfinite(xyz).all(): raise ValueError('Missing Stage4C MNI coords')
    dum = pd.get_dummies(df.network, prefix='network',drop_first=True,dtype=float)
    xyz = (xyz-xyz.mean(axis=0))/np.maximum(xyz.std(axis=0),1e-12)
    cov = np.column_stack([np.ones(100), dum.to_numpy(float), xyz])
    if np.linalg.matrix_rank(cov)!=cov.shape[1]: raise ValueError('Covariates are not full rank')
    return np.linalg.qr(cov, mode='reduced')[0], posfile


def parse_gmt(path):
    result = {}
    with path.open(encoding='utf-8-sig') as f:
        for line in f:
            fields = line.rstrip('\r\n').split('\t')
            if len(fields) < 4: continue
            term = fields[0].strip()
            gs = {g.split(',',1)[0].strip().upper() for g in fields[2:] if g.strip()}
            if len(gs)>=3 and term:
                result[term] = gs
    if len(result)<200: raise ValueError('GO GMT too small; check file '+str(path))
    return result


def load_sets(root, genes, minsize=15,maxsize=500):
    base = root/'analysis'/'stage4f_pathways_modules'/'gmt'
    idx = {g:i for i,g in enumerate(genes)}
    names=[]; lists=[]; prov={}
    for library,tag in zip(GMT_NAMES,('BP','CC')):
        path=base/(library+'.gmt')
        if not path.is_file(): raise FileNotFoundError('Missing Stage4F cached GO GMT: '+str(path))
        groups=parse_gmt(path)
        prov[library]={'path':str(path),'sha256':sha256(path),'raw_terms':len(groups)}
        for term, members in groups.items():
            here=sorted(g for g in members if g in idx)
            if minsize<=len(here)<=maxsize:
                names.append(tag+'__'+term)
                lists.append(np.array([idx[g] for g in here],dtype=np.int32))
    if len(names)!=len(set(names)): raise ValueError('Duplicate GO terms across libraries')
    ptr=np.zeros(len(names)+1,dtype=np.int32)
    ptr[1:]=np.cumsum([len(p) for p in lists],dtype=np.int32)
    member=np.concatenate(lists).astype(np.int32)
    return names,ptr,member,prov


def load_stage4d(root, input_sha):
    d=root/'analysis'/'stage4d_spin_fdr'
    reportfile=d/'stage4d_report.json'
    report=json.loads(reportfile.read_text(encoding='utf-8'))
    if report['input_sha256']!=input_sha: raise ValueError('Input data differs from Stage4D data')
    if report.get('spin',{}).get('n_permutations')!=10000:
        raise ValueError('Expected the previously completed Stage4D 10000-spin run')
    cache = sorted(d.glob('spin_indices_n10000_seed20261103_geom*.npy'))
    if len(cache)!=1: raise ValueError(f'Expected one 10000-spin cache, got {len(cache)}')
    return cache[0],reportfile


def load_prior_gsea(root, names, outcome):
    p=root/'analysis'/'stage4f_pathways_modules'/f'gsea_{outcome}_EXPLORATORY.csv'
    old=pd.read_csv(p)
    if 'Term' not in old.columns or 'ES' not in old.columns:
        raise ValueError('Stage4F GSEA CSV missing Term or ES: '+str(p))
    if old.Term.duplicated().any(): raise ValueError('Duplicate GSEA terms in Stage4F')
    old=old.set_index('Term').reindex(names)
    if old['ES'].isna().any():
        missing=np.array(names)[old['ES'].isna().to_numpy()]
        raise ValueError('GO universe differs from Stage4F; first missing: '+str(missing[:5]))
    if len(old)!=len(names): raise ValueError('Stage4F GSEA does not cover the entire GO family')
    return old


def checkpoint_save(path, fingerprint, count_done, greater, sumabs, null_higher):
    tmp=path.with_suffix('.npz.part')
    with tmp.open('wb') as f:
        np.savez_compressed(f, fingerprint=np.array(fingerprint), n_done=np.array(count_done),
                            greater=greater, sumabs=sumabs, null_higher=null_higher)
    os.replace(tmp,path)


def checkpoint_load(path,fingerprint,shape):
    if not path.exists():
        return 0, np.zeros(shape,np.int64), np.zeros(shape,float), np.zeros(shape,np.int64)
    with np.load(path,allow_pickle=False) as x:
        if str(x['fingerprint'].item())!=fingerprint:
            raise RuntimeError('Checkpoint belongs to different settings/data; use --reset only if intentionally restarting')
        done=int(x['n_done'])
        greater=x['greater']; sums=x['sumabs']; higher=x['null_higher']
    if greater.shape!=shape or sums.shape!=shape or higher.shape!=shape:
        raise ValueError('Checkpoint array sizes incorrect')
    print(f'Resuming saved Stage4G state: {done} rotations completed',flush=True)
    return done,greater,sums,higher


def full_pipeline(args):
    root=Path(args.root).resolve()
    out=root/'analysis'/('stage4g_smoke' if args.smoke else 'stage4g_spatial_gsea')
    out.mkdir(parents=True,exist_ok=True)
    src,df,genes,G,Y=load_base(root)
    src_hash=sha256(src)
    Q,coordfile=build_covariates(root,df)
    cache,stage4dreport=load_stage4d(root,src_hash)
    names,ptr,members,prov=load_sets(root,genes)
    report4f=root/'analysis'/'stage4f_pathways_modules'/'stage4f_report.json'
    meta4f=json.loads(report4f.read_text(encoding='utf-8'))
    if meta4f['source_sha256']!=src_hash:
        raise ValueError('Stage4F input matrix differs from current matrix')
    wanted=int(meta4f['pathways']['go_sets_after_filter'])
    if wanted!=len(names):
        raise ValueError(f'Expected {wanted} Stage4F GO sets; rebuilt {len(names)}')
    if args.smoke:
        use=min(25,len(names))
        names=names[:use]
        members=members[:ptr[use]]
        ptr=ptr[:use+1]
    print(f'Stage4G | 100 left parcels | {len(genes)} genes | {len(names)} GO terms | {len(OUTCOMES)} phenotypes',flush=True)
    if args.smoke: print('SMOKE mode: first 25 GO sets and 30 cached spins; NOT SCIENTIFIC RESULTS',flush=True)
    # Completely match Stage4D partial correlation model.
    Gr=G-Q@(Q.T@G)
    Yr=Y-Q@(Q.T@Y)
    gnorm=np.linalg.norm(Gr,axis=0)
    ynorm=np.linalg.norm(Yr,axis=0)
    if np.any(gnorm<1e-10) or np.any(ynorm<1e-10):
        raise ValueError('Degenerate residuals')
    Gn=np.asarray(Gr/gnorm,dtype=np.float32,order='F')
    Yn=Yr/ynorm
    observed_scores=(Gr/gnorm).T@Yn
    # Verify observed gene ranking matches previous Stage4D within floating tolerance.
    priorgene=pd.read_csv(root/'analysis'/'stage4d_spin_fdr'/'all_gene_spin_fdr.csv')
    mismatch=[]
    for j,target in enumerate(OUTCOMES):
        ref=priorgene[priorgene.outcome.eq(target)].set_index('gene').reindex(genes)
        if ref['partial_r_network_xyz'].isna().any():
            raise ValueError('Missing gene ranking in Stage4D for '+target)
        diff=float(np.max(np.abs(ref['partial_r_network_xyz'].to_numpy(float)-observed_scores[:,j])))
        mismatch.append(diff)
        if diff>1e-5: raise ValueError(f'Stage4D gene ranking mismatch for {target}: {diff}')
    print('Stage4D gene-wise partial-r replication max errors:',[round(x,10) for x in mismatch],flush=True)
    # Compile Numba and validate numeric ES core once. No synthetic data in formal results.
    testscore=np.linspace(1,-1,100,dtype=np.float64)
    testptr=np.array([0,5],np.int32)
    testm=np.array([0,10,30,49,90],np.int32)
    testdiff=abs(es_all_weighted(testscore,testptr,testm)[0]-es_bruteforce(testscore,testm))
    if testdiff>1e-10: raise RuntimeError('ES kernel self-check failed')
    previous=[load_prior_gsea(root,names,t) for t in OUTCOMES]
    observed=np.column_stack([es_all_weighted(observed_scores[:,j],ptr,members)
                              for j in range(len(OUTCOMES))])
    discrepancy=[]
    for j,outcome in enumerate(OUTCOMES):
        old=np.asarray(previous[j]['ES'],float)
        d=np.max(np.abs(observed[:,j]-old))
        discrepancy.append(float(d))
        print(f'  {outcome}: max |Stage4G weighted ES - Stage4F GSEApy ES| = {d:.5g}',flush=True)
        if d>0.02:
            raise RuntimeError('Observed ES differs strongly from original Stage4F GSEApy; do not compare methods without reconciliation')
    spins=np.load(cache,mmap_mode='r',allow_pickle=False)
    n=args.n_spins
    if args.smoke: n=30
    if n>len(spins): raise ValueError('Requested spins exceed Stage4D cache')
    # same evenly distributed selection strategy as Stage4F.
    inds=np.linspace(0,len(spins)-1,num=n,dtype=int)
    if not np.all(np.sort(spins[inds],axis=1)==np.arange(100)):
        raise ValueError('Corrupt cached spins')
    meta={'version':VERSION,'source_sha':src_hash,'coords_sha':sha256(coordfile),
          'stage4d_report_sha':sha256(stage4dreport),'spin_cache_sha':sha256(cache),
          'go_sources_sha':{k:v['sha256'] for k,v in prov.items()},
          'n_spins':n,'smoke':args.smoke,'terms':len(names),'outcomes':OUTCOMES}
    fingerprint=hashlib.sha256(json.dumps(meta,sort_keys=True).encode()).hexdigest()
    chk=out/'stage4g_checkpoint.npz'
    if args.reset and chk.exists(): chk.unlink()
    finished,counts,sumabs,null_higher=checkpoint_load(chk,fingerprint,observed.shape)
    if finished<0 or finished>n: raise ValueError('Invalid checkpoint progress count')
    # Do NOT save every permutation score; only the sufficient statistics per term.
    for start in range(finished,n,args.batch):
        end=min(start+args.batch,n)
        ix=np.asarray(spins[inds[start:end]], dtype=np.int64)
        # Stage4D exact residual-spin-reproject null, preserving fixed gene map.
        sp=Yr[ix].transpose(1,2,0).reshape(100,-1)
        sp-=Q@(Q.T@sp)
        norms=np.linalg.norm(sp,axis=0)
        if np.any(norms<1e-12): raise ValueError('Degenerate spun residual')
        sp=np.asarray(sp/norms,dtype=np.float32,order='F')
        scores=Gn.T@sp
        # maps columns ordered [clip spin0, clip spin1, ... middle spin0 ...]
        for j in range(len(OUTCOMES)):
            for k in range(end-start):
                e=es_all_weighted(np.asarray(scores[:,j*(end-start)+k],np.float64),ptr,members)
                counts[:,j] += (np.abs(e)>=np.abs(observed[:,j])-1e-10)
                null_higher[:,j] += (e>=observed[:,j]-1e-10)
                sumabs[:,j] += np.abs(e)
        checkpoint_save(chk,fingerprint,end,counts,sumabs,null_higher)
        print(f'  spatial GSEA spins: {end}/{n}; checkpoint saved',flush=True)
    p=(counts+1.)/(n+1.)
    q=np.column_stack([bh(p[:,j]) for j in range(len(OUTCOMES))])
    qjoint=bh(p.reshape(-1)).reshape(p.shape)
    meanabs=sumabs/n
    proxy=observed/np.maximum(meanabs,1e-12)
    rows=[]
    for j,target in enumerate(OUTCOMES):
        old=previous[j]
        rows.append(pd.DataFrame({
            'outcome':target,'gene_set':names,'n_ahba_genes':np.diff(ptr),
            'observed_ES_weighted_p1':observed[:,j],
            'mean_null_abs_ES_spatial':meanabs[:,j],
            'ES_over_null_mean_abs_NOT_GSEA_NES':proxy[:,j],
            'p_spatial_ES_two_sided':p[:,j],
            'q_spatial_ES_BH_within_outcome':q[:,j],
            'q_spatial_ES_BH_global3':qjoint[:,j],
            'previous_GSEApy_ES':np.asarray(old['ES'],float),
            'previous_GSEApy_NES':pd.to_numeric(old['NES'],errors='coerce').to_numpy(float),
            'previous_GSEApy_FDR_q_EXPLORATORY':pd.to_numeric(old['FDR q-val'],errors='coerce').to_numpy(float),
        }))
    allres=pd.concat(rows,ignore_index=True)
    allres.sort_values(['outcome','p_spatial_ES_two_sided','gene_set'],inplace=True)
    allres.to_csv(out/'all_GO_spatial_GSEA.csv',index=False)
    hits=allres[allres.q_spatial_ES_BH_within_outcome<0.05]
    hits.to_csv(out/'GO_spatial_GSEA_BH05_hits.csv',index=False)
    selected=allres[(allres.outcome=='unique_clip') &
                    (allres.previous_GSEApy_FDR_q_EXPLORATORY<0.05)]
    selected.sort_values('previous_GSEApy_FDR_q_EXPLORATORY').to_csv(
        out/'previous_CLIP_18_pathways_spatial_comparison.csv',index=False)
    top=allres.groupby('outcome',group_keys=False).head(20)
    top.to_csv(out/'top20_each_outcome_spatial_GSEA.csv',index=False)
    summary=[]
    for target in OUTCOMES:
        tab=allres[allres.outcome==target]
        summary.append({'outcome':target,'pathways_tested':len(tab),
             'previous_gene_label_FDR_hits':int((tab.previous_GSEApy_FDR_q_EXPLORATORY<0.05).sum()),
             'spatial_GSEA_BH_hits_within_outcome':int((tab.q_spatial_ES_BH_within_outcome<0.05).sum()),
             'spatial_GSEA_BH_hits_global3':int((tab.q_spatial_ES_BH_global3<0.05).sum()),
             'best_spatial_gene_set':str(tab.iloc[0]['gene_set']),
             'best_spatial_p':float(tab.iloc[0]['p_spatial_ES_two_sided']),
             'best_spatial_q':float(tab.iloc[0]['q_spatial_ES_BH_within_outcome'])})
    report={'status':'SMOKE_NOT_FOR_SCIENCE' if args.smoke else 'COMPLETE_POSTHOC_SPATIAL_GSEA',
            'created_utc':datetime.now(timezone.utc).isoformat(), 'version':VERSION,
            'python':sys.version.split()[0], 'n_parcels':100,'n_genes':len(genes),
            'gene_set_families':len(names), 'outcomes':list(OUTCOMES),
            'input_stage4a':str(src),'input_sha256':src_hash,
            'GO_GMT_sources':prov,'Stage4D_spins_cache':str(cache),
            'Stage4D_gene_rank_max_abs_differences':mismatch,
            'observed_ES_max_abs_differences_vs_Stage4F_GSEApy':discrepancy,
            'spin':{'n_spins':n,'n_spin_cache':len(spins),'spin_indices_selection':'evenly distributed fixed indices',
                    'method':'spherical left-cortex parcel spin (Stage4D), rotate phenotype residual then reproject nuisance',
                    'empirical_p_min':1/(n+1)},
            'statistic':'absolute signed weighted GSEA running-sum ES, p=1; two-sided spatial tail',
            'multiplicity':'BH within ALL GO BP+CC terms per outcome; also global across all 3 phenotypes',
            'summary':summary, 'prior_clip_pathways_checked':len(selected),
            'cautions':['Post-hoc sensitivity analysis; no selection of null family based on earlier positive hits.',
                        'Spatial GSEA p is not equivalent to GSEApy gene-label FDR or classical NES.',
                        'Left-only spherical centroid spins preserve spatial topology approximately, not exactly.',
                        'No independent validated classical visual hierarchy covariate.',
                        'No AHBA donor-wise replication, no gene-specificity proof or causal inference.',
                        'Gene sets can overlap; BH q-values should be interpreted as exploratory under dependent tests.',
                        'Monte Carlo p-values are limited to 1/(n_spins+1).'],
            'output_folder':str(out)}
    save_json_atomic(out/'stage4g_report.json',report)
    print('\nDONE ->',out,flush=True)
    for s in summary:
        print(s['outcome'],': prior-GSEA hits',s['previous_gene_label_FDR_hits'],
              '; spatial-GSEA BH hits',s['spatial_GSEA_BH_hits_within_outcome'],flush=True)
    print('Please upload: stage4g_report.json, previous_CLIP_18_pathways_spatial_comparison.csv, GO_spatial_GSEA_BH05_hits.csv',flush=True)


def main():
    ap=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument('--root',default='.')
    ap.add_argument('--n-spins',type=int,default=10000)
    ap.add_argument('--batch',type=int,default=50)
    ap.add_argument('--smoke',action='store_true')
    ap.add_argument('--self-test',action='store_true')
    ap.add_argument('--reset',action='store_true',help='DANGER: discard Stage4G checkpoint to recompute from spin 0')
    args=ap.parse_args()
    if args.self_test: self_test();return
    if args.n_spins<1000 and not args.smoke: ap.error('Full analysis needs at least 1000 spins')
    if not 1<=args.batch<=200: ap.error('batch must be 1..200')
    full_pipeline(args)

if __name__=='__main__':
    main()
