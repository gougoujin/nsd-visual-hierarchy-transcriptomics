#!/usr/bin/env python3
"""Fixed cortical-cell-class-restricted marker analysis using existing WHB cache.
Not anatomically restricted nuclei. Reuses Stage4D spins and Stage4G ES kernel.
Run from the original NSD folder with existing Stage4J and Stage4G scripts.
"""
import argparse, json, os, sys
from pathlib import Path

# Match the established NSD/AHBA Python 3.11 environment.
if sys.version_info[:2] != (3, 11):
    raise SystemExit(
        'Wrong Python interpreter: this script must run in ./results (Python 3.11).\n'
        'From PS ./results> run: & .\\.venv_ahba\\Scripts\\python.exe .\\NSD_stage4l_cortical_celltypes.py --root .'
    )

os.environ.setdefault('OPENBLAS_NUM_THREADS','4')
import numpy as np
import pandas as pd
from NSD_stage4g_spatial_gsea import load_base, build_covariates, load_stage4d, sha256, es_all_weighted, bh, es_bruteforce
from NSD_stage4j_allen_celltypes import verify_nsd, load_whole_gene_rank, load_original_go_sets, descrip_es
# Fixed class set chosen from original Table 6 / WHB taxonomy before computing scores.
# Shared non-neuronal and interneuron classes may include noncortical nuclei.
CLASSES=('Deep-layer near-projecting','Deep-layer corticothalamic and 6b','Upper-layer intratelencephalic','Deep-layer intratelencephalic','MGE interneuron','LAMP5-LHX6 and Chandelier','CGE interneuron','Microglia','Vascular','Fibroblast','Oligodendrocyte precursor','Committed oligodendrocyte precursor','Oligodendrocyte','Astrocyte')

def main():
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('--root',default='.'); args=ap.parse_args(); root=Path(args.root).resolve()
    out=root/'analysis'/'stage4l_cortical_celltypes'; out.mkdir(parents=True,exist_ok=True)
    ahba, prior, src_sha=verify_nsd(root)
    src,df,genes,G,Y=load_base(root); assert src_sha==sha256(src)
    Q,coord=build_covariates(root,df); spinpath,dreport=load_stage4d(root,src_sha)
    cache=root/'analysis'/'stage4j_allen_celltypes'/'WHB_supercluster_expression.npz'
    if not cache.is_file(): raise FileNotFoundError(cache)
    with np.load(cache,allow_pickle=False) as z:
        ids=z['super_ids'].astype(str); names=z['super_names'].astype(str); refgenes=z['genes'].astype(str); expr=z['mean_log2cpm1'].astype(float); gt=z['gt0_rate'].astype(float); cells=z['n_cells'].astype(int)
    if len(ids)!=31 or len(set(names))!=31 or len(set(refgenes))!=len(refgenes) or not np.isfinite(expr).all() or expr.shape!=(31,len(refgenes)): raise ValueError('Unexpected Stage4J reference cache')
    lookup={n.casefold():i for i,n in enumerate(names)}
    missing=[n for n in CLASSES if n.casefold() not in lookup]
    if missing: raise ValueError('Missing fixed taxonomy labels: '+str(missing)+'; actual labels: '+str(names.tolist()))
    keep=np.array([lookup[n.casefold()] for n in CLASSES]); gidx={g.upper():i for i,g in enumerate(genes)}
    if len(gidx)!=len(genes): raise ValueError('Ambiguous AHBA case-insensitive symbols')
    refpos=np.array([i for i,g in enumerate(refgenes) if g.upper() in gidx]); shared=refgenes[refpos]; idx=np.array([gidx[g.upper()] for g in shared]); assert len(shared)==14956
    prior_r=load_whole_gene_rank(root,genes); y=df['unique_clip'].to_numpy(float); yr=y-Q@(Q.T@y); Gr=G[:,idx]-Q@(Q.T@G[:,idx]); norms=np.linalg.norm(Gr,axis=0)
    if np.any(norms<1e-10) or np.linalg.norm(yr)<1e-10: raise ValueError('Degenerate residuals')
    Gn=Gr/norms; obs_r=Gn.T@(yr/np.linalg.norm(yr)); error=float(np.max(np.abs(obs_r-prior_r[idx])))
    if error>1e-5: raise ValueError('Stage4D observed rank mismatch: '+str(error))
    # Freeze markers using reference expression alone; same thresholds as Stage4J.
    e=expr[np.ix_(keep,refpos)]; rows=[]; markerrows=[]; overlaprows=[]; sets=[]; eligible=[]; go=load_original_go_sets(root,prior); bg=set(g.upper() for g in shared)
    for j,k in enumerate(keep):
        specificity=e[j]-np.median(np.delete(e,j,axis=0),axis=0)
        candidates=np.flatnonzero((e[j]>=1.0)&(specificity>=0.5)); top=candidates[np.argsort(-specificity[candidates],kind='mergesort')][:200]
        members=set(shared[top].astype(str)); member_upper={g.upper() for g in members}; es=descrip_es(prior_r[idx],top) if 10<=len(top)<len(shared) else np.nan
        row={'supercluster_id':ids[k],'supercluster':names[k],'n_reference_nuclei_whole_brain':int(cells[k]),'n_markers':len(top),'descriptive_signed_ES':es}
        cp=np.flatnonzero(np.char.upper(refgenes)== 'CRYZL2P')
        if len(cp)==1: row.update(CRYZL2P_mean_log2CPMplus1=float(expr[k,cp[0]]),CRYZL2P_detection_fraction=float(gt[k,cp[0]]))
        rows.append(row)
        if np.isfinite(es): eligible.append(j); sets.append(top.astype(np.int32))
        for rank,t in enumerate(top,1): markerrows.append({'supercluster':names[k],'gene':shared[t],'marker_rank':rank,'mean_log2CPMplus1':e[j,t],'specificity_vs_median_other_selected_classes':specificity[t]})
        for name,full in go.items():
            gs=full&bg; overlap=gs&member_upper; overlaprows.append({'supercluster':names[k],'gene_set':name,'n_GO_genes_in_common_background':len(gs),'n_celltype_markers':len(top),'n_overlap':len(overlap),'GO_fraction_overlap':len(overlap)/len(gs) if gs else np.nan,'overlap_genes':';'.join(sorted(overlap))})
    if not sets: raise RuntimeError('No eligible marker sets')
    offsets=np.array([0]+list(np.cumsum([len(s) for s in sets])),dtype=np.int32); members=np.concatenate(sets).astype(np.int32)
    observed=es_all_weighted(obs_r.astype(float),offsets,members); direct=np.array([rows[j]['descriptive_signed_ES'] for j in eligible]); diff=float(np.max(np.abs(observed-direct)))
    if diff>1e-5: raise RuntimeError('Observed ES mismatch: '+str(diff))
    # Independent brute-force running-sum self-check.
    for j,s in enumerate(sets):
        if abs(observed[j]-es_bruteforce(obs_r,s))>1e-10: raise RuntimeError('ES kernel verification failed')
    spins=np.load(spinpath,allow_pickle=False,mmap_mode='r')
    if spins.shape!=(10000,100) or not np.all(np.sort(spins,axis=1)==np.arange(100)): raise ValueError('Invalid original 10000-spin cache')
    n=len(spins); counts=np.zeros(len(sets),dtype=np.int64); sumabs=np.zeros(len(sets)); null=np.empty((n,len(sets)),dtype=np.float64)
    # Same residual-spin-reproject null as 4G; float64 ranking for observed and null.
    for start in range(0,n,100):
        end=min(start+100,n); sp=yr[np.asarray(spins[start:end],int)].T.copy(); sp-=Q@(Q.T@sp); norms_y=np.linalg.norm(sp,axis=0)
        if np.any(norms_y<1e-12): raise ValueError('Degenerate spun residual')
        scores=Gn.T@(sp/norms_y)
        for k in range(end-start):
            es=es_all_weighted(scores[:,k].copy(),offsets,members); null[start+k]=es; counts+=(np.abs(es)>=np.abs(observed)-1e-10); sumabs+=np.abs(es)
        if end%1000==0 or end==n: print(f'Spatial cell marker ES: {end}/{n}',flush=True)
    p=(counts+1)/(n+1); q=bh(p)
    for z,j in enumerate(eligible): rows[j].update(spatial_observed_ES=float(observed[z]),spin_p_two_sided=float(p[z]),spin_BH_q_all_eligible_classes=float(q[z]),spin_null_mean_abs_ES=float(sumabs[z]/n))
    result=pd.DataFrame(rows); result.to_csv(out/'cortical_class_marker_ES_spin.csv',index=False); pd.DataFrame(markerrows).to_csv(out/'cortical_class_markers.csv',index=False); pd.DataFrame(overlaprows).to_csv(out/'cortical_class_GO18_overlap.csv',index=False)
    np.savez_compressed(out/'cell_marker_spatial_null.npz',null_ES=null,superclusters=np.array([rows[j]['supercluster'] for j in eligible]))
    report={'analysis':'post hoc cortical-cell-class-restricted annotation, NOT neocortex-only nuclei','fixed_classes':list(CLASSES),'n_selected_classes':len(keep),'n_tested_classes':len(eligible),'n_matched_genes':len(shared),'n_spins':n,'n_unique_spins':int(len(np.unique(spins,axis=0))),'marker_rule':{'mean_log2CPMplus1_min':1.0,'specificity_min':0.5,'top':200,'min_markers_for_ES':10},'source_sha256':src_sha,'coords_sha256':sha256(coord),'spin_cache_sha256':sha256(spinpath),'reference_cache_sha256':sha256(cache),'max_gene_r_difference_vs_stage4d':error,'max_observed_ES_difference_vs_stage4j_kernel':diff,'n_BH_q_lt_0_05':int((q<0.05).sum()),'interpretation':'BH over all eligible fixed classes; GO overlap descriptive; pooled WHB nuclei include noncortical sources; not independent confirmation of gene or GO associations'}
    (out/'stage4l_report.json').write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8'); print(result.to_string(index=False));print('Saved:',out)
if __name__=='__main__': main()
