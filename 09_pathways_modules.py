#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""NSD Stage 4F: ranked GO GSEA + spatial GO scores + expression modules.

METHOD: Post-hoc exploratory extension inspired by Yu et al., Cell Reports 2024,
DOI 10.1016/j.celrep.2024.113691; this is NOT a reproduction of their WGCNA.
GSEApy prerank is a conventional gene-label enrichment calculation; do not
interpret its FDR as corrected for spatial autocorrelation or gene coexpression.
For a complementary spatial test, test gene-set average-expression maps and
outcome-independent coexpression eigengenes against previously cached Stage4D
left-hemisphere spherical spins. These are gene-set / module spatial association
p-values, NOT GSEA enrichment p-values / gene-specificity tests.

Run at PS ./results> (Python 3.11 AHBA environment):
  & .\\.venv_ahba\\Scripts\\python.exe .\\NSD_stage4f_pathways_modules.py --root . --mode all
Dependencies: numpy pandas scipy scikit-learn gseapy. 3.11 environment has
numpy/pandas/scipy/sklearn; install gseapy==1.1.11 separately.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
import sys
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import t as tdist
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.cluster import MiniBatchKMeans

OUTCOMES=('unique_clip','unique_middle','full')
FEATURES=('full','unique_low','unique_early','unique_middle','unique_clip')
META={'id','name','hemisphere','structure','network',*FEATURES, *['n_'+f for f in FEATURES]}
SEED=20261103
LIBS=('GO_Biological_Process_2025','GO_Cellular_Component_2025')


def sha256(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for chunk in iter(lambda:f.read(1<<20),b''):
            h.update(chunk)
    return h.hexdigest()


def save_json(path, d):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(d,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    os.replace(tmp,path)


def bh(p):
    p=np.asarray(p,dtype=float).ravel()
    if p.size==0: return p
    if not np.isfinite(p).all() or (p<0).any() or (p>1).any():
        raise ValueError('Invalid p-value for BH')
    idx=np.argsort(p,kind='mergesort')
    z=np.minimum.accumulate((p[idx]*len(p)/np.arange(1,len(p)+1))[::-1])[::-1]
    out=np.empty_like(p)
    out[idx]=np.clip(z,0,1)
    return out


def read_base(root):
    path=root/'analysis'/'stage4a'/'aligned_left_function_and_genes.csv'
    if not path.is_file(): raise FileNotFoundError('Missing Stage4A: '+str(path))
    df=pd.read_csv(path).sort_values('id').reset_index(drop=True)
    if len(df)!=100 or not df.hemisphere.eq('L').all() or df.id.duplicated().any():
        raise ValueError('Expected unique 100 left Schaefer parcels, stage4a')
    genes=[str(c) for c in df.columns if c not in META]
    if len(genes)<10000: raise ValueError('Expected >10000 AHBA gene columns')
    G=df[genes].to_numpy(dtype=np.float32,copy=True)
    if not np.isfinite(G).all(): raise ValueError('AHBA matrix contains nonfinite values')
    Y=df[list(OUTCOMES)].to_numpy(dtype=np.float64)
    if not np.isfinite(Y).all(): raise ValueError('Phenotypes contain nonfinite values')
    if not (np.std(G,axis=0)>1e-7).all():
        raise ValueError('Expected nonconstant genes; check Stage4A QC')
    return path,df,genes,G,Y


def verify_stage4d(root,src):
    report_path=root/'analysis'/'stage4d_spin_fdr'/'stage4d_report.json'
    if not report_path.is_file():
        raise FileNotFoundError('Stage4D report not found: '+str(report_path))
    report=json.loads(report_path.read_text(encoding='utf-8'))
    if report.get('input_sha256')!=sha256(src):
        raise ValueError('Stage4A gene matrix has changed since Stage4D: stop, do not mix results')
    if report.get('n_parcels')!=100 or report.get('n_genes')<10000:
        raise ValueError('Stage4D report is not the 100-parcel full-genome analysis')
    cache_folder=report_path.parent
    nperm=int(report['spin']['n_permutations'])
    seed=int(report['spin']['seed'])
    matches=list(cache_folder.glob(f'spin_indices_n{nperm}_seed{seed}_geom*.npy'))
    if len(matches)!=1:
        raise FileNotFoundError(f'Expected one Stage4D spin cache, found {len(matches)} in {cache_folder}')
    return report, matches[0]


def partial_setup(root,df,G,Y):
    coords_file=root/'analysis'/'stage4c'/'parcel_visual_phenotypes_and_coordinates.csv'
    if not coords_file.is_file(): raise FileNotFoundError('Stage4C coordinate CSV not found: '+str(coords_file))
    pos=pd.read_csv(coords_file).set_index('id').reindex(df.id.to_numpy())
    xyz=pos[['mni_x','mni_y','mni_z']].to_numpy(float)
    if not np.isfinite(xyz).all(): raise ValueError('Invalid MNI coordinates')
    dummy=pd.get_dummies(df.network,prefix='network',drop_first=True,dtype=float)
    xyz=(xyz-xyz.mean(0))/np.maximum(xyz.std(0),1e-12)
    cov=np.column_stack([np.ones(len(df)),dummy.to_numpy(float),xyz])
    if np.linalg.matrix_rank(cov)!=cov.shape[1]: raise ValueError('Rank deficient covariates')
    Q=np.linalg.qr(cov,mode='reduced')[0]
    Yr=Y-Q@(Q.T@Y)
    if np.any(np.linalg.norm(Yr,axis=0)<1e-10): raise ValueError('Degenerate phenotype residual')
    return Q,Yr, list(dummy.columns)+['mni_x','mni_y','mni_z']


def load_spins(cache,num,smoke):
    if smoke:
        rng=np.random.default_rng(SEED)
        return np.array([rng.permutation(100) for _ in range(num)], dtype=np.int16)
    allidx=np.load(cache,mmap_mode='r',allow_pickle=False)
    if allidx.ndim!=2 or allidx.shape[1]!=100 or num>allidx.shape[0]:
        raise ValueError('Invalid cached spin geometry or requested more spins than Stage4D has')
    sel=np.linspace(0,len(allidx)-1,num=num,dtype=int)
    out=np.asarray(allidx[sel],dtype=np.int16)
    if not np.all(np.sort(out,axis=1)==np.arange(100,dtype=np.int16)):
        raise ValueError('Spin cache has invalid permutations')
    return out


def spatial_test(scores,Yr,Q,spins,what,batch=50):
    """Test covariate-adjusted spatial score maps against rotated phenotype maps.
    Returns both per-outcome and global-three-outcome BH q. This is a self-contained
    spatial map association, not gene-label GSEA or coexpression-specific enrichment.
    """
    A=np.asarray(scores,dtype=np.float64)
    Ar=A-Q@(Q.T@A)
    na=np.linalg.norm(Ar,axis=0)
    keep=na>1e-9
    if np.sum(keep)==0: raise ValueError('No nondegenerate gene set / module scores')
    An=Ar[:,keep]/na[keep]
    yn=Yr/np.linalg.norm(Yr,axis=0)
    obs=An.T@yn
    count=np.zeros(obs.shape,dtype=np.int32)
    # Matches Stage4D: spin phenotype residuals, reproject nuisance effects.
    for i in range(0,len(spins),batch):
        subs=spins[i:i+batch]
        maps=Yr[subs].transpose(1,2,0).reshape(len(Q),-1)
        maps=maps-Q@(Q.T@maps)
        den=np.linalg.norm(maps,axis=0)
        if (den<1e-12).any(): raise RuntimeError('Degenerate spatial surrogate')
        result=(An.T@(maps/den)).reshape(An.shape[1],len(OUTCOMES),len(subs))
        count+=np.sum(np.abs(result)>=np.abs(obs[:,:,None])-1e-12,axis=2)
        if (i+len(subs))%500<batch or i+len(subs)==len(spins):
            print(f'  {what}: spatial permutations {i+len(subs)}/{len(spins)}',flush=True)
    p=(count+1)/(len(spins)+1)
    q=np.column_stack([bh(p[:,j]) for j in range(len(OUTCOMES))])
    qglobal=bh(p.ravel()).reshape(p.shape)
    return keep,obs,p,q,qglobal


def retrieve_gmt(name,cache,custom):
    if custom:
        raw=Path(custom).read_text(encoding='utf-8-sig')
        source=f'user-supplied:{Path(custom).resolve()}'
    elif cache.is_file():
        raw=cache.read_text(encoding='utf-8-sig'); source='cached:'+str(cache)
    else:
        url='https://maayanlab.cloud/Enrichr/geneSetLibrary?'+urllib.parse.urlencode({'mode':'text','libraryName':name})
        print('Downloading public GO gene sets:',name,flush=True)
        req=urllib.request.Request(url,headers={'User-Agent':'NSD-Stage4F-reproducible/1.0','Accept':'text/plain'})
        with urllib.request.urlopen(req,timeout=150) as response:
            data=response.read(70_000_001)
        if len(data)>70_000_000: raise ValueError('Unexpected oversized GO GMT response')
        raw=data.decode('utf-8-sig'); source=url
    sets={}
    for line in raw.splitlines():
        fields=line.rstrip('\r').split('\t')
        if len(fields)<4: continue
        name_term=fields[0].strip()
        genes={g.split(',',1)[0].strip().upper() for g in fields[2:] if g.strip()}
        if len(genes)>=3 and name_term:
            sets[name_term]=genes
    if len(sets)<200:
        raise ValueError(f'GMT parse returned only {len(sets)} terms; possible server error; not caching')
    if not cache.exists() and not custom: cache.write_text(raw,encoding='utf-8')
    return sets,{'source':source,'file':str(cache if not custom else Path(custom)),'sha256':sha256(cache) if cache.is_file() and not custom else None,'raw_terms':len(sets)}


def build_pathways(root,out,genes,stage4d_df,G,Yr,Q,spins,args):
    gene_set_dir=out/'gmt';gene_set_dir.mkdir(exist_ok=True)
    allsets={};prov={}
    genes_avail=set(genes)
    for name,tag,custom in [(LIBS[0],'BP',args.gmt_bp),(LIBS[1],'CC',args.gmt_cc)]:
        if args.smoke and not custom:
            groups={f'TEST_{tag}_{j}':set(genes[j*40:(j+1)*40]) for j in range(5)}
            provenance={'source':'SYNTHETIC_SMOKE_NOT_SCIENTIFIC','raw_terms':len(groups)}
        else:
            groups,provenance=retrieve_gmt(name,gene_set_dir/f'{name}.gmt',custom)
        prov[name]=provenance
        for term,items in groups.items():
            hit={g for g in items if g in genes_avail}
            if args.min_size<=len(hit)<=args.max_size:
                allsets[f'{tag}__{term}']=sorted(hit)
    if not allsets: raise ValueError('No GO sets after filtering')
    print('GO pathways after AHBA intersection and size filters:',len(allsets),flush=True)
    gsea_summary={}
    if not args.no_gsea:
        try: import gseapy as gp
        except ImportError as exc:
            raise RuntimeError('Install GSEApy: & .\\.venv_ahba\\Scripts\\python.exe -m pip install --no-deps gseapy==1.1.11') from exc
        gsea_rows=[]
        all_rank=stage4d_df
        if all_rank is None:
            raise ValueError('Stage4D gene-wise correlations required for GSEA; file not found')
        for j,outcome in enumerate(OUTCOMES):
            sub=all_rank[all_rank.outcome.eq(outcome)]
            sub=sub.set_index('gene').reindex(genes)
            if sub.partial_r_network_xyz.isna().any():
                raise ValueError(f'GSEA rank missing genes in outcome {outcome}')
            rnk=pd.DataFrame({'gene':genes,'score':sub.partial_r_network_xyz.to_numpy(float)})
            rnk=rnk.sort_values('score',ascending=False,kind='mergesort')
            rnk.to_csv(out/f'prerank_{outcome}.tsv',sep='\t',index=False,header=False)
            print(f'GSEApy prerank: {outcome}, {len(allsets)} GO sets',flush=True)
            res=gp.prerank(rnk=rnk,gene_sets=allsets,permutation_num=args.gsea_perms,
                           min_size=args.min_size,max_size=args.max_size,
                           threads=args.threads,seed=SEED+j,outdir=None,verbose=False)
            tab=res.res2d.copy()
            if 'Term' not in tab.columns: tab['Term']=tab.index.astype(str)
            tab['outcome']=outcome
            tab.to_csv(out/f'gsea_{outcome}_EXPLORATORY.csv',index=False)
            if 'FDR q-val' in tab.columns:
                v=pd.to_numeric(tab['FDR q-val'],errors='coerce')
                gsea_summary[outcome]={'tested_pathways':int(len(tab)), 'exploratory_q_lt_0_05':int((v<0.05).sum())}
            gsea_rows.append(tab)
        pd.concat(gsea_rows,ignore_index=True).to_csv(out/'gsea_all_EXPLORATORY.csv',index=False)
    # Gene set average-expression map is distinct from ranked GSEA.
    # Z-standardize each gene across cortical regions; average within set.
    idx={g:i for i,g in enumerate(genes)}
    z=(G-G.mean(axis=0,keepdims=True))/G.std(axis=0,keepdims=True)
    rows=[]; cols=[]; vals=[]; term_names=[]
    for i,(term,gs) in enumerate(allsets.items()):
        ids=[idx[g] for g in gs]
        term_names.append(term)
        rows.extend(ids); cols.extend([i]*len(ids)); vals.extend([1.0/len(ids)]*len(ids))
    weights=sparse.csc_matrix((np.asarray(vals,np.float32),(rows,cols)),shape=(len(genes),len(allsets)))
    pathways=z@weights
    kept,r,p,q,qg=spatial_test(pathways,Yr,Q,spins,'GO spatial')
    rows=[]
    for i,term in enumerate(np.array(term_names)[kept]):
        for j,outcome in enumerate(OUTCOMES):
            rows.append((term,outcome,int(len(allsets[term])),float(r[i,j]),float(p[i,j]),float(q[i,j]),float(qg[i,j])))
    df=pd.DataFrame(rows,columns=['gene_set','outcome','n_ahba_genes','partial_r_mean_expression','p_spatial_two_sided','q_spatial_bh_within_outcome','q_spatial_bh_global3'])
    df.sort_values(['outcome','p_spatial_two_sided','gene_set']).to_csv(out/'GO_mean_expression_SPATIAL_ASSOCIATIONS.csv',index=False)
    hits=df[df.q_spatial_bh_within_outcome<0.05]
    hits.to_csv(out/'GO_spatial_BH05_hits.csv',index=False)
    return {'go_sets_after_filter':len(allsets),'gsea_permutations':args.gsea_perms if not args.no_gsea else 0,
            'prerank_gsea_summary_EXPLORATORY':gsea_summary,
            'go_spatial_association_bh_hits':{v:int((hits.outcome==v).sum()) for v in OUTCOMES},
            'provenance':prov,'important':'Preranked GSEA FDR is exploratory gene-label null; spatial mean-expression association is separate and not a gene-enrichment test.'}


def build_modules(root,out,ids,genes,G,Yr,Q,spins,args):
    # Expression-only grouping (no phenotype used to choose modules).
    print('Discovering phenotype-independent expression clusters...',flush=True)
    z=(G-G.mean(axis=0,keepdims=True))/G.std(axis=0,keepdims=True)
    features=z.T.astype(np.float32)
    dims=min(20,features.shape[1]-2)
    svd=TruncatedSVD(n_components=dims,random_state=SEED,n_iter=5)
    embedding=svd.fit_transform(features)
    km=MiniBatchKMeans(n_clusters=args.modules,random_state=SEED,batch_size=1024,n_init=10,max_iter=200)
    labels=km.fit_predict(embedding)
    modules=[]
    a=[]
    for k in range(args.modules):
        positions=np.flatnonzero(labels==k)
        if len(positions)<20:
            raise RuntimeError(f'Module {k+1} has {len(positions)} genes; module size too small; check clustering.')
        X=z[:,positions]
        pc=PCA(n_components=1,svd_solver='randomized',random_state=SEED).fit_transform(X).ravel()
        mean=X.mean(axis=1)
        # Fix arbitrary PC sign by aligning to the average expression profile.
        if np.corrcoef(pc,mean)[0,1]<0:pc=-pc
        modules.append(pc)
        a.append({'module':f'M{k+1:02d}','n_genes':int(len(positions)),'eigengene_mean_correlation':float(np.corrcoef(pc,mean)[0,1])})
    eig=np.column_stack(modules)
    e=pd.DataFrame({'id':ids})
    for k in range(args.modules):e[f'M{k+1:02d}']=eig[:,k]
    e.to_csv(out/'module_eigengenes.csv',index=False)
    assignment=pd.DataFrame({'gene':genes,'module':[f'M{x+1:02d}' for x in labels]})
    assignment.to_csv(out/'gene_module_assignments.csv',index=False)
    kept,r,p,q,qg=spatial_test(eig,Yr,Q,spins,'modules')
    names=[f'M{k+1:02d}' for k,flag in enumerate(kept) if flag]
    stat=[]
    for i,name in enumerate(names):
        n_genes=int((assignment.module==name).sum())
        for j,outcome in enumerate(OUTCOMES):
            stat.append((name,n_genes,outcome,r[i,j],p[i,j],q[i,j],qg[i,j]))
    res=pd.DataFrame(stat,columns=['module','n_genes','outcome','partial_r','p_spatial_two_sided','q_spin_bh_within_outcome','q_spin_bh_global3'])
    res.sort_values(['outcome','p_spatial_two_sided']).to_csv(out/'module_spatial_associations.csv',index=False)
    res[res.q_spin_bh_within_outcome<0.05].to_csv(out/'module_spatial_BH05_hits.csv',index=False)
    pd.DataFrame(a).to_csv(out/'module_sizes.csv',index=False)
    return {'module_type':'Exploratory expression-only SVD + MiniBatchKMeans + first-PC eigengenes; NOT WGCNA',
            'n_modules':int(args.modules), 'module_sizes':a,
            'modules_spatial_bh_hits':{v:int(((res.outcome==v)&(res.q_spin_bh_within_outcome<.05)).sum()) for v in OUTCOMES}}


def main():
    ap=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument('--root',type=Path,default=Path('.'))
    ap.add_argument('--mode',choices=['all','pathways','modules'],default='all')
    ap.add_argument('--gsea-perms',type=int,default=1000)
    ap.add_argument('--spatial-perms',type=int,default=2000)
    ap.add_argument('--modules',type=int,default=6)
    ap.add_argument('--min-size',type=int,default=15)
    ap.add_argument('--max-size',type=int,default=500)
    ap.add_argument('--threads',type=int,default=4)
    ap.add_argument('--gmt-bp',type=str,default=None,help='Local GO_Biological_Process GMT, no download')
    ap.add_argument('--gmt-cc',type=str,default=None,help='Local GO_Cellular_Component GMT, no download')
    ap.add_argument('--no-gsea',action='store_true',help='Only GO spatial mean-expression tests, skip GSEApy')
    ap.add_argument('--smoke',action='store_true',help='Smoke test uses synthetic GO sets and shuffled nulls; NOT scientific results')
    args=ap.parse_args()
    if args.spatial_perms<1000 and not args.smoke: ap.error('Full spatial analysis requires >=1000 spins')
    if args.gsea_perms<100 and not args.smoke: ap.error('For full GSEA use >=100 permutations')
    if not 3<=args.modules<=15: ap.error('modules must be 3..15')
    root=args.root.resolve()
    out=root/'analysis'/('stage4f_smoke' if args.smoke else 'stage4f_pathways_modules')
    out.mkdir(parents=True,exist_ok=True)
    src,df,genes,G,Y=read_base(root)
    report,cache=verify_stage4d(root,src)
    if args.smoke:args.spatial_perms=40;args.gsea_perms=100
    print(f'Stage4F ({args.mode}): {len(df)} parcels / {len(genes)} genes; Python {sys.version.split()[0]}',flush=True)
    Q,Yr,cov_names=partial_setup(root,df,G,Y)
    spins=load_spins(cache,args.spatial_perms,args.smoke)
    spinmeta={'cache':str(cache),'spins_reused':not args.smoke,'n_spins':len(spins),'spatial_test':'rotate phenotype residuals on left fsaverage sphere then reproject Yeo7 + MNI XYZ nuisance'}
    response={'status':'SMOKE_NOT_FOR_INFERENCE' if args.smoke else 'COMPLETE_EXPLORATORY',
              'timestamp_utc':datetime.now(timezone.utc).isoformat(),
              'source_stage4a':str(src),'source_sha256':sha256(src),'source_stage4d':str(cache),
              'n_regions':len(df),'n_genes':len(genes), 'outcomes':list(OUTCOMES),
              'covariates':cov_names,'independent_visual_hierarchy_included':False,
              'spin':spinmeta,
              'limitations':['Post-hoc analyses after observing all-gene and spatial results.',
                             'GSEApy prerank FDR assumes gene-label null, not spatial correction.',
                             'GO spatial-mean-expression test does not establish gene-set specificity.',
                             'Coexpression modules are algorithmic clusters, NOT WGCNA.',
                             'Single AHBA cohort and eight shared-NSD participants; no independent replication.',
                             'No independent cortical visual hierarchy covariate; no causal inference.']}
    if args.mode in ('all','pathways'):
        stage4d_all=root/'analysis'/'stage4d_spin_fdr'/'all_gene_spin_fdr.csv'
        source=pd.read_csv(stage4d_all) if not args.no_gsea else None
        response['pathways']=build_pathways(root,out,genes,source,G,Yr,Q,spins,args)
        save_json(out/'stage4f_report.json',response)
    if args.mode in ('all','modules'):
        response['modules']=build_modules(root,out,df.id.to_numpy(int),genes,G,Yr,Q,spins,args)
        save_json(out/'stage4f_report.json',response)
    print('\nDONE. Results:',out,flush=True)
    print('Upload stage4f_report.json, gsea_unique_clip_EXPLORATORY.csv (if made), '
          'GO_spatial_BH05_hits.csv (if made), and module_spatial_associations.csv (if made).',flush=True)

if __name__=='__main__':
    main()
