#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""NSD Stage 4J: exploratory Allen WHB cell-type annotation (NOT inference).

Reads original NSD Stage4A/D/G, and official Allen WHB MapMyCells
precomputed *cell-cluster* expression statistics (not the 70 GB cell data).

PS ./results>:
  & .\\.venv_ahba\\Scripts\\python.exe .\\NSD_stage4j_allen_celltypes.py --self-test
  & .\\.venv_ahba\\Scripts\\python.exe .\\NSD_stage4j_allen_celltypes.py --root . --mode check
  & .\\.venv_ahba\\Scripts\\python.exe .\\NSD_stage4j_allen_celltypes.py --root . --mode all --download-stats

CAUTION: This is post-hoc, cell-level DESCRIPTIVE annotation. No new inferential
p-values, corrected gene discoveries, or claims about cortical mechanism.
WHB precomputed cluster reference is whole-brain, not cortex-restricted.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

VERSION='4j-1.0'
CANDIDATE='CRYZL2P'
WHB_GENE_URL='https://allen-brain-cell-atlas.s3.us-west-2.amazonaws.com/metadata/WHB-10Xv3/20241115/gene.csv'
WHB_STATS_URL='https://allen-brain-cell-atlas.s3.us-west-2.amazonaws.com/mapmycells/WHB-10Xv3/20240831/precomputed_stats.siletti.training.h5'
SOURCE_PAPERS={
  'Allen_WHBA':'https://alleninstitute.github.io/abc_atlas_access/descriptions/WHB-10Xv3.html',
  'Allen_precomputed_stats_schema':'https://github.com/AllenInstitute/cell_type_mapper/blob/main/docs/input_data_files/precomputed_stats_file.md',
  'Allen_taxonomy_schema':'https://github.com/AllenInstitute/cell_type_mapper/blob/main/docs/input_data_files/taxonomy_tree.md',
}
AHBA_META={'id','name','hemisphere','structure','network',
           'full','unique_low','unique_early','unique_middle','unique_clip',
           'n_full','n_unique_low','n_unique_early','n_unique_middle','n_unique_clip'}


def sha256(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def json_save(path, obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(obj,ensure_ascii=False,allow_nan=False,indent=2)+'\n',encoding='utf-8')
    tmp.replace(path)


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def HDF5_signature(path):
    with open(path,'rb') as f:return f.read(8)==b'\x89HDF\r\n\x1a\n'


def fetch(url,path,allow_large=False,max_gb=12.):
    """Requests streaming with safe resume. Does not download large files implicitly."""
    try:import requests
    except ImportError as e:raise RuntimeError('Install requests: pip install "requests==2.32.3"') from e
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    if path.is_file() and path.stat().st_size>0:
        return {'source':'cache','path':str(path),'size':path.stat().st_size}
    if not allow_large and '.h5' in path.name.lower():
        raise RuntimeError('Large WHB HDF5 download requires --download-stats (or --stats-h5 LOCAL_FILE)')
    try:
        with requests.head(url,allow_redirects=True,timeout=(15,30)) as h:
            if h.status_code not in (200,206):raise RuntimeError(f'HTTP HEAD {h.status_code}: {url}')
            expected=int(h.headers.get('Content-Length','0') or '0')
    except Exception as e:
        raise RuntimeError(f'Cannot access official Allen URL: {url}\n{type(e).__name__}: {e}\nSet HTTPS_PROXY if needed, or supply local --stats-h5 / --gene-csv.') from e
    if expected and expected>max_gb*1024**3:
        raise RuntimeError(f'Remote file {expected/1024**3:.2f} GiB > permitted {max_gb} GiB')
    if '.h5' in path.name.lower():
        print(f'WHB stats file size: {expected/1024**3:.2f} GiB (only aggregate reference; NOT 70 GB full matrices)',flush=True)
    part=path.with_name(path.name+'.part')
    at=part.stat().st_size if part.is_file() else 0
    if expected and at>expected:
        part.unlink();at=0
    headers={'Range':f'bytes={at}-'} if at else {}
    with requests.get(url,headers=headers,stream=True,timeout=(20,120)) as resp:
        if resp.status_code not in (200,206):raise RuntimeError(f'HTTP GET {resp.status_code}: {url}')
        if at>0 and resp.status_code==200:at=0
        if at>0 and resp.status_code==206:
            cr=resp.headers.get('Content-Range','')
            if not cr.startswith(f'bytes {at}-'):
                raise RuntimeError(f'Unexpected Content-Range when resuming: {cr}')
        mode='ab' if at>0 else 'wb'
        current=at;last=time.monotonic();lastpct=-1
        with open(part,mode) as f:
            for b in resp.iter_content(chunk_size=4*1024*1024):
                if not b:continue
                f.write(b);current+=len(b)
                now=time.monotonic()
                pct=int(current*100/expected) if expected else 0
                if now-last>20 or (expected and pct//5>lastpct//5):
                    print(f'  downloaded {current/1024**2:.1f} MiB'+(f' / {expected/1024**2:.1f} MiB ({pct}%)' if expected else ''),flush=True)
                    last=now;lastpct=pct
    if expected and current!=expected:raise RuntimeError(f'Incomplete download: {current} of {expected} bytes; rerun to resume')
    part.replace(path)
    if '.h5' in path.name.lower() and not HDF5_signature(path):
        path.unlink(missing_ok=True)
        raise RuntimeError('Downloaded file is not valid HDF5; verify official URL and proxy')
    return {'source':url,'path':str(path),'size':path.stat().st_size}


def verify_nsd(root):
    a=root/'analysis'/'stage4a'/'aligned_left_function_and_genes.csv'
    d=root/'analysis'/'stage4d_spin_fdr'/'stage4d_report.json'
    g=root/'analysis'/'stage4g_spatial_gsea'/'previous_CLIP_18_pathways_spatial_comparison.csv'
    for p in (a,d,g):
        if not p.is_file():raise FileNotFoundError('Missing previous analysis: '+str(p))
    original_sha=sha256(a)
    dr=read_json(d)
    if dr.get('input_sha256')!=original_sha:
        raise ValueError('Stage4D report references a different Stage4A matrix: STOP')
    genes=[str(c) for c in pd.read_csv(a,nrows=0).columns if c not in AHBA_META]
    if len(genes)!=15633 or CANDIDATE not in genes or len(genes)!=len(set(genes)):
        raise ValueError(f'Expected exactly 15633 unique AHBA genes including {CANDIDATE}, got {len(genes)}')
    prior=pd.read_csv(g)
    if len(prior)!=18 or 'gene_set' not in prior or not prior.outcome.eq('unique_clip').all():
        raise ValueError('Expected the 18 predefined Stage4G CLIP GO terms')
    return genes,prior,original_sha


def load_gene_metadata(path,ahba_genes):
    p=Path(path)
    df=pd.read_csv(p,low_memory=False,dtype=str)
    if not {'gene_identifier','gene_symbol'}.issubset(df):
        raise ValueError('Expected official WHB gene.csv with gene_identifier / gene_symbol')
    df=df.dropna(subset=['gene_identifier','gene_symbol']).copy()
    df['gene_identifier']=df.gene_identifier.str.split('.',n=1).str[0].str.strip()
    df['gene_symbol']=df.gene_symbol.str.strip().str.upper()
    df=df[(df.gene_identifier!='')&(df.gene_symbol!='')]
    dupcounts=df.groupby('gene_symbol').gene_identifier.nunique()
    ambiguous=set(dupcounts[dupcounts>1].index)
    nonambiguous=df[~df.gene_symbol.isin(ambiguous)].drop_duplicates(['gene_symbol'])
    gene_to_id=dict(zip(nonambiguous.gene_symbol,nonambiguous.gene_identifier))
    queried={str(x).upper() for x in ahba_genes}
    covered=queried & set(gene_to_id)
    cand_rows=df.loc[df.gene_symbol==CANDIDATE]
    if CANDIDATE in ambiguous: candidate_status='ambiguous_multiple_gene_ids'
    elif CANDIDATE in gene_to_id: candidate_status='annotated_unambiguous_NOT_YET_expression_tested'
    else:candidate_status='absent_from_WHB_gene_metadata'
    qc={'reference_genes':int(df.gene_identifier.nunique()),'n_unique_symbols':int(len(gene_to_id)),
        'n_ambiguous_symbols':int(len(ambiguous)),'ahba_n_genes':len(ahba_genes),
        'ahba_usable_gene_symbols':len(covered),'ahba_gene_coverage_fraction':len(covered)/len(ahba_genes),
        'candidate_WHB_metadata_status':candidate_status,
        'candidate_WHB_ids':cand_rows.gene_identifier.tolist(),
        'ambiguous_AHBA_symbols':sorted(queried&ambiguous)[:50]}
    return gene_to_id,df,qc


def hjson(src,key):
    if key not in src:raise ValueError(f'Allen precomputed H5 missing required dataset: {key}')
    raw=src[key][()]
    if isinstance(raw,bytes):raw=raw.decode('utf-8')
    elif isinstance(raw,np.bytes_):raw=raw.tobytes().decode('utf-8')
    elif isinstance(raw,np.ndarray) and raw.shape==():raw=raw.item().decode('utf-8')
    return json.loads(raw)


def taxonomy_supercluster_rows(tree,cluster_to_row):
    """Recursively map leaf cluster rows to *one* WHB supercluster.
    Reject ambiguous/missing mappings rather than silently mixing taxonomies.
    """
    hierarchy=tree.get('hierarchy')
    if not isinstance(hierarchy,list) or len(hierarchy)<2:
        raise ValueError('WHB taxonomy missing hierarchy with 2+ levels')
    top=hierarchy[0];leaf=hierarchy[-1]
    hmap=tree.get('hierarchy_mapper',{})
    if hmap and 'supercluster' not in str(hmap.get(top,'')).lower():
        raise ValueError(f'WHB taxonomy first level not supercluster: {top} => {hmap.get(top)}')
    if not isinstance(tree.get(top),dict):
        raise ValueError(f'WHB taxonomy first level {top} not a node mapping')
    nrows=max(int(v) for v in cluster_to_row.values())+1
    row_super=np.full(nrows,-1,dtype=np.int32)
    human=[];ids=[]
    names=tree.get('name_mapper',{}).get(top,{})
    for k,node in enumerate(sorted(tree[top])):
        ids.append(node)
        nm=names.get(node,{})
        label=nm.get('name',node) if isinstance(nm,dict) else (str(nm) if nm else node)
        human.append(label)
        nodes=[node]
        for level,next_level in zip(hierarchy[:-1],hierarchy[1:]):
            childmap=tree[level]
            nodes=[child for n in nodes for child in childmap.get(n,[])]
        for leafnode in nodes:
            if leafnode not in cluster_to_row:
                raise ValueError(f'WHB leaf {leafnode} absent from cluster_to_row. Example keys: {list(cluster_to_row)[:3]}')
            row=int(cluster_to_row[leafnode])
            if row_super[row]>=0:raise ValueError('Leaf belongs to >1 supercluster')
            row_super[row]=k
    if np.any(row_super<0):
        raise ValueError(f'Unmapped WHB cluster rows {np.sum(row_super<0)}; taxonomy/stats not fully aligned')
    if not (25<=len(ids)<=40):
        raise ValueError(f'Expected ~31 WHB superclusters, got {len(ids)} (wrong dataset?)')
    return ids,human,row_super


def summarize_whb_stats(stats_h5,gene_to_id,ahba_genes,out):
    """Read official MapMyCells stats in row blocks and sum into 31 superclusters."""
    try:import h5py
    except ImportError as e:raise RuntimeError('Install h5py: pip install "h5py==3.10.0"') from e
    with h5py.File(stats_h5,'r') as h:
        col=[str(c).split('.',1)[0].upper() for c in hjson(h,'col_names')]
        ix={v:i for i,v in enumerate(col) if v not in []}
        if 'sum' not in h or 'n_cells' not in h:
            raise ValueError('Expected datasets sum and n_cells in official MapMyCells reference')
        ds=h['sum'];ncell=np.asarray(h['n_cells'][:],dtype=np.float64)
        if ds.ndim!=2 or ds.shape[0]!=len(ncell) or ds.shape[1]!=len(col):
            raise ValueError('Invalid shape of WHB precomputed_stats sum')
        cluster_to_row=hjson(h,'cluster_to_row');tree=hjson(h,'taxonomy_tree')
        names,labels,row_super=taxonomy_supercluster_rows(tree,cluster_to_row)
        n_super=len(names)
        # WHB H5 columns can be ENSG IDs; do not guess synonyms.
        chosen=[];col_idx=[];symbol_idx=[];nonmapped=[]
        for gene in ahba_genes:
            gen=gene.upper();cid=gene_to_id.get(gen)
            # Never resolve a symbol with missing/ambiguous official annotation
            # just because the H5 columns happen to include that string.
            if cid is None:
                nonmapped.append(gene+' (no_unambiguous_metadata_id)');continue
            options=[cid.upper(),gen]
            candidate_cols=[ix[c] for c in options if c in ix]
            if len(set(candidate_cols))>1:
                nonmapped.append(gene+' (ambiguous_H5_column)');continue
            if not candidate_cols:
                nonmapped.append(gene);continue
            chosen.append(gene);col_idx.append(candidate_cols[0])
            symbol_idx.append(ahba_genes.index(gene))
        if len(chosen)<3000:raise ValueError(f'Only {len(chosen)} matched genes: check WHB col_names type or gene metadata')
        nc=np.bincount(row_super,weights=ncell,minlength=n_super)
        if np.any(nc<=0):raise ValueError('Supercluster zero cells in WHB ref')
        sums=np.zeros((n_super,len(chosen)),np.float64)
        gt=np.zeros((n_super,len(chosen)),np.float64) if 'gt0' in h else None
        block=24
        for lo in range(0,len(ncell),block):
            hi=min(lo+block,len(ncell))
            # Whole-row read is significantly faster than thousands of HDF5
            # random column accesses, particularly on spinning hard drives.
            raw=np.asarray(ds[lo:hi,:],dtype=np.float64)[:,col_idx]
            if not np.isfinite(raw).all():raise ValueError('Nonfinite WHB reference sums')
            for k in np.unique(row_super[lo:hi]):
                mask=(row_super[lo:hi]==k)
                sums[k,:]+=raw[mask,:].sum(axis=0)
            if gt is not None:
                counts=np.asarray(h['gt0'][lo:hi,:],dtype=np.float64)[:,col_idx]
                for k in np.unique(row_super[lo:hi]):
                    gt[k,:]+=counts[row_super[lo:hi]==k,:].sum(axis=0)
            if (lo//block)%20==0 or hi==len(ncell):
                print(f'  WHB expression clusters {hi}/{len(ncell)}',flush=True)
        mean=sums/nc[:,None]
        gt_rate=np.clip(gt/nc[:,None],0,1) if gt is not None else np.full(mean.shape,np.nan)
        if not np.isfinite(mean).all():raise ValueError('WHB summary contains nonfinite values')
        summary={'n_superclusters':n_super,'n_leaf_clusters':len(ncell),
                 'n_gene_symbols_mapped':len(chosen),'n_genes_unmapped':len(nonmapped),
                 'sum_shape':list(ds.shape),'whb_expression_unit':'mean of log2(CPM+1) across nuclei',
                 'whb_gt0_rate_available':'gt0' in h}
    out.mkdir(parents=True,exist_ok=True)
    cache=out/'WHB_supercluster_expression.npz'
    np.savez_compressed(cache,super_ids=np.asarray(names,dtype='U120'),
                        super_names=np.asarray(labels,dtype='U160'),
                        genes=np.asarray(chosen,dtype='U64'),
                        mean_log2cpm1=mean.astype(np.float32),
                        gt0_rate=gt_rate.astype(np.float32),n_cells=nc.astype(np.int64))
    pd.DataFrame({'gene_symbol':ahba_genes,'mapped_to_whb':[g in set(chosen) for g in ahba_genes]}).to_csv(out/'AHBA_to_WHB_gene_coverage.csv',index=False)
    return cache,summary


def descrip_es(scores, members):
    """Signed weighted running-sum ES (same as 4G); no p-values computed."""
    x=np.asarray(scores,dtype=np.float64)
    assert x.ndim==1 and len(members)>=2
    order=np.argsort(-x,kind='mergesort')
    mask=np.zeros(len(x),dtype=bool);mask[np.asarray(members,int)]=True
    hits=mask[order];hitabs=np.abs(x[order]);denom=hitabs[hits].sum()
    if denom<=1e-14:return np.nan
    path=np.cumsum(np.where(hits,hitabs/denom,-1/(len(x)-hits.sum())))
    mx=max(0.0,float(path.max()));mn=min(0.0,float(path.min()))
    return mx if mx>=-mn else mn


def load_whole_gene_rank(root,ahba_genes):
    path=root/'analysis'/'stage4d_spin_fdr'/'all_gene_spin_fdr.csv'
    if not path.is_file():raise FileNotFoundError('Need Stage4D fixed gene rank: '+str(path))
    df=pd.read_csv(path)
    required={'gene','outcome','partial_r_network_xyz'}
    if not required.issubset(df):raise ValueError('Expected Stage4D columns '+str(required))
    p=df[df.outcome=='unique_clip'].copy()
    if len(p)!=len(ahba_genes) or p.gene.duplicated().any():
        raise ValueError(f'Expected 15633 distinct unique_clip genes, got {len(p)}')
    scores=p.set_index('gene').reindex(ahba_genes)['partial_r_network_xyz']
    if scores.isna().any():raise ValueError('Stage4D rank missing AHBA genes: '+str(scores[scores.isna()].index[:5].tolist()))
    return np.asarray(scores,dtype=float)


def load_original_go_sets(root,prior):
    wanted=set(prior.gene_set)
    out={}
    for tag,name in (('BP','GO_Biological_Process_2025'),('CC','GO_Cellular_Component_2025')):
        lib=root/'analysis'/'stage4f_pathways_modules'/'gmt'/(name+'.gmt')
        if not lib.exists():raise FileNotFoundError('Missing Stage4F GO library '+str(lib))
        with lib.open(encoding='utf-8-sig') as f:
            for line in f:
                t=line.rstrip('\r\n').split('\t')
                if len(t)<4:continue
                key=tag+'__'+t[0].strip()
                if key in wanted:
                    out[key]={v.split(',',1)[0].strip().upper() for v in t[2:] if v.strip()}
    if set(out)!=wanted:raise ValueError('Original Stage4G GO terms changed')
    return out


def summarize_cells(cache,root,out,ahba_genes,prior,meta_qc,ref_meta,markers_top,expr_min,specificity_min):
    z=np.load(cache)
    ids=z['super_ids'].astype(str); labels=z['super_names'].astype(str)
    genes=z['genes'].astype(str); expr=z['mean_log2cpm1'].astype(float)
    gt=z['gt0_rate'].astype(float);cells=z['n_cells'].astype(int)
    if expr.shape!=(len(ids),len(genes)) or len(ids)<25:
        raise ValueError('Invalid WHB cell reference cache')
    sr=load_whole_gene_rank(root,ahba_genes)
    rank={str(g).upper():float(v) for g,v in zip(ahba_genes,sr)}
    mapgenes={g.upper():i for i,g in enumerate(genes)}
    candidate_rows=[]
    status='absent_from_reference'
    if CANDIDATE in mapgenes:
        i=mapgenes[CANDIDATE]
        status='present_in_reference'
        for k in range(len(ids)):
            candidate_rows.append({'supercluster_id':ids[k],'supercluster':labels[k],
                'n_reference_nuclei':int(cells[k]),
                'mean_log2CPMplus1':float(expr[k,i]),
                'fraction_nuclei_gt0_CPM':float(gt[k,i]) if np.isfinite(gt[k,i]) else np.nan})
        if not np.any(expr[:,i]>0):status='annotated_but_zero_mean_all_superclusters'
    else:
        for k in range(len(ids)):
            candidate_rows.append({'supercluster_id':ids[k],'supercluster':labels[k],
                'n_reference_nuclei':int(cells[k]),
                'mean_log2CPMplus1':np.nan,
                'fraction_nuclei_gt0_CPM':np.nan})
    cdf=pd.DataFrame(candidate_rows)
    cdf.to_csv(out/'CRYZL2P_WHB_celltype_expression.csv',index=False)

    marker_rows=[];es_rows=[];go_rows=[]
    fixed_sets=load_original_go_sets(root,prior)
    shared=[g for g in genes if g.upper() in rank]
    shared_pos=np.asarray([mapgenes[g.upper()] for g in shared],int)
    common_idx={g.upper():i for i,g in enumerate(shared)}
    common_scores=np.asarray([rank[g.upper()] for g in shared])
    if len(shared)<3000:raise ValueError('Too few genes overlap Stage4D and WHB reference')
    for k in range(len(ids)):
        others=expr[np.arange(len(ids))!=k,:]
        specificity=expr[k,:]-np.median(others,axis=0)
        eligible=(expr[k,:]>=expr_min)&(specificity>=specificity_min)
        eligible &= np.isin(np.arange(len(genes)),shared_pos)
        valid=np.where(eligible)[0]
        order=valid[np.argsort(-specificity[valid],kind='mergesort')]
        top=order[:markers_top]
        member={genes[i].upper() for i in top}
        for j in top:
            marker_rows.append({'supercluster_id':ids[k],'supercluster':labels[k],
                   'gene':genes[j], 'expression_mean_log2CPMplus1':float(expr[k,j]),
                   'specificity_vs_median_other_superclusters':float(specificity[j]),
                   'marker_rank':int(np.where(top==j)[0][0])+1})
        selected=[common_idx[g] for g in member if g in common_idx]
        obs=descrip_es(common_scores,selected) if 10<=len(selected)<len(shared) else np.nan
        es_rows.append({'supercluster_id':ids[k],'supercluster':labels[k],
           'n_reference_nuclei':int(cells[k]),'n_available_markers':len(member),
           'n_common_background_genes':len(shared),'descriptive_signed_ES':obs})
        for name,full_genes in fixed_sets.items():
            background=set(map(str.upper,shared))
            gs=full_genes&background
            overlap=gs&member
            go_rows.append({'supercluster_id':ids[k],'supercluster':labels[k],
                     'gene_set':name,'n_GO_genes_in_common_background':len(gs),
                     'n_celltype_markers':len(member),'n_overlap':len(overlap),
                     'GO_fraction_overlap':len(overlap)/len(gs) if gs else np.nan,
                     'overlap_genes':';'.join(sorted(overlap)),
                     'n_common_background_genes':len(shared)})
    markers=pd.DataFrame(marker_rows)
    markers.to_csv(out/'WHB_supercluster_descriptive_markers.csv',index=False)
    pd.DataFrame(es_rows).to_csv(out/'WHB_celltype_rank_ES_DESCRIPTIVE.csv',index=False)
    pd.DataFrame(go_rows).to_csv(out/'GO18_celltype_overlap_DESCRIPTIVE.csv',index=False)
    qc={'candidate':CANDIDATE,'candidate_WHBA_expression_status':status,
        'n_superclusters':int(len(ids)),'n_common_rank_background':len(shared),
        'n_superclusters_with_10plus_markers':int(sum(r['n_available_markers']>=10 for r in es_rows)),
        'n_original_18_pathways':len(fixed_sets),
        'reference_marker_rule':f'mean_log2CPMplus1>={expr_min}, specificity_minus_median_other>={specificity_min}, top {markers_top} per supercluster',
        'analysis':'DESCRIPTIVE ONLY: signed ES and overlap fraction; NO p-values, q-values or proof of enrichment',
        'AHBA_to_WHB_gene_coverage_fraction':meta_qc['ahba_gene_coverage_fraction']}
    make_figures(out,cdf,pd.DataFrame(es_rows),pd.DataFrame(go_rows))
    return qc


def make_figures(out,candidates,es_df,go_df):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    # plots explicitly descriptive; use minimal, no inferential stars
    fig,ax=plt.subplots(figsize=(10,8))
    f=candidates.dropna(subset=['mean_log2CPMplus1']).sort_values('mean_log2CPMplus1',ascending=True)
    if len(f):
        ax.barh(f.supercluster.astype(str),f['mean_log2CPMplus1'])
        ax.set_xlabel('WHB mean log2(CPM + 1) per nucleus; not cortical-specific')
    else:
        ax.text(.5,.5,'CRYZL2P absent / unmapped in this WHB reference',ha='center',va='center',transform=ax.transAxes)
    ax.set_title('CRYZL2P expression across Allen WHB superclusters (descriptive)')
    fig.tight_layout();fig.savefig(out/'figure_01_CRYZL2P_WHB_expression.png',dpi=160);plt.close(fig)
    f=es_df.dropna(subset=['descriptive_signed_ES']).sort_values('descriptive_signed_ES')
    fig,ax=plt.subplots(figsize=(10,8))
    if len(f):
        ax.barh(f.supercluster.astype(str),f.descriptive_signed_ES)
        ax.axvline(0,color='gray',lw=.8)
        ax.set_xlabel('Signed GSEA running-sum ES (descriptive, NOT a p-value)')
    else:ax.text(.5,.5,'No marker sets met overlap requirements',transform=ax.transAxes,ha='center')
    ax.set_title('WHB cell markers along AHBA–CLIP ranked associations')
    fig.tight_layout();fig.savefig(out/'figure_02_WHB_marker_rank_ES.png',dpi=160);plt.close(fig)
    f=go_df.pivot(index='supercluster',columns='gene_set',values='GO_fraction_overlap').fillna(0)
    fig,ax=plt.subplots(figsize=(14,9))
    if f.shape[0] and f.shape[1]:
        im=ax.imshow(f.values,aspect='auto',interpolation='nearest',vmin=0,cmap='viridis')
        ax.set_yticks(np.arange(len(f.index)));ax.set_yticklabels(f.index,fontsize=7)
        ax.set_xticks(np.arange(len(f.columns)));ax.set_xticklabels([x.split(' (GO:')[0].replace('BP__','').replace('CC__','')[:35] for x in f.columns],rotation=85,ha='right',fontsize=7)
        fig.colorbar(im,ax=ax,label='Fraction of GO term genes among selected cell markers')
    ax.set_title('Overlap of 18 prior GO terms with Allen WHB markers (descriptive)')
    fig.tight_layout();fig.savefig(out/'figure_03_GO18_WHB_marker_overlap.png',dpi=140);plt.close(fig)


def self_test():
    import tempfile
    import h5py
    # Test real schema with 31 mock superclusters, 2 clusters each, 5 genes.
    # NOT a claim about WHB data. Work with no internet.
    with tempfile.TemporaryDirectory() as td:
        root=Path(td); h=root/'stats.h5'
        supers={f'S{i:02d}':[f'C{i:02d}_0',f'C{i:02d}_1'] for i in range(31)}
        ids=list(supers)
        clu=[z for v in supers.values() for z in v]
        tree={'hierarchy':['SUPC','CLUS'],'hierarchy_mapper':{'SUPC':'supercluster','CLUS':'cluster'},
              'name_mapper':{'SUPC':{x:{'name':'Mock '+x} for x in supers}},
              'SUPC':supers,'CLUS':{x:[] for x in clu}}
        cr={x:i for i,x in enumerate(clu)}
        with h5py.File(h,'w') as f:
            for key,obj in [('col_names',['ENSG1','ENSG2','ENSG3','ENSG4','ENSG5']),
                            ('cluster_to_row',cr),('taxonomy_tree',tree)]:
                f.create_dataset(key,data=json.dumps(obj).encode())
            f.create_dataset('n_cells',data=np.full(62,10))
            aa=np.tile(np.arange(1,6,dtype=float), (62,1))*10
            aa[0:2,0]+=40
            f.create_dataset('sum',data=aa)
            f.create_dataset('gt0',data=np.ones((62,5),dtype=np.int64)*7)
        with h5py.File(h,'r') as f:
            si,sn,r=taxonomy_supercluster_rows(hjson(f,'taxonomy_tree'),hjson(f,'cluster_to_row'))
            assert len(si)==31 and (r[:2]==0).all()
            assert hjson(f,'col_names')[0]=='ENSG1'
        x=np.array([0.9,0.5,-0.7,0.4,0.1])
        assert descrip_es(x,[0,1])>0
        assert descrip_es(x,[2,4])<0
        assert descrip_es(x,[0,1,3])>0
        assert HDF5_signature(h)
        # Real WHB has 15k gene matches; simple mock full-summarizer needs 3k,
        # so explicitly exercise HDF mapping and weighted math instead.
    print('SELF-TEST PASS: WHB taxonomy tree, H5 metadata, signed GSEA ES',flush=True)


def main():
    ap=argparse.ArgumentParser(description='NSD Stage4J exploratory official Allen WHB cell expression annotation')
    ap.add_argument('--root',default='.')
    ap.add_argument('--mode',choices=['check','all'],default='check')
    ap.add_argument('--self-test',action='store_true')
    ap.add_argument('--download-stats',action='store_true',help='Explicit consent to download official MapMyCells precomputed stats (potentially several GB)')
    ap.add_argument('--stats-h5',type=str,help='Use preexisting official precomputed_stats.siletti.training.h5')
    ap.add_argument('--gene-csv',type=str,help='Use preexisting official WHB gene.csv')
    ap.add_argument('--markers-top',type=int,default=200)
    ap.add_argument('--expr-min',type=float,default=1.0)
    ap.add_argument('--specificity-min',type=float,default=0.5)
    args=ap.parse_args()
    if args.self_test:self_test();return
    if not 20<=args.markers_top<=500:raise ValueError('markers-top must be between 20 and 500')
    root=Path(args.root).resolve(); out=root/'analysis'/'stage4j_allen_celltypes'
    out.mkdir(parents=True,exist_ok=True)
    ahba,prior,source_sha=verify_nsd(root)
    gene_path=Path(args.gene_csv).resolve() if args.gene_csv else (out/'reference'/'WHB_gene.csv')
    gene_provenance=({'source':'user_local','path':str(gene_path)} if gene_path.exists() else fetch(WHB_GENE_URL,gene_path))
    gene_to_id,gene_df,gene_qc=load_gene_metadata(gene_path,ahba)
    gene_qc['source_sha256']=sha256(gene_path)
    gene_qc['reference_url']=WHB_GENE_URL
    json_save(out/'WHB_gene_annotation_QC.json',gene_qc)
    print('WHB gene metadata:',gene_qc['ahba_usable_gene_symbols'],'/',len(ahba),'AHBA genes mapped',flush=True)
    print('CRYZL2P metadata:',gene_qc['candidate_WHB_metadata_status'],gene_qc['candidate_WHB_ids'],flush=True)
    if args.mode=='check':
        print('DONE: lightweight WHB gene check ->',out/'WHB_gene_annotation_QC.json')
        print('For full cell-type expression: use --mode all --download-stats')
        return
    if args.stats_h5:
        stats=Path(args.stats_h5).resolve()
        if not stats.exists():raise FileNotFoundError(stats)
        ref_info={'source':'user_local','path':str(stats),'size':stats.stat().st_size}
    else:
        stats=out/'reference'/'precomputed_stats.siletti.training.h5'
        ref_info=fetch(WHB_STATS_URL,stats,allow_large=args.download_stats)
    if not HDF5_signature(stats):raise ValueError('This is not an HDF5 file: '+str(stats))
    cache=out/'WHB_supercluster_expression.npz'
    if cache.is_file():
        print('Reusing existing WHB cell type expression cache',cache,flush=True)
        data=np.load(cache)
        if len(data['super_ids'])<25 or len(data['genes'])<3000:
            raise ValueError('WHB cache has unexpected dimensions; delete the cache after review')
        stat_qc={'from_cache':True,'n_superclusters':len(data['super_ids']),
                 'n_gene_symbols_mapped':len(data['genes'])}
    else:
        print('Summarizing official WHB HDF5 cluster expression (no 70GB matrix download)',flush=True)
        cache,stat_qc=summarize_whb_stats(stats,gene_to_id,ahba,out)
    results=summarize_cells(cache,root,out,ahba,prior,gene_qc,ref_info,
                            args.markers_top,args.expr_min,args.specificity_min)
    report={'status':'COMPLETE_DESCRIPTIVE_CELLTYPE_ANNOTATION', 'version':VERSION,
            'timestamp_utc':datetime.now(timezone.utc).isoformat(),
            'source_AHBA_sha256':source_sha,
            'WHB_gene_metadata':gene_qc,'WHB_reference_source':ref_info,
            'WHB_stats_QC':stat_qc,'results':results,'source_links':SOURCE_PAPERS,
            'limitations':[
             'This is a post-hoc DESCRIPTIVE cross-dataset annotation, no p-values or FDR.',
             'CRYZL2P single-gene expression across cell types is not a cell-type enrichment test.',
             'Cell marker sets are defined using WHB whole-brain data, not cortex only.',
             'Whole-brain cell distributions depend on neuronal regional sampling and donor mix.',
             'Mean log2(CPM+1) is not the same as log2(mean CPM+1).',
             '18 GO terms were chosen after conventional GSEA; cell overlap is descriptive.',
             'NSD and AHBA spatial spin BH was negative; cell-type expression cannot validate spatial results.',
             'WHB donors are not the same as AHBA donors; no causal interpretation.',
             'Gene-symbol matching excludes ambiguous symbols; absent gene is NOT zero biological expression.',
             'No independent cell-specific perturbation or cortical spatial matching was performed.'
            ]}
    json_save(out/'stage4j_report.json',report)
    print('DONE:',out,flush=True)
    print('CRYZL2P WHB status:',results['candidate_WHBA_expression_status'],flush=True)
    print('Upload stage4j_report.json, CRYZL2P_WHB_celltype_expression.csv,',flush=True)
    print('WHB_celltype_rank_ES_DESCRIPTIVE.csv, GO18_celltype_overlap_DESCRIPTIVE.csv',flush=True)

if __name__=='__main__':main()
