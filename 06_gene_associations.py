#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""NSD Stage 4C: voxel-encoding phenotypes x AHBA regional gene associations.

Primary screen: Pearson partial correlation at the 100 left Schaefer parcels,
controlling for Yeo-7 network categories and MNI centroid XYZ (NOT a validated
classical visual hierarchy). Approximate spatial-null p values are estimated
with *joint* Moran spectral randomization of covariate-residualized phenotype
maps and a global max-|r| statistic across ALL genes AND ALL 3 outcomes.

Requires only Python 3.11 with numpy/pandas/scipy/nibabel/nilearn. Does not load
or change NSD betas / AHBA downloaded donor archives. No extra downloads when
Schaefer atlas is already cached.

Command (at PS ./results>):
  & .\\.venv_ahba\\Scripts\\python.exe .\\NSD_stage4c_gene_associations.py --root .

Statistical caveats: the Moran null is an approximation built from Euclidean
MNI centroid distances; results remain observational / spatial. Absent an
independent cortical hierarchy covariate, this is an adjusted gene-screening
analysis, NOT proof of independence from visual hierarchy or cell mechanisms.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage, stats
from scipy.spatial.distance import cdist

OUTCOMES = ('unique_clip', 'unique_middle', 'full')
FUNCTIONS = ('full', 'unique_low', 'unique_early', 'unique_middle', 'unique_clip')
META = {'id', 'name', 'hemisphere', 'structure', 'network'} | set(FUNCTIONS) | {'n_' + v for v in FUNCTIONS}
SEED = 20261103


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.part')
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')
    os.replace(tmp, path)


def load_table(path: Path, smoke: bool, max_genes: int):
    if not path.is_file():
        raise FileNotFoundError(f'No Stage 4A matrix: {path}')
    df = pd.read_csv(path)
    needed = {'id', 'name', 'hemisphere', 'network', *OUTCOMES}
    if not needed.issubset(df.columns):
        raise ValueError('Stage4A matrix missing columns: ' + repr(sorted(needed-set(df.columns))))
    if df.columns.duplicated().any() or df.id.duplicated().any():
        raise ValueError('Duplicate columns or parcel IDs')
    df = df.sort_values('id').reset_index(drop=True)
    if len(df) < 50 or df.hemisphere.ne('L').any():
        raise ValueError('Expected at least 50 matched left-hemisphere parcels')
    genes = [c for c in df.columns if c not in META]
    if len(genes) < 1000:
        raise ValueError(f'Only {len(genes)} gene columns. Check metadata and Stage4A output.')
    if smoke:
        genes = genes[:max_genes]
    g = df[genes].to_numpy(dtype=np.float64, copy=True)
    y = df[list(OUTCOMES)].to_numpy(dtype=np.float64, copy=True)
    if not np.isfinite(g).all() or not np.isfinite(y).all():
        raise ValueError('Nonfinite values detected in gene expression or visual phenotypes')
    keep = np.std(g, axis=0) > 1e-10
    removed = int((~keep).sum())
    return df, [name for name, flag in zip(genes, keep) if flag], g[:, keep], y, removed


def centroid_coordinates(root: Path, parcel_ids: np.ndarray, centroids_csv: Path | None):
    if centroids_csv is not None:
        coords = pd.read_csv(centroids_csv)
        if 'id' not in coords.columns or not {'mni_x', 'mni_y', 'mni_z'}.issubset(coords.columns):
            raise ValueError('Centroids CSV needs id,mni_x,mni_y,mni_z')
        if coords.id.duplicated().any():
            raise ValueError('Duplicate IDs in centroids CSV')
        xyz = coords.set_index('id').reindex(parcel_ids)[['mni_x','mni_y','mni_z']].to_numpy(float)
        source = f'user_supplied_centroids:{centroids_csv}'
    else:
        import nibabel as nib
        from nilearn.datasets import fetch_atlas_schaefer_2018
        atlas_dir = root / 'atlases' / 'nilearn' / 'schaefer_2018'
        if not atlas_dir.is_dir():
            raise FileNotFoundError(f'Schaefer atlas cache missing: {atlas_dir}. Run Stage4A first.')
        atlas = fetch_atlas_schaefer_2018(n_rois=200, yeo_networks=7, resolution_mm=2,
                                           data_dir=str(root/'atlases'/'nilearn'), verbose=0)
        img = nib.load(str(atlas.maps))
        labels = np.asarray(img.dataobj, dtype=np.int16)
        centers = np.asarray(ndimage.center_of_mass(np.ones_like(labels, dtype=np.float32),
                                                     labels=labels, index=parcel_ids.tolist()), dtype=float)
        xyz = nib.affines.apply_affine(img.affine, centers)
        source = f'Schaefer2018_200_7Networks_2mm_volume:{atlas.maps}'
    if xyz.shape != (len(parcel_ids),3) or not np.isfinite(xyz).all():
        raise ValueError('Parcel centroids missing or nonfinite')
    return xyz, source


def maybe_hierarchy(path: Path | None, ids: np.ndarray):
    if path is None:
        return None, {'included': False, 'notice':
             'Network+XYZ are nuisance covariates but NOT an independent classical visual hierarchy.'}
    df = pd.read_csv(path)
    if not {'id','hierarchy'}.issubset(df.columns) or df.id.duplicated().any():
        raise ValueError('Hierarchy CSV must have unique id and hierarchy columns')
    values = df.set_index('id').reindex(ids)['hierarchy'].to_numpy(float)
    if not np.isfinite(values).all() or np.std(values)<1e-12:
        raise ValueError('Independent hierarchy values are missing, invalid, or constant')
    return values, {'included': True, 'file': str(path),
        'warning': 'Provenance, anatomical independence, and appropriate parcellation of this covariate must be verified.'}


def make_covariates(network: pd.Series, xyz: np.ndarray, hierarchy: np.ndarray | None):
    network_dummies = pd.get_dummies(network, prefix='network', drop_first=True, dtype=float)
    coords = (xyz - xyz.mean(axis=0)) / np.maximum(xyz.std(axis=0),1e-12)
    parts = [np.ones((len(xyz),1)), network_dummies.to_numpy(float), coords]
    names = ['intercept', *network_dummies.columns.tolist(), 'mni_x_z','mni_y_z','mni_z_z']
    if hierarchy is not None:
        parts.append(((hierarchy - hierarchy.mean()) / hierarchy.std())[:,None])
        names.append('independent_hierarchy_z')
    cov = np.column_stack(parts)
    if np.linalg.matrix_rank(cov) != cov.shape[1]:
        raise ValueError('Covariates are rank-deficient; check network/coordinate inputs')
    Q, _ = np.linalg.qr(cov, mode='reduced')
    return Q, names


def pearson_columns(z1: np.ndarray, z2: np.ndarray):
    num = z1.T @ z2
    den = np.sqrt(np.sum(z1*z1, axis=0))[:,None] * np.sqrt(np.sum(z2*z2,axis=0))[None,:]
    return np.divide(num, den, out=np.zeros_like(num), where=den>1e-15)


def bh_fdr(pvals: np.ndarray) -> np.ndarray:
    x = np.asarray(pvals, float)
    n = x.size
    order = np.argsort(x)
    ranked = x[order]
    val = np.minimum.accumulate((ranked*n / np.arange(1,n+1))[::-1])[::-1]
    result = np.empty(n, float)
    result[order] = np.clip(val,0,1)
    return result


def gaussian_knn_weight(xyz: np.ndarray, neighbors: int):
    n = len(xyz)
    if not 3 <= neighbors <= n-2:
        raise ValueError('spatial neighbors must be between 3 and n_parcels-2')
    d = cdist(xyz,xyz)
    np.fill_diagonal(d, np.inf)
    near = np.argsort(d,axis=1)[:,:neighbors]
    mask = np.zeros((n,n),dtype=bool)
    mask[np.arange(n)[:,None], near] = True
    mask |= mask.T
    local_distance = d[np.arange(n)[:,None], near]
    bandwidth = float(np.median(local_distance))
    w = np.zeros((n,n),float)
    w[mask] = np.exp(-(d[mask]/bandwidth)**2 / 2.0)
    np.fill_diagonal(w,0)
    return w, bandwidth


def moran_basis(w: np.ndarray):
    n=len(w)
    # Moran spectral randomization uses centered spatial weights HWH.
    h=np.eye(n)-np.ones((n,n))/n
    wc=h@w@h
    wc=0.5*(wc+wc.T)
    values, vectors=np.linalg.eigh(wc)
    const=np.ones(n)/np.sqrt(n)
    remove=int(np.argmax(np.abs(vectors.T @ const)))
    vec=np.delete(vectors,remove,axis=1)
    eig=np.delete(values,remove)
    if vec.shape!=(n,n-1) or np.max(np.abs(vec.T@const))>1e-6:
        raise RuntimeError('Moran eigensystem did not span the centered region space')
    return vec,eig


def moran_i(y: np.ndarray, w: np.ndarray) -> np.ndarray:
    yy = np.asarray(y,float)
    if yy.ndim == 1:
        yy=yy[:,None]
    yy = yy - yy.mean(axis=0,keepdims=True)
    num=np.sum(yy*(w @ yy),axis=0)
    den=np.sum(yy*yy,axis=0)
    return (len(w)/np.sum(w))*np.divide(num,den,out=np.full_like(num,np.nan),where=den>0)


def null_test(obs: np.ndarray, gr: np.ndarray, yr: np.ndarray, Q: np.ndarray,
              spatial_w: np.ndarray, n_perm: int, batch: int, seed: int,
              outnames=OUTCOMES):
    # All 3 outcomes get the SAME random sign per spatial eigenmode. This retains
    # their cross-phenotype covariance before re-projection onto the covariates.
    V, eig=moran_basis(spatial_w)
    coeff=V.T@yr  # (n-1,3)
    if np.linalg.norm(V@coeff-yr)/(np.linalg.norm(yr)+1e-12) > 1e-5:
        raise RuntimeError('Spatial eigenbasis failed to reconstruct phenotype residuals')
    rng=np.random.default_rng(seed)
    gnorm=gr / np.maximum(np.linalg.norm(gr,axis=0,keepdims=True),1e-15)
    gnorm = np.asarray(gnorm,dtype=np.float32,order='F')
    abs_obs=np.abs(obs)
    counts=np.zeros(obs.shape,dtype=np.int64)
    max_global=np.zeros(n_perm,dtype=np.float32)
    max_local=np.zeros((n_perm,len(outnames)),dtype=np.float32)
    morans=np.zeros((n_perm,len(outnames)),dtype=np.float32)
    print(f'  Moran null: {n_perm} joint sign-flip surrogates; {len(gr.T)} genes x {len(outnames)} outcomes',flush=True)
    for start in range(0,n_perm,batch):
        b=min(batch,n_perm-start)
        signs=rng.choice(np.array([-1.0,1.0]),size=(len(V.T),b))
        # n x 3 x b, center each residual map and refit nuisance covariates
        sim=np.einsum('nk,ko,kb->nob',V,coeff,signs,optimize=True)
        flat=sim.reshape(len(V),len(outnames)*b)
        flat -= Q @ (Q.T @ flat)
        # 'C' ordering: for each outcome, b consecutive maps
        rs=flat.reshape(len(V),len(outnames),b)
        for j in range(len(outnames)):
            morans[start:start+b,j]=moran_i(rs[:,j,:],spatial_w)
        norms=np.linalg.norm(flat,axis=0,keepdims=True)
        if np.any(norms<1e-10):
            raise RuntimeError('Degenerate Moran surrogate after covariate projection')
        flat=np.asarray(flat / norms,dtype=np.float32,order='F')
        nulls=gnorm.T @ flat
        nulls=nulls.reshape(len(gr.T),len(outnames),b)
        aa=np.abs(nulls)
        counts+=np.sum(aa>=abs_obs[:,:,None]-1e-7,axis=2,dtype=np.int64)
        max_local[start:start+b,:]=aa.max(axis=0).T
        max_global[start:start+b]=aa.max(axis=(0,1))
        end=start+b
        if end==n_perm or (end//batch)%5==0:
            print(f'    spatial null progress: {end}/{n_perm}',flush=True)
    p_unc=(counts+1)/(n_perm+1)
    # Searchsorted allows adjusted p calculation without a 15k*5k array.
    sorted_global=np.sort(max_global)
    p_fwer_all=(1+n_perm-np.searchsorted(sorted_global,abs_obs,side='left'))/(n_perm+1)
    p_fwer_within=np.empty_like(p_fwer_all)
    for j in range(len(outnames)):
        arr=np.sort(max_local[:,j])
        p_fwer_within[:,j]=(1+n_perm-np.searchsorted(arr,abs_obs[:,j],side='left'))/(n_perm+1)
    obs_i=moran_i(yr,spatial_w)
    diagnostics={}
    for j,outcome in enumerate(outnames):
        mm=morans[:,j]
        lo,hi=np.quantile(mm,[.05,.95])
        diagnostics[outcome]={
            'moran_i_residual_observed': float(obs_i[j]),
            'moran_i_null_mean':float(np.mean(mm)),
            'moran_i_null_5pct':float(lo),
            'moran_i_null_95pct':float(hi),
            'observed_within_null_90pct':bool(lo<=obs_i[j]<=hi),
            'note':'Computed AFTER nuisance-residualization of null maps. Check matching quality.'
        }
    return p_unc,p_fwer_within,p_fwer_all,diagnostics,max_global,max_local


def main():
    ap=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument('--root',type=Path,default=Path('.'))
    ap.add_argument('--n-perm',type=int,default=5000,help='Number of spatial surrogate maps (not simple shuffles)')
    ap.add_argument('--batch',type=int,default=100,help='Spatial surrogate batch size')
    ap.add_argument('--neighbors',type=int,default=10,help='MNI centroid spatial-neighborhood size')
    ap.add_argument('--seed',type=int,default=SEED)
    ap.add_argument('--centroids-csv',type=Path,default=None,help='Optional id,mni_x,mni_y,mni_z CSV')
    ap.add_argument('--hierarchy-csv',type=Path,default=None,help='Optional INDEPENDENT visual hierarchy id,hierarchy')
    ap.add_argument('--smoke',action='store_true',help='Test with first 200 genes/100 permutations; output is TEST ONLY')
    args=ap.parse_args()
    if args.n_perm<1000 and not args.smoke:
        ap.error('Full analysis requires >=1000 null maps; use --smoke for a quick test')
    if args.batch < 1 or args.batch>250 or args.neighbors<3:
        ap.error('batch must be 1..250; neighbors >=3')
    nperm=100 if args.smoke else args.n_perm
    root=args.root.resolve()
    src=root/'analysis'/'stage4a'/'aligned_left_function_and_genes.csv'
    out=root/'analysis'/('stage4c_smoke' if args.smoke else 'stage4c')
    out.mkdir(parents=True,exist_ok=True)
    print('STAGE 4C:', 'SMOKE TEST / NO SCIENTIFIC INFERENCE' if args.smoke else 'FULL SPATIAL GENE SCREEN')
    df,genes,G,Y,removed=load_table(src,smoke=args.smoke,max_genes=200)
    ids=df.id.to_numpy(dtype=int)
    print(f'  Matched left parcels = {len(df)}, genes = {len(genes)}, outcomes = {list(OUTCOMES)}',flush=True)
    xyz,coord_src=centroid_coordinates(root,ids,args.centroids_csv)
    hierarchy,hmeta=maybe_hierarchy(args.hierarchy_csv,ids)
    if hierarchy is None:
        print('NOTICE: no independent visual hierarchy supplied. DO NOT claim "beyond visual hierarchy".',flush=True)
    Q,covnames=make_covariates(df.network,xyz,hierarchy)
    rank=Q.shape[1]
    dfe=len(df)-rank-1
    if dfe<=10:
        raise ValueError(f'Insufficient degrees of freedom: n={len(df)}, covariate rank={rank}')
    Gres=G-Q@(Q.T@G)
    Yres=Y-Q@(Q.T@Y)
    spread=np.sqrt(np.sum(Gres*Gres,axis=0))
    usable=spread>1e-9
    if not np.all(usable):
        removed+=int(np.sum(~usable))
        Gres=Gres[:,usable]
        genes=[k for k,v in zip(genes,usable) if v]
    obs=pearson_columns(Gres,Yres)
    obs=np.clip(obs,-1.0,1.0)
    t=obs * np.sqrt(dfe/np.maximum(1.0-obs*obs,1e-12))
    pp=2*stats.t.sf(np.abs(t),df=dfe)
    q=np.column_stack([bh_fdr(pp[:,i]) for i in range(len(OUTCOMES))])
    weights,bw=gaussian_knn_weight(xyz,args.neighbors)
    unc,fw_within,fw_global,morans,maxg,maxl=null_test(obs,Gres,Yres,Q,weights,
                         n_perm=nperm,batch=args.batch,seed=args.seed)
    rows=[]
    for j,outcome in enumerate(OUTCOMES):
        d=pd.DataFrame({
          'outcome':outcome, 'gene':genes,
          'partial_r_network_xyz':obs[:,j],
          'p_parametric_exploratory':pp[:,j],
          'q_parametric_bh_exploratory':q[:,j],
          'p_spatial_unadjusted':unc[:,j],
          'p_spatial_fwer_within_outcome':fw_within[:,j],
          'p_spatial_fwer_global_3outcomes':fw_global[:,j],
        })
        if hierarchy is not None:
            d=d.rename(columns={'partial_r_network_xyz':'partial_r_network_xyz_hierarchy'})
        d['abs_partial_r']=d.iloc[:,2].abs()
        d['n_parcels']=len(df)
        d['is_global_fwer_0p05']=(d.p_spatial_fwer_global_3outcomes<0.05)
        d=d.sort_values(['p_spatial_fwer_global_3outcomes','abs_partial_r'],ascending=[True,False])
        rows.append(d)
        d.to_csv(out/f'genes_{outcome}_all.csv',index=False)
    alltab=pd.concat(rows,ignore_index=True)
    alltab.to_csv(out/'all_gene_outcome_associations.csv',index=False)
    significant=alltab[alltab.is_global_fwer_0p05].copy()
    significant.to_csv(out/'genes_passing_spatial_global_FWER05.csv',index=False)
    top=pd.concat([d.head(30) for d in rows],ignore_index=True)
    top['warning']='EXPLORATORY RANKING; NOT a list of significant genes unless global FWER<0.05'
    top.to_csv(out/'top30_each_phenotype_EXPLORATORY.csv',index=False)
    subset_cols=['id','name','hemisphere','network',*OUTCOMES]
    parc=df[subset_cols].copy()
    parc[['mni_x','mni_y','mni_z']]=xyz
    for j,outcome in enumerate(OUTCOMES):
        parc[f'{outcome}_after_covariate_residualization']=Yres[:,j]
    parc.to_csv(out/'parcel_visual_phenotypes_and_coordinates.csv',index=False)
    summary=[]
    for j,outcome in enumerate(OUTCOMES):
        best=int(np.lexsort((-np.abs(obs[:,j]), fw_global[:,j]))[0])
        summary.append({
          'outcome':outcome,'top_gene_by_global_spatial_fwer':genes[best],
          'top_gene_partial_r':float(obs[best,j]),
          'top_gene_p_spatial_fwer_global':float(fw_global[best,j]),
          'genes_passing_spatial_fwer_global_0p05':int(np.sum(fw_global[:,j]<0.05)),
          'genes_q_parametric_bh_below_0p05_EXPLORATORY':int(np.sum(q[:,j]<0.05))
        })
    report={
      'status':('SMOKE_TEST_NOT_FOR_INFERENCE' if args.smoke else ('COMPLETE_SPATIAL_SCREEN_WITH_HIERARCHY' if hierarchy is not None else 'COMPLETE_PRELIMINARY_SPATIAL_SCREEN_NO_VALIDATED_HIERARCHY')),
      'created_utc':datetime.now(timezone.utc).isoformat(),
      'analysis':'NSD Stage4C imaging-transcriptomics spatial association screen',
      'python':sys.version.split()[0], 'numpy':np.__version__,'pandas':pd.__version__,
      'input_file':str(src), 'input_sha256':hashlib.sha256(src.read_bytes()).hexdigest(),
      'n_parcels':len(df), 'n_genes_tested':len(genes),'n_genes_removed_nonvariable':removed,
      'hemisphere':'L','outcomes':list(OUTCOMES),
      'covariates':covnames,'covariate_rank':rank,'parametric_partial_correlation_df':dfe,
      'classical_visual_hierarchy':hmeta,
      'spatial_null':{
          'method':'Moran spectral randomization, singleton sign flips, jointly across outcomes',
          'target_randomized':'phenotype residual after nuisance regression',
          'weight_matrix':'symmetric Gaussian kernel of centroid Euclidean MNI distance among K nearest neighbors',
          'centroid_source':coord_src,'neighbors':args.neighbors,'kernel_bandwidth_mm':bw,
          'n_permutations':nperm,'seed':args.seed,
          'nulls_reprojected_onto_covariate_orthocomplement':True,
          'test':'two-sided max-|partial r|, global over ALL genes and ALL THREE phenotypes',
          'resolution_min_p':1/(nperm+1),
          'diagnostic_moran_i_after_covariate_projection':morans,
          'limitations':['MNI centroid proximity is not cortical geodesic distance',
                        'MSR is an approximate spatial-null model, not exact conditional randomization',
                        'Spatial null does not by itself establish gene specificity or donor replication']
      },
      'p_value_columns':{
         'p_parametric_exploratory':'Ordinary partial Pearson t-test; ignores residual spatial autocorrelation',
         'q_parametric_bh_exploratory':'BH over genes separately by outcome; descriptive, NOT spatial-corrected',
         'p_spatial_unadjusted':'MSR spatial empirical uncorrected, per gene/outcome',
         'p_spatial_fwer_within_outcome':'MSR max statistic over all genes within the outcome',
         'p_spatial_fwer_global_3outcomes':'PRIMARY: MSR max statistic over all genes and all three outcomes'
      },
      'outcome_summary':summary,
      'interpretation_warnings':[
          'Do not call any candidate significant based on ordinary p or BH q alone.',
          'No independently validated cortical visual hierarchy variable was provided unless --hierarchy-csv used.',
          'NSD participants and AHBA donors are distinct; parcel-level spatial association is NOT donor-level replication.',
          'Spatial autocorrelation and gene-gene coexpression may affect specificity; this spatial null is approximate.',
          'If there are no global-FWER significant genes, report a null finding; ranked genes remain exploratory.',
          'Cell-type/GO analysis requires properly validated candidates or gene-set-specific tests.'
      ],
      'output_folder':str(out)
    }
    write_json(out/'stage4c_report.json',report)
    print('\nRESULTS:')
    for it in summary:
        print(f"  {it['outcome']:>13}: best gene={it['top_gene_by_global_spatial_fwer']}, "
              f"global-FWER p={it['top_gene_p_spatial_fwer_global']:.4g}, "
              f"significant genes={it['genes_passing_spatial_fwer_global_0p05']}",flush=True)
    if not all(item['observed_within_null_90pct'] for item in morans.values()):
        print('WARNING: Moran I diagnostics suggest the spatial null may be poorly matched; interpret cautiously.',flush=True)
    print('Saved:',out,flush=True)
    print('SMOKE TEST DONE; no scientific inference.' if args.smoke else 'STAGE 4C DONE; check global-FWER and Moran-I diagnostics.',flush=True)

if __name__=='__main__':
    main()
