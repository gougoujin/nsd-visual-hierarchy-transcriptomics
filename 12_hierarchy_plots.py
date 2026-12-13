#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""Stage4I: Wang2015 atlas overlap controls + fixed candidate stability figures.

From PowerShell already in ./data/nsd:
  python .\NSD_stage4i_hierarchy_plots.py --root .
  python .\NSD_stage4i_hierarchy_plots.py --root . --cortex

This is POST-HOC, DESCRIPTIVE sensitivity analysis. The Wang atlas comprises
visual area labels (V1, V2, V3, hV4, extrastriate), NOT a complete validated
linear visual hierarchy. No change to Stage4C/4D/4F/4G thresholds.
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import urllib.request
import warnings

import numpy as np
import pandas as pd

VERSION = '4i-1.0'
N_VERTICES = 163842
GENE = 'CRYZL2P'
OUTCOMES = ('unique_clip', 'unique_middle', 'full')
WANG_URL = ('https://raw.githubusercontent.com/WinawerLab/atlasmgz/main/'
            'lh.wang15_mplbl.v1_0.mgz')
SCHA_FILENAME = 'lh.Schaefer2018_200Parcels_7Networks_order.annot'
META = {'id','name','hemisphere','structure','network','full','unique_low','unique_early',
        'unique_middle','unique_clip','n_full','n_unique_low','n_unique_early',
        'n_unique_middle','n_unique_clip'}
TIERS = {
    'wang_V1V2_fraction': (1,2,3,4),
    'wang_V3hV4_fraction': (5,6,7),
    'wang_extrastriate_fraction': tuple(range(8,26))
}


def sha256(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1<<20),b''):
            h.update(block)
    return h.hexdigest()


def save_json(path,obj):
    path=Path(path)
    tmp=path.with_suffix(path.suffix+'.part')
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    os.replace(tmp,path)


def download_once(url,local):
    local=Path(local)
    if local.exists() and local.stat().st_size>4096:
        return local
    local.parent.mkdir(parents=True,exist_ok=True)
    tmp=local.with_suffix(local.suffix+'.part')
    print('Downloading independent Wang2015 atlas:',url,flush=True)
    try:
        req=urllib.request.Request(url,headers={'User-Agent':'NSD-Atlas-Research/4i'})
        with urllib.request.urlopen(req,timeout=90) as f, tmp.open('wb') as o:
            shutil.copyfileobj(f,o)
        if tmp.stat().st_size<4096:
            raise ValueError('Downloaded atlas too small to be a valid fsaverage MGZ')
        os.replace(tmp,local)
    except Exception as ex:
        raise RuntimeError('Cannot fetch Wang atlas. Download manually from:\n'+url+
                           '\nSave to: '+str(local)+'\nUnderlying error: '+repr(ex)) from ex
    return local


def get_wang_overlaps(root,ids):
    import nibabel as nib
    from nibabel.freesurfer.io import read_annot
    atlas_cache=root/'atlases'/'wang2015_fsaverage'
    wpath=download_once(WANG_URL,atlas_cache/'lh.wang15_mplbl.v1_0.mgz')
    apath=root/'atlases'/'schaefer2018_fsaverage'/SCHA_FILENAME
    if not apath.is_file(): raise FileNotFoundError('Missing Stage4A Schaefer surface annotation: '+str(apath))
    atlas=nib.load(str(wpath))
    wang=np.asarray(atlas.dataobj).ravel()
    if wang.size!=N_VERTICES: raise ValueError('Wang fsaverage vertex count incorrect: '+str(wang.size))
    if not np.isfinite(wang).all() or np.max(np.abs(wang-np.rint(wang)))>1e-5:
        raise ValueError('Wang atlas MGZ is not integer label map; check download source')
    wang=wang.astype(int)
    if wang.min()<0 or wang.max()>25 or (wang>0).sum()<1000:
        raise ValueError('Wang labels outside 0..25 or suspiciously empty')
    lab,_,names=read_annot(str(apath),orig_ids=False)
    if lab.size!=N_VERTICES: raise ValueError('Schaefer annotation vertex count incorrect')
    lookup={ (x.decode('utf8') if isinstance(x,bytes) else str(x)):j for j,x in enumerate(names)}
    if len(lookup)!=len(names): raise ValueError('Duplicated Schaefer annotation names')
    data=pd.read_csv(root/'analysis'/'stage4a'/'aligned_left_function_and_genes.csv',usecols=['id','name','network'])
    name_index=data.set_index('id').name
    fractions=[]
    for parcelid in ids:
        parcelname=str(name_index.loc[int(parcelid)])
        if parcelname not in lookup: raise ValueError('Parcel missing in Schaefer .annot: '+parcelname)
        mask=(lab==lookup[parcelname]);n=int(mask.sum())
        if n<20: raise ValueError('Too few vertices in Schaefer parcel '+parcelname)
        row={'id':int(parcelid),'name':parcelname,'network':str(data.set_index('id').loc[int(parcelid),'network']),
             'vertices':n,'wang_mapped_fraction':float(np.mean(wang[mask]>0))}
        for key,labels in TIERS.items(): row[key]=float(np.mean(np.isin(wang[mask],labels)))
        row['wang_majority_label']=int(np.bincount(wang[mask],minlength=26).argmax())
        fractions.append(row)
    frac=pd.DataFrame(fractions)
    overall=float(np.mean(np.isin(wang,[1,2,3,4,5,6])))
    visu=frac.network.eq('Vis')
    if (frac[list(TIERS)].sum(axis=1)>1+1e-8).any(): raise ValueError('Wang tier fraction exceeds one')
    if (frac[list(TIERS)].to_numpy().sum()<1e-3): raise ValueError('Almost no Wang atlas overlap; investigate fsaverage alignment')
    if (frac.loc[visu,'wang_mapped_fraction'].mean()<0.05):
        raise ValueError('Unexpectedly low Wang coverage in visual network. Atlas alignment may be wrong.')
    provenance={'atlas':'Wang et al. 2015 maximum-probability visual topographic areas',
                'source_url':WANG_URL,'wang_sha256':sha256(wpath),
                'schaefer_annot':str(apath),'schaefer_annot_sha256':sha256(apath),
                'wang_labels_present':{str(i):int(np.sum(wang==i)) for i in np.unique(wang)},
                'mean_wang_coverage_vis_network':float(frac.loc[visu,'wang_mapped_fraction'].mean()),
                'mean_wang_coverage_all_left_parcels':float(frac.wang_mapped_fraction.mean()),
                'tiers':{k:list(v) for k,v in TIERS.items()},
                'caution':'An independent visual-area atlas, NOT a complete validated ordinal hierarchy across all cortex'}
    return frac,provenance


def make_base(root):
    path=root/'analysis'/'stage4a'/'aligned_left_function_and_genes.csv'
    if not path.exists(): raise FileNotFoundError(path)
    df=pd.read_csv(path).sort_values('id').reset_index(drop=True)
    if len(df)!=100 or not df.hemisphere.eq('L').all() or df.id.duplicated().any():
        raise ValueError('Expected 100 unique left hemisphere Schaefer parcels')
    if GENE not in df: raise ValueError('Candidate CRYZL2P not found')
    if not np.isfinite(df[[GENE,*OUTCOMES]].to_numpy(float)).all():
        raise ValueError('Nonfinite primary phenotype or CRYZL2P group expression')
    centroid=root/'analysis'/'stage4c'/'parcel_visual_phenotypes_and_coordinates.csv'
    if not centroid.exists(): raise FileNotFoundError(centroid)
    xyz=pd.read_csv(centroid).set_index('id').reindex(df.id)[['mni_x','mni_y','mni_z']].to_numpy(float)
    if not np.isfinite(xyz).all(): raise ValueError('Missing coordinates')
    ndum=pd.get_dummies(df.network,prefix='network',drop_first=True,dtype=float)
    standardized=(xyz-xyz.mean(axis=0))/np.maximum(xyz.std(axis=0),1e-12)
    base=np.column_stack((np.ones(len(df)),ndum.to_numpy(float),standardized))
    if np.linalg.matrix_rank(base)<base.shape[1]: raise ValueError('Base nuisance covariates rank-deficient')
    return df,xyz,base,path


def add_wang_controls(base,frac,variance_cutoff=1e-8):
    columns=[]
    extra=[]
    for col in TIERS:
        a=frac[col].to_numpy(float)
        if not np.isfinite(a).all(): raise ValueError('NaN in Wang tier '+col)
        if np.std(a)<variance_cutoff: continue
        z=(a-a.mean())/a.std()
        trial=np.column_stack([base,*extra,z])
        if np.linalg.matrix_rank(trial)==trial.shape[1]:
            extra.append(z)
            columns.append(col)
    if not columns: raise ValueError('No independent Wang atlas covariates; cannot perform comparison')
    new=np.column_stack([base,*extra]);return new,columns


def residual(y,X):
    if np.linalg.matrix_rank(X)!=X.shape[1]:
        raise ValueError('Nuisance design is rank-deficient')
    q=np.linalg.qr(X,mode='reduced')[0]
    return np.asarray(y,float)-q@(q.T@np.asarray(y,float))


def partial_r(y,g,X):
    y=np.asarray(y,float);g=np.asarray(g,float)
    mask=np.isfinite(y)&np.isfinite(g)&np.isfinite(X).all(axis=1)
    ym=y[mask];gm=g[mask];Xm=X[mask]
    if len(ym)<=Xm.shape[1]+10: return np.nan,int(mask.sum())
    yy=residual(ym,Xm);gg=residual(gm,Xm)
    denom=np.linalg.norm(yy)*np.linalg.norm(gg)
    return (float(np.clip(np.dot(yy,gg)/denom,-1,1)) if denom>1e-10 else np.nan),int(mask.sum())


def compute(root,df,xyz,base,enh,frac,out,provenance):
    group=[]
    for phenotype in OUTCOMES:
        yy=df[phenotype].to_numpy(float);gg=df[GENE].to_numpy(float)
        original,n0=partial_r(yy,gg,base)
        adjusted,n1=partial_r(yy,gg,enh)
        group.append({'outcome':phenotype,'gene':GENE,'n_parcels':n1,
                      'r_baseline_Yeo7_XYZ':original,
                      'r_plus_independent_Wang_area_fractions':adjusted,
                      'delta_r':adjusted-original,
                      'label':'posthoc_descriptive_no_p_value'})
    group=pd.DataFrame(group)
    group.to_csv(out/'candidate_group_atlas_control.csv',index=False)
    if abs(group.loc[group.outcome=='unique_clip','r_baseline_Yeo7_XYZ'].iloc[0]-0.4709243756465964)>0.00005:
        raise RuntimeError('Base residual correlation failed to reproduce Stage4C/4H. Check inputs or design.')
    rows=[]
    path=root/'analysis'/'stage4a'/'parcel_by_subject.csv'
    s=pd.read_csv(path)
    for phenotype in OUTCOMES:
        tab=s[s['map']==phenotype].pivot(index='id',columns='subject',values='value').reindex(df.id)
        for sid in [f'subj{i:02d}' for i in range(1,9)]:
            if sid not in tab: raise ValueError('Missing NSD subject '+sid)
            yy=tab[sid].to_numpy(float);g=df[GENE].to_numpy(float)
            r0,n=partial_r(yy,g,base);r1,_=partial_r(yy,g,enh)
            rows.append({'subject':sid,'outcome':phenotype,'n_parcels':n,
                         'r_baseline':r0,'r_plus_Wang':r1,'sign_preserved':bool(r1>0) if phenotype=='unique_clip' and np.isfinite(r1) else None})
    sub=pd.DataFrame(rows)
    sub.to_csv(out/'candidate_subject_atlas_control.csv',index=False)
    donorrows=[]
    cache=root/'analysis'/'stage4h_reliability'/'ahba_donor_expression_cache.npz'
    donor_status='missing_cache'
    if cache.exists():
        with np.load(cache,allow_pickle=False) as dat:
            cg=[str(v) for v in dat['genes']]
            if GENE not in cg: raise ValueError('CRYZL2P missing in Stage4H donor cache')
            original_genes=[str(v) for v in df.columns if v not in META]
            if cg!=original_genes: raise ValueError('Stage4H donor cache gene order mismatch to Stage4A')
            if 'input_sha' not in dat or str(dat['input_sha'].item())!=sha256(root/'analysis'/'stage4a'/'aligned_left_function_and_genes.csv'):
                raise RuntimeError('Stage4H donor cache based on a different input matrix')
            dg=cg.index(GENE);donors=[str(v) for v in dat['donors']]
            for donor in donors:
                g=np.asarray(dat['donor_'+donor][:,dg],float)
                if g.shape!=(100,): raise ValueError('Donor vector wrong parcel dimension')
                for phenotype in OUTCOMES:
                    y=df[phenotype].to_numpy(float)
                    r0,n=partial_r(y,g,base);r1,_=partial_r(y,g,enh)
                    donorrows.append({'donor':donor,'outcome':phenotype,
                                      'n_parcels':n,'r_baseline':r0,'r_plus_Wang':r1,
                                      'sign_preserved':bool(r1>0) if phenotype=='unique_clip' and np.isfinite(r1) else None})
        donor_status='reused_Stage4H_cached_donor_expressions'
    donors=pd.DataFrame(donorrows)
    donors.to_csv(out/'candidate_donor_atlas_control.csv',index=False)
    table=df[['id','name','network',*OUTCOMES,GENE]].merge(frac,on='id',suffixes=('','_atlas'),validate='one_to_one')
    table['mni_x']=xyz[:,0];table['mni_y']=xyz[:,1];table['mni_z']=xyz[:,2]
    table.to_csv(out/'parcel_candidate_and_Wang_atlas.csv',index=False)
    write_figures(out,table,group,sub,donors,base,enh,root)
    clip=group[group.outcome=='unique_clip'].iloc[0]
    report={'status':'COMPLETE_POSTHOC_ATLAS_CONTROL_DESCRIPTIVE','version':VERSION,
            'timestamp_utc':datetime.now(timezone.utc).isoformat(),
            'source_sha256':sha256(root/'analysis'/'stage4a'/'aligned_left_function_and_genes.csv'),
            'n_regions':100,'n_NSD_subjects':8,'n_AHBA_donors':len(donors.donor.unique()) if not donors.empty else 0,
            'gene_fixed_before_analysis':GENE,'primary_outcome':'unique_clip',
            'prior_group_r':float(clip.r_baseline_Yeo7_XYZ),
            'atlas_adjusted_group_r':float(clip.r_plus_independent_Wang_area_fractions),
            'atlas_controls_included':provenance['controls_included'],
            'atlas':provenance,'donor_status':donor_status,
            'NSD_subjects_positive_after_atlas_control':int((sub[sub.outcome=='unique_clip'].r_plus_Wang>0).sum()),
            'AHBA_donors_positive_after_atlas_control':int((donors[donors.outcome=='unique_clip'].r_plus_Wang>0).sum()) if not donors.empty else None,
            'cautions':[
              'POST-HOC descriptive analysis after CRYZL2P was selected; no new confirmatory p or q.',
              'Wang atlas areas are an independent visual topographic map, not a complete linear visual hierarchy.',
              'Non-overlap is coded zero for regional occupancy, not as a measured hierarchy value of zero.',
              'Area fractions only partially control known visual system topography.',
              'No spatially corrected significance is established; Stage4D and 4G spatial BH were non-significant.',
              'All subjects share the same AHBA reference and AHBA donors share NSD group phenotype.',
              'No inference of cell-type specific mechanism or causal gene action.'
            ]}
    save_json(out/'stage4i_report.json',report)
    return report


def write_figures(out,df,group,subjects,donors,base,enh,root):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':'DejaVu Sans','axes.spines.top':False,'axes.spines.right':False,'savefig.dpi':200})
    # 01: parcel centroids (y/z projection; not anatomical cortical surface)
    fig,axes=plt.subplots(1,3,figsize=(15.5,4.9),sharex=True,sharey=True,constrained_layout=True)
    for ax,col in zip(axes,('full','unique_middle','unique_clip')):
        sc=ax.scatter(df.mni_y,df.mni_z,c=df[col],s=26+300*df.wang_mapped_fraction,
                      cmap='coolwarm',linewidths=0.25,edgecolor='#333',alpha=.85)
        fig.colorbar(sc,ax=ax,shrink=.65,label='Held-out model metric')
        ax.set_title(col.replace('unique_','Delta-R2 '))
        ax.set_xlabel('Parcel centroid MNI y (mm)')
    axes[0].set_ylabel('Parcel centroid MNI z (mm)')
    fig.suptitle('NSD functional measures: left hemisphere parcel centroids (not surface plot)')
    fig.savefig(out/'figure_01_functional_parcel_centroids.png',bbox_inches='tight');plt.close(fig)
    # 02: scatter residuals with before/after Wang atlas
    fig,axes=plt.subplots(1,2,figsize=(11,4.8),constrained_layout=True)
    for ax,X,label in zip(axes,[base,enh],['Yeo7 + MNI XYZ','Yeo7 + MNI XYZ + independent Wang areas']):
        yy=residual(df.unique_clip.to_numpy(float),X)
        gg=residual(df[GENE].to_numpy(float),X)
        r=float(np.corrcoef(yy,gg)[0,1]);
        ax.scatter(gg,yy,c=np.where(df.network.eq('Vis'),'#B85D3C','#477AB5'),s=28,alpha=.75)
        z=np.polyfit(gg,yy,1)
        xx=np.linspace(gg.min(),gg.max(),100);ax.plot(xx,np.polyval(z,xx),color='#333')
        ax.set_title(f'{label}\nr={r:.3f}  (descriptive)')
        ax.set_xlabel('Residual CRYZL2P expression');ax.set_ylabel('Residual CLIP delta-R2')
    fig.suptitle('Fixed gene–phenotype association before/after visual-area atlas controls')
    fig.savefig(out/'figure_02_CRYZL2P_atlas_control.png',bbox_inches='tight');plt.close(fig)
    # 03: subject and donor stability
    fig,axes=plt.subplots(1,2,figsize=(12,4.7),constrained_layout=True)
    for ax,frame,col,title in [(axes[0],subjects,'subject','8 NSD subjects'),(axes[1],donors,'donor','6 AHBA donors')]:
        sub=frame[frame.outcome=='unique_clip'] if not frame.empty else pd.DataFrame()
        if sub.empty:
            ax.text(.5,.5,'Donor cache unavailable',ha='center',va='center',transform=ax.transAxes)
            continue
        x=np.arange(len(sub)); w=.34
        ax.bar(x-w/2,sub.r_baseline,width=w,label='Original',color='#6d8ba3')
        ax.bar(x+w/2,sub.r_plus_Wang,width=w,label='Wang-adjusted',color='#b78052')
        ax.axhline(0,color='black',linewidth=.8)
        ax.set_xticks(x,sub[col].astype(str).tolist(),rotation=35,ha='right')
        ax.set_ylim(min(-.15,sub[['r_baseline','r_plus_Wang']].min().min()-.04),max(.6,sub[['r_baseline','r_plus_Wang']].max().max()+.04))
        ax.set_title(title);ax.set_ylabel('Partial r (descriptive)')
        ax.legend(fontsize=8)
    fig.suptitle('CRYZL2P / CLIP relation: stability under independent visual-area controls')
    fig.savefig(out/'figure_03_subject_donor_stability.png',bbox_inches='tight');plt.close(fig)
    # 04: contrast 18 known pathways, not a new FDR analysis
    prior=root/'analysis'/'stage4g_spatial_gsea'/'previous_CLIP_18_pathways_spatial_comparison.csv'
    if prior.exists():
        a=pd.read_csv(prior).sort_values('previous_GSEApy_FDR_q_EXPLORATORY').head(18)
        fig,ax=plt.subplots(figsize=(11.5,6.8),constrained_layout=True)
        yy=np.arange(len(a));
        names=[k.split('__',1)[-1].split(' (GO:')[0][:47] for k in a.gene_set]
        p=a['previous_GSEApy_FDR_q_EXPLORATORY'].clip(lower=1e-8)
        q=a['q_spatial_ES_BH_within_outcome'].clip(lower=1e-8)
        ax.scatter(-np.log10(p),yy,color='#477AB5',label='Conventional GSEA BH q',s=35)
        ax.scatter(-np.log10(q),yy,color='#C17C54',label='Spatial GSEA BH q',s=35)
        ax.axvline(-np.log10(.05),color='black',linestyle='--',linewidth=1,label='q=0.05')
        ax.set_yticks(yy,names);ax.invert_yaxis();ax.set_xlabel('-log10(q)')
        ax.legend(loc='upper right',fontsize=8)
        ax.set_title('Previously selected 18 CLIP pathways: conventional vs spatial BH')
        fig.savefig(out/'figure_04_GSEA_spatial_comparison.png',bbox_inches='tight');plt.close(fig)


def cortical_optional(root,out,df):
    try:
        from nibabel.freesurfer.io import read_annot,read_geometry
        from nilearn.plotting import plot_surf_stat_map
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        ann=root/'atlases'/'schaefer2018_fsaverage'/SCHA_FILENAME
        surf=root/'nsddata'/'freesurfer'/'fsaverage'/'surf'/'lh.inflated'
        if not surf.exists():
            print('Cortical figure skipped (missing fsaverage lh.inflated):',surf)
            return 'missing_lh.inflated'
        labs,_,names=read_annot(str(ann),orig_ids=False)
        idx={v.decode('utf8') if isinstance(v,bytes) else str(v):i for i,v in enumerate(names)}
        coords,faces=read_geometry(str(surf))
        for col in ('full','unique_middle','unique_clip'):
            vertex=np.full(len(labs),np.nan,dtype=float)
            for z in df.itertuples():
                vertex[labs==idx[z.name]]=float(getattr(z,col))
            fig=plt.figure(figsize=(10,6))
            plot_surf_stat_map((coords,faces),vertex,hemi='left',view='lateral',
                               colorbar=True,figure=fig,title=f'NSD {col} (left fsaverage)',bg_map=None)
            fig.savefig(out/f'figure_05_cortex_lh_{col}.png',dpi=180,bbox_inches='tight')
            plt.close(fig)
        return 'rendered_lateral_fsaverage'
    except Exception as exc:
        warnings.warn('Optional cortical map rendering unavailable: '+repr(exc))
        return 'optional_failed_'+str(exc)[:200]


def self_test():
    rng=np.random.default_rng(314159)
    n=100
    x=np.column_stack([np.ones(n),rng.normal(size=(n,9))]);w=rng.random(size=(n,3))
    # bound tier sum ≤ 1, and no invalid rank
    w/=np.maximum(w.sum(axis=1,keepdims=True),1.1)
    F=pd.DataFrame(w,columns=list(TIERS));b,cols=add_wang_controls(x,F)
    assert len(cols)==3 and b.shape==(100,13)
    z=rng.normal(size=n);y=2*z+x@rng.normal(size=10)+rng.normal(size=n)*.1
    r,k=partial_r(y,z,x)
    assert k==n and .98<r<=1
    ym=y.copy();ym[:5]=np.nan;r2,k=partial_r(ym,z,x)
    assert np.isfinite(r2) and k==n-5
    print('SELF-TEST PASS: independent atlas controls, partial r, NaN-safe donor subset')


def main():
    pa=argparse.ArgumentParser(description=__doc__)
    pa.add_argument('--root',default='.',help='NSD root; run from ./results')
    pa.add_argument('--self-test',action='store_true')
    pa.add_argument('--cortex',action='store_true',help='Optional expensive true fsaverage surface maps')
    args=pa.parse_args()
    if args.self_test: self_test();return
    root=Path(args.root).expanduser().resolve();out=root/'analysis'/'stage4i_atlas_control'
    out.mkdir(parents=True,exist_ok=True)
    df,xyz,base,source=make_base(root)
    fractions,provenance=get_wang_overlaps(root,df.id.to_numpy(dtype=int))
    fractions.to_csv(out/'Wang2015_fraction_per_Schaefer_parcel.csv',index=False)
    enhanced,cols=add_wang_controls(base,fractions)
    provenance['controls_included']=cols
    print('Wang atlas fraction controls:',cols,flush=True)
    print('Tier occupancy in visual parcels:',fractions[fractions.network=='Vis'][list(TIERS)].mean().round(3).to_dict(),flush=True)
    report=compute(root,df,xyz,base,enhanced,fractions,out,provenance)
    if args.cortex:
        status=cortical_optional(root,out,df)
        report['optional_cortical_plot_status']=status
        save_json(out/'stage4i_report.json',report)
    print('DONE: ',out)
    print('CRYZL2P x CLIP original partial r:',round(report['prior_group_r'],4))
    print('With independent Wang area fractions:',round(report['atlas_adjusted_group_r'],4))
    print('Please upload stage4i_report.json, candidate_group_atlas_control.csv and candidate_subject_atlas_control.csv')


if __name__=='__main__':main()
