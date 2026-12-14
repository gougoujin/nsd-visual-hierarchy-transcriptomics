"""Spatial tests and transfer scores from a completed NOD report. Run as a command-line script."""
from pathlib import Path
import os, sys, zipfile
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[key] = '1'
import numpy as np
import pandas as pd
import argparse
if not __debug__:
    raise RuntimeError("Run without Python optimization to retain input checks.")
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--root", type=Path, default=Path("data/nsd/NOD"))
parser.add_argument("--report", type=Path)
args = parser.parse_args()
home = args.root.parent / "newresult"
out = args.root / "inference5"
out.mkdir(exist_ok=True,parents=True)
source = zipfile.ZipFile(args.report or args.root / "results_v1/full/NOD_review.zip")
B = 9999
def get(label):
    with source.open('reports/'+label+'.csv') as f:
        return pd.read_csv(f)
def corr(x,y):
    return np.corrcoef(x,y)[0,1] if len(x)>=3 else np.nan
def score(y,p):
    return 1-((y-p)**2).sum()/((y-y.mean())**2).sum()
def spatial(y,x,c,d):
    # Both maps residualized in the same fixed sample. In the Moran eigenbasis,
    # sign flipping the NOD coefficients preserves norm and spatial quadratic form.
    assert np.isfinite(np.column_stack([x,y,c,d])).all()
    assert np.linalg.matrix_rank(c)==c.shape[1]
    u=np.linalg.qr(c,mode='complete')[0][:,c.shape[1]:]
    a,b=u.T@y,u.T@x
    a,b=a/np.linalg.norm(a),b/np.linalg.norm(b)
    obs=a@b
    tests=dict(r=obs)
    if len(y)<20: return tests
    signs=np.random.default_rng(20261103).choice([-1.,1.],(len(a),B))
    for tag,w in [('inverse',1/(d+np.eye(len(d)))),('local',np.exp(-d/np.median(np.sort(d,axis=1)[:,5])))]:
        np.fill_diagonal(w,0.)
        m=u.T@w@u
        eig,v=np.linalg.eigh(m)
        coeff=v.T@a
        np.testing.assert_allclose((coeff**2)@eig,a@m@a,atol=1e-9)
        products=coeff*(v.T@b)
        np.testing.assert_allclose(products.sum(),obs,atol=1e-9)
        tests['p_'+tag]=(1+np.count_nonzero(abs(products@signs)>=abs(obs)-1e-12))/(B+1)
    return tests
def holm(p):
    i=np.argsort(p)
    q=np.maximum.accumulate(p[i]*np.arange(len(p),0,-1))
    return np.minimum(1,q[np.argsort(i)])
results=[]; individ=[]; spatial_rows=[]; transfer=[]; maps=[]
for a in [400,200]:
    ref=pd.read_csv(home/f'reference/ref{a}.csv').set_index('id')
    with np.load(home/f'reference/geo{a}.npz') as geo:
        np.testing.assert_array_equal(ref.index,geo['ids'])
        d=geo['d'].astype(float)
    np.testing.assert_allclose(d,d.T,atol=1e-5)
    g=get(f'group_{a}')
    subjects=get(f'parcels_{a}')
    assert not subjects.duplicated(['subject','id','variant']).any()
    assert not g.duplicated(['variant','id']).any()
    group={}
    for v,t in g.groupby('variant'):
        t=t.set_index('id').loc[ref.index]
        assert (ref.name==t.name).all() and (ref.included==t.nsd_fixed).all()
        for key in ['nsd_rhi','nsd_full_r2']:
            np.testing.assert_allclose(t[key],ref[key],atol=1e-10,equal_nan=True)
        s=subjects[subjects.variant==v]
        assert s.subject.nunique()==9 and len(s)==9*len(t)
        assert (s.name.to_numpy()==ref.loc[s.id,'name'].to_numpy()).all()
        by=s.groupby('id')
        np.testing.assert_array_equal(by.rhi.count().loc[t.index],t.n_subjects)
        for key in ['full_r2','rhi','rhi_unthresholded','ncsnr_est','full_r']:
            np.testing.assert_allclose(by[key].mean().loc[t.index],t[key],atol=1e-9,equal_nan=True)
        t=t.join(ref.drop(columns=['name','nsd_rhi','nsd_full_r2']))
        t['mean_coverage']=by.coverage.mean()
        t['valid']=t.included & (t.n_subjects>=5) & t.rhi.notna()
        t['no12']=(t.wang_V1V2_frac==0)
        maps.append(t.assign(atlas=a).reset_index())
        group[v]=t
        for sub,h in s.groupby('subject'):
            h=h.set_index('id').loc[ref[ref.included].index]
            z=h.dropna(subset=['rhi'])
            leave=by.rhi.sum()-h.rhi.fillna(0)
            n=t.n_subjects-h.rhi.notna().astype(int)
            mask=t.included & (n>=5)
            individ.append(dict(atlas=a,variant=v,subject=sub,n=len(z),r=corr(ref.loc[z.index,'nsd_rhi'],z.rhi),
                median_encoding_r2=h.full_r2.median(),median_coverage=h.coverage.median(),
                leave_out_n=mask.sum(),leave_out_r=corr(t.nsd_rhi[mask],leave[mask]/n[mask])))
    common=group['first10'].valid & group['nonoverlap'].valid
    for v,t in group.items():
        vld=t.valid
        sets={'valid':vld,'no_V1V2':vld&t.no12,'no_V1_to_hV4':vld&t.no12&(t.wang_V3hV4_frac==0),
              'positive_R2':vld&(t.full_r2>0),'R2_ge_02':vld&(t.full_r2>=.02),
              'all9':vld&(t.n_subjects==9),'unthresholded':t.included&t.rhi_unthresholded.notna()}
        if v in ['first10','nonoverlap']: sets['same_parcels']=common
        for label,mask in sets.items():
            z=t[mask]
            y=z['rhi_unthresholded' if label=='unthresholded' else 'rhi'].to_numpy()
            x=z.nsd_rhi.to_numpy()
            ids=dict(atlas=a,variant=v,subset=label,n=len(z))
            r=corr(y,x)
            results.append(dict(**ids,nsd_fixed=t.included.sum(),r=r,r_pc1=corr(y,z.pc1),
              rank_r=corr(pd.Series(y).rank(),z.nsd_rhi.rank()),n_positive=(z.full_r2>0).sum(),
              n_ge_02=(z.full_r2>=.02).sum(),median_encoding_r2=z.full_r2.median(),
              median_encoding_r=z.full_r.median(),median_mean_coverage=z.mean_coverage.median(),
              mean_NSD=x.mean(),mean_NOD=y.mean(),sd_NSD=x.std(),sd_NOD=y.std()))
            if label=='valid':
                old=get('parcel_summary').query("atlas==@a and variant==@v").iloc[0]
                assert old.valid_n==len(y) and old.fixed_n==t.included.sum() and abs(old.r-r)<1e-10
            if label not in ['valid','no_V1V2','same_parcels','unthresholded']: continue
            if label!='unthresholded':
                base=score(y,z.adjusted_base)
                aug=score(y,z.adjusted_pls123)
                transfer.append(dict(**ids,base_r2=base,augmented_r2=aug,delta=aug-base,
                    base_r=corr(y,z.adjusted_base),augmented_r=corr(y,z.adjusted_pls123),
                    genes_only_r2=score(y,z.genes_only_pls123),genes_only_r=corr(y,z.genes_only_pls123),
                    mean_predicted=z.adjusted_pls123.mean(),mean_observed=y.mean()))
            if v not in ['first10','nonoverlap']: continue
            dist=d[np.ix_(mask.to_numpy(),mask.to_numpy())]
            controls={'raw':np.ones((len(y),1))}
            if label=='valid':
                controls['anatomy_NOD_snr']=np.column_stack([np.ones(len(y)),z.ncsnr_est,
                    z.hcps1200_myelinmap,z.hcps1200_thickness,z.hill2010_evoexp])
            for cov,c in controls.items():
                for key in ['nsd_rhi','pc1']:
                    spatial_rows.append(dict(**ids,reference=key,controls=cov,**spatial(y,z[key].to_numpy(),c,dist)))
tests=pd.DataFrame(spatial_rows)
main=(tests.variant=='first10')&(tests.subset=='valid')&(tests.controls=='raw')
assert main.sum()==4
for tag in ['inverse','local']:
    tests.loc[main,'holm_'+tag]=holm(tests.loc[main,'p_'+tag].to_numpy())
for name,df in [('summary',pd.DataFrame(results)),('spatial',tests),('transfer',pd.DataFrame(transfer)),
                ('subjects',pd.DataFrame(individ)),('parcels',pd.concat(maps))]:
    df.to_csv(out/(name+'.csv'),index=False,encoding='utf-8-sig')
print(tests[main].round(5).to_string(index=False))
from itertools import combinations
reliability=[]
for a in [400,200]:
    t=pd.concat(maps)
    for variant in ['first10','nonoverlap']:
        z=t[(t.atlas==a)&(t.variant==variant)&t.valid].set_index('id')
        frame=get(f'parcels_{a}')
        mat=frame[frame.variant==variant].pivot(index='id',columns='subject',values='rhi').loc[z.index]
        for comb in combinations(mat.columns,4):
            left=mat[list(comb)]
            right=mat.drop(columns=list(comb))
            keep=(left.count(axis=1)>=2)&(right.count(axis=1)>=2)
            for label,m in [('valid',keep),('no_V1V2',keep&z.no12)]:
                reliability.append(dict(atlas=a,variant=variant,subset=label,group4=','.join(comb),n=m.sum(),
                    r=corr(left.mean(axis=1)[m],right.mean(axis=1)[m])))
reliability=pd.DataFrame(reliability)
reliability.to_csv(out/'split_subjects.csv',index=False,encoding='utf-8-sig')
print(reliability.groupby(['atlas','variant','subset'])[['r','n']].median())

source.close()
