"""Spatial tests and transfer scores from a completed NOD report. Run as a command-line script."""
import os,zipfile,json
from pathlib import Path
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'): os.environ[k]='1'
import numpy as np,pandas as pd
import argparse
if not __debug__:
    raise RuntimeError("Run without Python optimization to retain input checks.")
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--root", type=Path, default=Path("data/nsd/NOD"))
parser.add_argument("--report", type=Path)
args = parser.parse_args()
home = args.root.parent / "newresult"
out = args.root / "inference6"
out.mkdir(exist_ok=True,parents=True)
z = zipfile.ZipFile(args.report or args.root / "results_stage6/NOD_stage6_review.zip")
assert z.testzip() is None
def get(k): return pd.read_csv(z.open(k+'.csv'))
def save(k,x): pd.DataFrame(x).to_csv(out/(k+'.csv'),encoding='utf-8-sig',index=False)
B = 9999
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
status=json.load(z.open('status.json'))
assert status['complete'] and len(status['subjects'])==9 and status['n_permutations']==999
s=get('splits')
assert len(s)==200 and not s.duplicated(['fold','session','run']).any()
assert s[s.role=='test'].groupby(['session','run']).size().eq(1).sum()==40
for _,r in s.groupby(['fold','session']):
    assert r.role.value_counts().to_dict()=={'train':7,'test':2,'validation':1}
r=get('reproduction')
assert len(r)==18 and r.max_r2_change.max()==r.n_mask_change.max()==0 and r.split_error.max()<1e-10
p=get('parcels')
assert len(p)==9000 and not p.duplicated(['variant','subject','atlas','id']).any()
by=['variant','atlas','id']
g=p[p.subject=='group'].set_index(by).sort_index()
b=p[p.subject!='group'].groupby(by)
assert b.size().eq(9).all()
np.testing.assert_array_equal(g.n_rhi,b.rhi.count())
np.testing.assert_allclose(g.rhi,b.rhi.mean().where(b.rhi.count()>=5),equal_nan=True)
for col in ['full_r2','coverage','full_r']:
    np.testing.assert_allclose(g[col],b[col].mean(),atol=1e-10,equal_nan=True)
s=get('summary')
assert len(s)==180
for _,line in s.iterrows():
    h=p[(p.subject==line.subject)&(p.atlas==line.atlas)&(p.variant==line.variant)&(p.nsd_fixed==1)]
    if line.region!='fixed': h=h[h.no12==int(line.region=='no_V1V2')]
    assert len(h)==line.n_parcels and h.rhi.count()==line.n_rhi
    np.testing.assert_allclose(h.full_r2.mean(),line.mean_r2,atol=1e-9)
    if line.n_rhi>=10: np.testing.assert_allclose(h.rhi.corr(h.nsd_rhi),line.r_nsd,atol=1e-9)
save('group',s[s.subject=='group'])
draws=get('draws')
tests=get('permutation')
for i,t in tests.iterrows():
    w=draws[(draws.variant==t.variant)&(draws.atlas==t.atlas)&(draws.region==t.region)].set_index('draw').sort_index()
    np.testing.assert_array_equal(w.index,np.arange(1000))
    for k in ('r','mean_r2','mean_coverage','n'):
        obs=w.loc[0,k]
        null=w.loc[1:,k].dropna()
        assert len(null)==t[k+'_null_n']
        np.testing.assert_allclose(obs,t[k],equal_nan=True)
        if k=='r': obs,null=abs(obs),null.abs()
        if len(null)>=99 and np.isfinite(obs):
            val=(1+(null>=obs-1e-12).sum())/(1+len(null))
            np.testing.assert_allclose(val,t[k+('_p_conditional' if k=='r' else '_p_upper')])
for v in ('first10','nonoverlap'):
    ix=(tests.variant==v)&(tests.region=='fixed')
    tests.loc[ix,'holm2']=holm(tests.loc[ix,'r_p_conditional'].values)
ix=tests.region=='fixed'
tests.loc[ix,'holm4']=holm(tests.loc[ix,'r_p_conditional'].values)
save('COCO_checks',tests)
st=get('stability')
key=['atlas','variant','region']
u=st.groupby(key+['subject']).mean(numeric_only=True).reset_index()
save('stability',u.groupby(key).mean(numeric_only=True).reset_index())
save('folds',st[st.variant=='imagenet'].groupby(key+['split']).mean(numeric_only=True).reset_index())
mat=[]; results=[]; transfer=[]; indiv=[]; pairs=[]; maps=[]
for a in [400,200]:
    ref=pd.read_csv(home/f'reference/ref{a}.csv').set_index('id')
    with np.load(home/f'reference/geo{a}.npz') as geo:
        np.testing.assert_array_equal(geo['ids'],ref.index)
        d=geo['d'].astype(float)
    t=g.loc[('imagenet',a)].loc[ref.index].copy()
    np.testing.assert_allclose(t.nsd_rhi,ref.nsd_rhi,equal_nan=True)
    assert (t.name==ref.name).all() and (t.nsd_fixed==ref.included).all()
    t=t.join(ref.drop(columns=['name','nsd_rhi','n_rhi']))
    assert ((t.no12==1)==(t.wang_V1V2_frac==0))[t.included].all()
    for v in ['first10','nonoverlap']: t[v]=g.loc[(v,a)].rhi
    valid=t.included&t.rhi.notna()
    no=t.no12==1
    vis=t.network=='Vis'
    maps.append(t[valid].assign(atlas=a).reset_index())
    subs=p[(p.atlas==a)&(p.variant=='imagenet')&(p.subject!='group')].pivot(index='id',columns='subject',values='rhi').loc[t.index]
    for label,mask in {'available':valid,'no12':valid&no,'no14':valid&no&(t.wang_V3hV4_frac==0),
                       'Vis':valid&vis,'Vis_no12':valid&vis&no,'nonVis':valid&~vis,'nonVis_no12':valid&~vis&no,
                       'all9':valid&(t.n_rhi==9),'atleast7':valid&(t.n_rhi>=7)}.items():
        q=t[mask]
        n=len(q)
        if n<3: continue
        y=q.rhi.values
        x=q.nsd_rhi.values
        ids=dict(atlas=a,subset=label,n=n)
        mat.append(dict(**ids,n_vis=int((q.network=='Vis').sum()),r=corr(x,y),rho=corr(q.rhi.rank(),q.nsd_rhi.rank()),
            r_pc1=corr(y,q.pc1),mean_encoding_R2=q.full_r2.mean(),median_coverage=q.coverage.median(),
            rmse=np.sqrt(np.mean((y-x)**2)),mean_nsd=x.mean(),mean_nod=y.mean(),
            min_delete_one=min(corr(np.delete(x,k),np.delete(y,k)) for k in range(n))))
        if label not in ('available','no12','no14'): continue
        dist=d[np.ix_(mask.values,mask.values)]
        controls={'raw':np.ones((n,1)),'anatomy':np.c_[np.ones(n),q.hcps1200_myelinmap,q.hcps1200_thickness,q.hill2010_evoexp],
                  'visual_network':np.c_[np.ones(n),(q.network=='Vis').astype(int)]}
        for ctrl,c in controls.items():
            for key in ['nsd_rhi','pc1']:
                results.append(dict(**ids,reference=key,controls=ctrl,**spatial(y,q[key].values,c,dist)))
        base=score(y,q.adjusted_base)
        aug=score(y,q.adjusted_pls123)
        transfer.append(dict(**ids,base_r2=base,augmented_r2=aug,delta=aug-base,genes_only_r2=score(y,q.genes_only_pls123),
                             r_augmented=corr(y,q.adjusted_pls123)))
        for v in ['first10','nonoverlap']:
            u=q.dropna(subset=[v])
            pairs.append(dict(atlas=a,subset=label,COCO=v,n=len(u),r_ImageNet_NSD=corr(u.rhi,u.nsd_rhi),
              r_COCO_NSD=corr(u[v],u.nsd_rhi),r_ImageNet_COCO=corr(u.rhi,u[v]),
              ImageNet_base=score(u.rhi,u.adjusted_base),ImageNet_PLS=score(u.rhi,u.adjusted_pls123),
              COCO_base=score(u[v],u.adjusted_base),COCO_PLS=score(u[v],u.adjusted_pls123)))
        for col in subs:
            other=subs.drop(columns=col)
            block=t.included if label=='available' else t.included&no
            if label=='no14': block=block&(t.wang_V3hV4_frac==0)
            lo=block&(other.count(axis=1)>=5)
            own=block&subs[col].notna()
            indiv.append(dict(atlas=a,subset=label,subject=col,n=own.sum(),r=corr(subs.loc[own,col],t.nsd_rhi[own]) if own.sum()>=10 else np.nan,
              loo_n=lo.sum(),loo_r=corr(other.mean(axis=1)[lo],t.nsd_rhi[lo])))
df=pd.DataFrame(results)
m=(df.subset=='available')&(df.controls=='raw')
for k in ('inverse','local'):df.loc[m,'holm4_'+k]=holm(df.loc[m,'p_'+k].values)
for name,table in [('ImageNet',mat),('spatial',df),('transfer',transfer),('individual',indiv),('same_parcels',pairs),('maps',pd.concat(maps))]:
    save(name,table)
print(pd.DataFrame(mat).round(4).to_string(index=False))
print(df.round(5).to_string(index=False))
print(pd.DataFrame(transfer).round(4).to_string(index=False))
print(pd.DataFrame(indiv).groupby(['atlas','subset'])[['r','loo_r']].agg(['min','max','median','count']).round(4))

z.close()
