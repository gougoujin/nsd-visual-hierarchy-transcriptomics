# -*- coding: utf-8 -*-
"""NOD ImageNet fivefold encoding and COCO label permutations."""
import os, sys, argparse, zipfile, hashlib, json
from pathlib import Path
from collections import defaultdict
import numpy as np
import torch, sklearn
from sklearn.decomposition import PCA
from tqdm import tqdm
try:
    import NOD_pipeline_v11 as d
except ModuleNotFoundError as exc:
    if exc.name=="NOD_pipeline_v11":
        raise SystemExit("Put NOD_stage6.py next to NOD_pipeline_v11.py")
    raise
d.PCA, d.torch = PCA, torch
check=d.require
SEED=d.SEED
ATLAS=(400,200)
SESS=[f'imagenet{i:02}' for i in range(1,5)]
ORDER=[(s,r) for s in SESS for r in range(1,11)]
COCO=[('coco',r) for r in range(1,11)]
ALPHA=10.**np.arange(-2.,2.01,.5)
GRID=d.make_simplex_grid(3)
def save(path,**kw):
    tmp=path.with_suffix('.tmp.npz')
    np.savez(tmp,**kw)
    tmp.replace(path)
def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
def avg(x,axis=0,min_n=1):
    n=np.isfinite(x).sum(axis=axis)
    return np.nansum(x,axis=axis)/np.where(n>=min_n,n,np.nan)
def corr(x,y,min_n=10):
    ok=np.isfinite(x)&np.isfinite(y)
    if ok.sum()<min_n or np.ptp(x[ok])==0 or np.ptp(y[ok])==0: return np.nan
    return float(np.corrcoef(x[ok],y[ok])[0,1])
def folds():
    # Each session has two held-out runs per fold. One further run for tuning.
    rng=np.random.default_rng(SEED+61)
    order=np.array([rng.permutation(10) for _ in SESS])
    out=[]
    for j in range(5):
        split=np.zeros((4,10),int)
        for i,seq in enumerate(order):
            split[i,seq[2*j:2*j+2]]=2
            split[i,seq[(2*j+2)%10]]=1
        out.append(np.repeat(split.ravel(),100))
    check(np.all((np.array(out)==2).sum(0)==1),'Bad outer fold partition')
    return out
class Atlas:
    def __init__(self,nsd,src,verts,a):
        self.a=a
        f=nsd/'newresult'/f'stage4a_schaefer{a}'/'functional_all_parcels.csv'
        rows=[r for r in d.table(f) if r['hemisphere']=='L']
        rel=Path('atlases/schaefer2018_fslr32k')/f'Schaefer2018_{a}Parcels_7Networks_order.dlabel.nii'
        atlas=next((x/rel for x in [nsd/'newresult',nsd] if (x/rel).exists()),None)
        check(atlas is not None,f'Missing {rel}')
        lookup={r['name'].strip():int(r['id']) for r in rows}
        labels=d.parse_cifti2_dlabel_lh_pure_python(atlas,lookup)[verts]
        self.ids=np.array([int(r['id']) for r in rows])
        self.names=[r['name'] for r in rows]
        check(len(set(self.ids))==len(rows) and self.ids.min()>0,'Bad parcel IDs')
        self.labels=labels.astype(int)
        self.size=int(max(labels.max(),self.ids.max()))+1
        self.n=np.bincount(self.labels,minlength=self.size)[self.ids]
        self.ref=src/'reports'/f'group_{a}.csv'
        ref={int(r['id']):r for r in d.table(self.ref) if r['variant']=='first10'}
        check(all(ref[k]['name']==r['name'] for k,r in zip(self.ids,rows)),'NSD atlas mismatch')
        self.x=np.array([float(ref[i]['nsd_rhi'] or 'nan') for i in self.ids])
        np.testing.assert_allclose(self.x,[float(r['rhi'] or 'nan') for r in rows],equal_nan=True,atol=1e-9)
        fixed=np.array([int(ref[i]['nsd_fixed'])==1 for i in self.ids])
        frac=np.array([float(r['wang_V1V2_frac'] or 'nan') for r in rows])
        check(np.isfinite(frac[fixed]).all() and np.isfinite(self.x[fixed]).all(),'Bad Wang/NSD reference')
        self.masks={'fixed':fixed,'no_V1V2':fixed&(frac==0),'V1V2_overlap':fixed&(frac>0)}
        self.signature=[digest(p) for p in (atlas,f,self.ref)]
    def pool(self,v,minimum=.20):
        # Apply the v1.1 subject-parcel rule, separately for every draw.
        good=np.isfinite(v)
        count=np.bincount(self.labels,weights=good.astype(float),minlength=self.size)[self.ids]
        total=np.bincount(self.labels,weights=np.where(good,v,0.),minlength=self.size)[self.ids]
        cov=count/np.maximum(1,self.n)
        return total/np.where((count>=5)&(cov>=minimum),count,np.nan),cov
    def metrics(self,r2,rhi,r=None):
        h,c=self.pool(rhi,.05)
        vals=[self.pool(r2)[0],h,c]
        if r is not None: vals.append(self.pool(r)[0])
        return np.stack(vals)

def design_fit(arrays,ids,raw,split,device,choices=None):
    # Validation and outer test rows never enter PCA or session scaling.
    x,sl,_=d.build_block_design(arrays,ids,split,{k:128 for k in d.DIMS},SEED)
    dims=[len(sl[k]) for k in d.DIMS]
    m=raw.shape[1]
    valid=np.ones(m,bool)
    xy=np.zeros((2,x.shape[1],m),np.float32)
    y2=np.zeros(m,np.float64)
    targets=[]
    for j in range(4):
        q=slice(j*1000,(j+1)*1000)
        s=split[q]
        tr,va=s==0,s==1
        y=raw[q].copy()
        mu=y[tr].mean(0,dtype=np.float64).astype('f4')
        sd=y[tr].std(0,dtype=np.float64).astype('f4')
        valid &= sd>=1e-5
        y-=mu
        y/=np.where(sd>=1e-5,sd,1.)
        xy[0]+=x[q][tr].T@y[tr]
        xy[1]+=x[q][va].T@y[va]
        y2+=(y[va]**2).sum(0,dtype=np.float64)
        if choices is None: targets.append(y[s==2])
    tr,va,te=[x[split==i] for i in range(3)]
    aa=tr.astype(float).T@tr
    bb=va.astype(float).T@va
    if choices is None:
        p,idx=d._solve_banded_grid_gpu(aa,bb,*xy,y2,te,dims,ALPHA,GRID,len(tr),len(va),device)
        check(np.isfinite(p).all(),'Invalid ImageNet predictions')
        return p,np.concatenate(targets),valid,idx
    # Frozen COCO choices from the earlier ImageNet validation. Reproduce the v1.1 refit.
    check(choices.shape==(m,) and choices.min()>=0 and choices.max()<len(GRID)*len(ALPHA),'Invalid saved choices')
    gpu=lambda a:torch.from_numpy(a).to(device)
    mat=gpu(aa+bb)
    rhs=gpu(xy[0])+gpu(xy[1])
    xt=gpu(te)
    labels=gpu(choices)
    pred=torch.empty((3,len(te),m),device=device,dtype=torch.float32)
    edges=np.cumsum([0]+dims)
    for k in np.unique(choices):
        i,j=divmod(int(k),len(ALPHA))
        pen=ALPHA[j]*(len(tr)+len(va))/np.repeat(GRID[i],dims)
        a=mat.clone()
        a.diagonal().add_(gpu(pen))
        select=labels==int(k)
        w=torch.cholesky_inverse(torch.linalg.cholesky(a)).float()@rhs[:,select]
        for b in range(3):
            q=slice(edges[b],edges[b+1])
            pred[b][:,select]=xt[:,q]@w[q]
    return pred.cpu().numpy(),valid

def moments(p,y):
    # Center predictions and targets within each held-out ImageNet run.
    # Each test response enters scoring only. Pool sums of squares over runs.
    ans=np.zeros((7,y.shape[1]),float)
    for start in range(0,len(y),100):
        u=y[start:start+100].astype(float)
        v=p[:,start:start+100].astype(float)
        u-=u.mean(0)
        v-=v.mean(1,keepdims=True)
        f=v.sum(0)
        ans[0]+=(u*u).sum(0)
        ans[1]+=(f*f).sum(0)
        ans[2]+=(u*f).sum(0)
        ans[3]+=((u-f)**2).sum(0)
        ans[4:]+=((2*u-f)*v).sum(1)
    return ans
def score(m,ok):
    den=np.maximum(m[0],1e-10)
    ok=ok&(m[0]>1e-10)
    r2=1-m[3]/den
    r=m[2]/np.sqrt(np.maximum(m[1]*den,1e-30))
    r[m[1]<=1e-16]=np.nan
    split=m[4:]/den
    np.testing.assert_allclose(split.sum(0)[ok],r2[ok],atol=1e-8)
    pos=split.clip(min=0)
    mass=pos.sum(0)
    h=(pos[1]+2*pos[2])/np.where((mass>1e-4)&(r2>=.01),mass,np.nan)
    return [np.where(ok,v,np.nan) for v in (r2,h,r)]
def permute(pred,y,valid,atlases,B,batch,device,seed):
    # Same permutation for all vertices, repeats and subjects, within one image set.
    # Permuting the mean response is equivalent to permuting all repeats jointly.
    t=lambda x:torch.as_tensor(x,dtype=torch.float64,device=device)
    v=t(pred)
    v-=v.mean(1,keepdim=True)
    z=t(y)
    z-=z.mean(0)
    ss=(z*z).sum(0)
    ok=torch.as_tensor(valid,device=device)&(ss>1e-10)
    cost=(v*v.sum(0)).sum(1)
    rng=np.random.default_rng(seed)
    ix=np.vstack([np.arange(len(y))]+[rng.permutation(len(y)) for _ in range(B)])
    values={str(a.a):np.empty((B+1,3,len(a.ids))) for a in atlases}
    for start in tqdm(range(0,B+1,batch),desc=f'COCO {len(y)} labels'):
        shuffled=z[torch.as_tensor(ix[start:start+batch],device=device,dtype=torch.long)]
        split=torch.stack([(shuffled*q).sum(1) for q in v],dim=1)
        split=(2*split-cost)/ss.clamp_min(1e-10)
        r2=split.sum(1).masked_fill(~ok,float('nan'))
        pos=split.clamp_min(0)
        mass=pos.sum(1)
        h=((pos[:,1]+2*pos[:,2])/mass.clamp_min(1e-10)).masked_fill(~((r2>=.01)&(mass>1e-4)),float('nan'))
        for i,(r,hv) in enumerate(zip(r2.cpu().numpy(),h.cpu().numpy())):
            for a in atlases:
                values[str(a.a)][start+i]=a.metrics(r,hv)
    return values

def subject(sub,work,ctx):
    src,images,idx,files,verts,arr,ats,unseen,device,opt=ctx
    path=work/(sub+'.npz')
    if path.is_file():
        print(sub,'already complete',flush=True)
        return
    def load(key):
        y,v,_=d.read_beta(files[sub,key])
        check(np.array_equal(v,verts) and len(y)==len(images[sub,key]) and np.isfinite(y).all(),f'{sub} beta mismatch {key}')
        return y
    raw=np.empty((4000,len(verts)),np.float32)
    keys=[]
    for j,k in enumerate(tqdm(ORDER,desc=sub+' read ImageNet')):
        raw[100*j:100*j+100]=load(k)
        keys.extend(images[sub,k])
    ids=np.array([idx[k] for k in keys])
    test=sorted(images[sub,COCO[0]])
    ids2=np.array([idx[k] for k in test])
    report=d.read(src/'reports'/(sub+'.json'))
    output={}
    todo=[work/(sub+'_'+v+'.npz') for v in ('first10','nonoverlap')]
    if not all(p.exists() for p in todo):
        val=report['validation_runs']
        split=np.r_[np.repeat([int(val[s]==r) for s,r in ORDER],100),np.full(120,2)]
        with np.load(src/'encoding'/(sub+'.npz')) as enc:
            np.testing.assert_array_equal(enc['vertices'],verts)
            p,valid=design_fit(arr,np.r_[ids,ids2],raw,split,device,enc['best_combo_index'])
            rep=np.stack([d.norm(load(k)[np.argsort(images[sub,k])]) for k in COCO])
            for j,(variant,dest) in enumerate(zip(['first10','nonoverlap'],todo)):
                if dest.exists(): continue
                yy=rep if j==0 else np.stack([d.norm(run[unseen]) for run in rep])
                pp=p if j==0 else p[:,unseen]
                obs,err=d.score_predictions(pp,yy,valid)
                delta=float(np.nanmax(abs(obs['full_r2']-enc[variant+'_full_r2'])))
                diff=int(np.count_nonzero(np.isfinite(obs['rhi'])!=np.isfinite(enc[variant+'_rhi'])))
                print(sub,variant,'max |R2 change|',delta,'RHI mask changes',diff,flush=True)
                check(np.isfinite(delta) and delta<.0001 and diff<=max(1,len(verts)//1000),
                      'Could not reproduce v1.1 scoring. Check original Python, features and beta files.')
                perms=permute(pp,yy.mean(0,dtype=float),valid,ats,opt.perms,opt.batch,device,SEED+100+j)
                part=dict(max_r2_change=delta,n_mask_change=diff,split_error=err)
                for a in ats:
                    ak=str(a.a)
                    part['draws'+ak]=perms[ak]
                    basic=a.metrics(obs['full_r2'],obs['rhi'],obs['full_r'])
                    np.testing.assert_allclose(perms[ak][0],basic[:3],atol=2e-6,equal_nan=True)
                    part['metrics'+ak]=basic
                # Split repeats, not images. Select on half A, evaluate on B and vice versa.
                halves=[d.score_predictions(pp,yy[k::2],valid)[0] for k in (0,1)]
                for a in ats:
                    rows=[]
                    for aa,bb in [halves,halves[::-1]]:
                        sel=np.isfinite(aa['rhi'])&np.isfinite(bb['full_r2'])
                        def conditional(x):
                            return a.pool(np.where(sel,x,np.nan),.05)[0]
                        rows.append(np.stack([conditional(aa['full_r2']),conditional(bb['full_r2']),
                                              conditional((bb['full_r2']>=.01).astype(float)),
                                              a.pool(aa['rhi'],.05)[0]]))
                    part['halves'+str(a.a)]=np.stack(rows)
                save(dest,**part)
            del rep,yy,p,pp
    for name,dest in zip(['first10','nonoverlap'],todo):
        with np.load(dest) as z:
            output.update({name+'_'+k:z[k] for k in z.files})
    ms=[]; good=[]
    for j,split in enumerate(folds()):
        cache=work/f'{sub}_fold{j+1}.npz'
        if not cache.exists():
            print(sub,'ImageNet outer fold',j+1,'of 5',flush=True)
            p,y,valid,chosen=design_fit(arr,ids,raw,split,device)
            m=moments(p,y)
            score(m,valid)
            save(cache,m=m,valid=valid,chosen=chosen)
            del p,y
        with np.load(cache) as f:
            ms.append(f['m'])
            good.append(f['valid'])
    values=score(np.sum(ms,axis=0),np.all(good,axis=0))
    for key,v in zip(['full_r2','rhi','full_r'],values):
        output['imagenet_vertex_'+key]=v.astype('f4')
    for a in ats:
        output['imagenet_metrics'+str(a.a)]=a.metrics(*values)
        output['folds'+str(a.a)]=np.stack([a.metrics(*score(m,ok)) for m,ok in zip(ms,good)])
    save(path,**output)
    print('Saved',sub,flush=True)

def nullstats(drawn,mask,x,meta):
    # rows [draw, metric, parcel]. Same draw number denotes the same label shuffle.
    rows=[]
    for j,(r2,h,c) in enumerate(drawn):
        n=int(np.isfinite(h[mask]).sum())
        rows.append(dict(**meta,draw=j,mean_r2=avg(r2[mask]),mean_coverage=avg(c[mask]),
                         n=n,r=corr(x[mask],h[mask])))
    out=dict(**meta)
    for k in ('mean_r2','mean_coverage','n','r'):
        obs=rows[0][k]
        null=np.array([v[k] for v in rows[1:]],float)
        null=null[np.isfinite(null)]
        n=len(null)
        p=np.nan
        if np.isfinite(obs) and n>=99:
            values,threshold=(abs(null),abs(obs)) if k=='r' else (null,obs)
            p=(1+np.count_nonzero(values>=threshold-1e-12))/(1+n)
        out.update({k:obs,k+'_null_n':n,k+'_null_median':np.median(null) if n else np.nan,
                    k+'_p_conditional' if k=='r' else k+'_p_upper':p})
    return rows,out

def summarize(dest,work,subs,ats,opt,metadata):
    parcels=[]; groups=[]; tests=[]; draws=[]; stability=[]; qc=[]
    min_n=len(subs)//2+1
    def stack(k):
        vals=[]
        for s in subs:
            with np.load(work/(s+'.npz')) as z: vals.append(z[k])
        return np.stack(vals)
    variants=['first10','nonoverlap','imagenet']
    for s in subs:
        with np.load(work/(s+'.npz')) as z:
            for v in variants[:2]:
                qc.append(dict(subject=s,variant=v,**{k:z[v+'_'+k].item() for k in
                    ('max_r2_change','n_mask_change','split_error')}))
    for a in ats:
        ak=str(a.a)
        for v in variants:
            data=stack(v+'_metrics'+ak)
            group=avg(data)
            group[1]=avg(data[:,1],min_n=min_n)
            if v!='imagenet':
                perm=stack(v+'_draws'+ak)
                drawn=avg(perm)
                drawn[:,1]=avg(perm[:,:,1],min_n=min_n)
                np.testing.assert_allclose(drawn[0],group[:3],atol=2e-6,equal_nan=True)
                halves=stack(v+'_halves'+ak)
            else:
                fold=stack('folds'+ak)
            for i,unit in enumerate(subs+['group']):
                vals=group if unit=='group' else data[i]
                for j,pid in enumerate(a.ids):
                    parcels.append(dict(subject=unit,variant=v,atlas=a.a,id=pid,name=a.names[j],
                        nsd_fixed=int(a.masks['fixed'][j]),no12=int(a.masks['no_V1V2'][j]),nsd_rhi=a.x[j],
                        full_r2=vals[0,j],rhi=vals[1,j],coverage=vals[2,j],full_r=vals[3,j],
                        n_rhi=int(np.isfinite(data[:,1,j]).sum()) if unit=='group' else int(np.isfinite(vals[1,j]))))
                for region,mask in a.masks.items():
                    meta=dict(variant=v,atlas=a.a,region=region)
                    r2,h,c,r=vals[:,mask]
                    groups.append(dict(**meta,subject=unit,n_parcels=int(mask.sum()),
                        n_rhi=int(np.isfinite(h).sum()),r_nsd=corr(a.x[mask],h),
                        mean_r2=avg(r2),median_r2=d.finite_stat(r2),n_r2_positive=int((r2>0).sum()),
                        mean_coverage=avg(c),mean_r=avg(r)))
                    if unit=='group' and v!='imagenet':
                        rows,summary=nullstats(drawn,mask,a.x,meta)
                        tests.append(summary)
                        draws.extend(rows)
                    if unit=='group': continue
                    if v=='imagenet':
                        for j,m in enumerate(fold[i]):
                            stability.append(dict(**meta,subject=unit,split=j+1,mean_test_r2=avg(m[0,mask]),
                                mean_test_r=avg(m[3,mask]),mean_coverage=avg(m[2,mask])))
                    else:
                        for j,m in enumerate(halves[i]):
                            stability.append(dict(**meta,subject=unit,split=['odd_to_even','even_to_odd'][j],
                                n_selected_parcels=int(np.isfinite(m[0,mask]).sum()),mean_selection_r2=avg(m[0,mask]),
                                mean_test_r2=avg(m[1,mask]),retained_fraction=avg(m[2,mask]),
                                halves_rhi_r=corr(m[3,mask],halves[i,1-j,3,mask])))
    dest.mkdir(exist_ok=True,parents=True)
    for name,rows in [('parcels',parcels),('summary',groups),('permutation',tests),
                      ('draws',draws),('stability',stability),('reproduction',qc)]:
        d.write(dest/(name+'.csv'),rows)
    d.write(dest/'splits.csv',[dict(fold=j+1,session=s,run=r,role=['train','validation','test'][k])
        for j,sp in enumerate(folds()) for (s,r),k in zip(ORDER,sp[::100])])
    d.js(dest/'status.json',dict(**metadata,subjects=subs,complete=True))
    name='NOD_stage6_pilot.zip' if opt.stage=='pilot' else 'NOD_stage6_review.zip'
    target=dest.parent/name
    with zipfile.ZipFile(target.with_suffix('.tmp'),'w',zipfile.ZIP_DEFLATED) as z:
        for f in dest.iterdir():
            if f.suffix in ['.csv','.json','.txt']: z.write(f,f.name)
    target.with_suffix('.tmp').replace(target)
    print('PASS',opt.stage,'|',target,flush=True)

def main():
    parser=argparse.ArgumentParser(description='NOD Stage 6, local only')
    parser.add_argument('stage',nargs='?',choices=['check','pilot','run'],default='check')
    parser.add_argument('--root',type=Path,default=Path('data/nsd/NOD'))
    parser.add_argument('--device',choices=['cuda','cpu'],default='cuda')
    parser.add_argument('--perms',type=int,default=999)
    parser.add_argument('--batch',type=int,default=4,help='COCO shuffle batch size')
    opt=parser.parse_args()
    check(opt.batch>=1 and opt.perms>=1,'Batch and permutations must be positive')
    root=opt.root.resolve()
    src=root/'results_v1'/'full'
    audit=src/'audit'
    status=d.read(audit/'status.json')
    subs=status['subjects']
    check(status['complete'] and subs==[f'sub-{i:02}' for i in range(1,10)],'Need the completed 9-subject full audit')
    device=d.device_for(opt)
    print('Device:',torch.cuda.get_device_name(0) if device.type=='cuda' else 'CPU',flush=True)
    verts=np.load(audit/'vertices.npy')
    names=[r['image'] for r in d.table(audit/'images.csv')]
    idx={v:i for i,v in enumerate(names)}
    arr,state,_=d.feature_files(src,names)
    check(state['complete'] and state['next']==len(names)==len(idx)==4000*len(subs)+120,'Feature list mismatch')
    runs=d.table(audit/'runs.csv')
    trials=d.table(audit/'trials.csv')
    images=defaultdict(list)
    files={}
    inputs=[audit/k for k in ('images.csv','runs.csv','trials.csv','vertices.npy','coco_overlap.csv','status.json')]
    for r in runs:
        key=(r['subject'],(r['session'],int(r['run'])))
        check(key not in files,'Repeated run')
        files[key]=root/r['beta']
    for r in trials:
        key=(r['subject'],(r['session'],int(r['run'])))
        check(len(images[key])==int(r['beta_row']) and r['image'] in idx,'Beta row or image mismatch')
        images[key].append(r['image'])
    exposure=d.table(audit/'coco_overlap.csv')
    overlap={r['file']:int(r['seen']) for r in exposure}
    test=sorted(images[subs[0],COCO[0]])
    unseen=np.array([overlap[d.token(v)]==0 for v in test])
    check(status['overlap']['trial_tables']==8 and len(set(test))==120 and 30<=unseen.sum()<120,
          'Missing NSD exposure information')
    tag=d.digest([status['index_hash'],state,d.VERSION,'subset-z-v11',SEED,exposure])
    for sub in subs:
        meta=src/'reports'/(sub+'.json')
        enc=src/'encoding'/(sub+'.npz')
        report=d.read(meta)
        check(report['signature']==tag and report['nonoverlap_images']==unseen.sum(),'Prior v1.1 encoding does not match: '+sub)
        check(len(set(v for k in ORDER for v in images[sub,k]))==4000 and
              all(len(images[sub,k])==100 for k in ORDER) and
              all(sorted(images[sub,k])==test for k in COCO),'Bad image split: '+sub)
        with np.load(enc) as z:
            np.testing.assert_array_equal(z['vertices'],verts)
            check('best_combo_index' in z and 'nonoverlap_full_r2' in z,'Missing encoding keys')
        inputs.extend([meta,enc])
        for key in ORDER+COCO:
            check(files[sub,key].is_file(),'Missing '+str(files[sub,key]))
    ats=[Atlas(root.parent,src,verts,a) for a in ATLAS]
    stamps=[]
    for f in list(files.values())+list((src/'features').glob('*.npy')):
        stat=f.stat()
        stamps.append((str(f),stat.st_size,stat.st_mtime_ns))
    meta=dict(seed=SEED,n_permutations=opt.perms,device=str(device),torch=str(torch.__version__),
              python=sys.version,numpy=np.__version__,sklearn=sklearn.__version__,n_nonoverlap=int(unseen.sum()),
              index_hash=status['index_hash'],source=digest(Path(__file__)),pipeline=digest(Path(d.__file__)),
              input_hash=d.digest([state,stamps,[digest(f) for f in inputs],[a.signature for a in ats]]),
              tests='First10 fixed, all others exploratory. p for r conditional on >=10 valid parcels and nonconstant maps. Unadjusted.')
    folder=root/'results_stage6'
    if opt.perms!=999: folder=folder/f'perms_{opt.perms}'
    work=folder/'cache'/d.digest(meta)[:16]
    print('PASS check |',len(subs),'subjects |',len(names),'images |',len(verts),'LH vertices |',
          int(unseen.sum()),'unseen | fixed parcels:',[int(a.masks['fixed'].sum()) for a in ats],flush=True)
    if opt.stage=='check': return
    work.mkdir(exist_ok=True,parents=True)
    print('Checkpoints:',work,flush=True)
    d.js(work/'run.json',meta)
    ctx=(src,images,idx,files,verts,arr,ats,unseen,device,opt)
    selected=subs[:1] if opt.stage=='pilot' else subs
    for sub in tqdm(selected,desc='Subjects'):
        subject(sub,work,ctx)
    summarize(folder/opt.stage,work,selected,ats,opt,meta)

if __name__=='__main__':
    main()
