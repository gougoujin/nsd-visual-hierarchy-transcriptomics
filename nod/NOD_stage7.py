# -*- coding: utf-8 -*-
"""NOD Separate ImageNet selection and scoring, conditional label tests and participant sign flips."""
from pathlib import Path
import json, csv, io, zipfile, itertools, argparse
from collections import defaultdict
import numpy as np
import torch
from tqdm import tqdm
try:
    import NOD_stage6 as m
except ModuleNotFoundError as e:
    if e.name=='NOD_stage6':
        raise SystemExit('Keep this file in the same folder as NOD_stage6.py and NOD_pipeline_v11.py')
    raise
d=m.d
check=d.require
ATLAS=(400,200)
SUB=[f'sub-{i:02d}' for i in range(1,10)]
B=999
CUTS=(.005,.01,.02)
SEED=20261110
def csvrows(data):
    return list(csv.DictReader(io.StringIO(data.decode('utf-8-sig'))))
def holm_two(rows,key):
    check(len(rows)==2,'Expected two atlas tests')
    # Count both tests even if one has no valid estimate.
    p=np.array([r[key] for r in rows])
    order=np.argsort(p)
    q=np.maximum.accumulate(p[order]*[2,1]).clip(max=1)
    for j,i in enumerate(order): rows[i]['p_holm2']=q[j]

def read6(path, reference):
    with zipfile.ZipFile(path) as z:
        check(z.testzip() is None,'Corrupt Stage 6 review')
        meta=json.loads(z.read('status.json').decode('utf-8-sig'))
        check(meta['complete'] and meta['subjects']==SUB,'Need the full Stage 6 report, not the pilot')
        rows=[r for r in csvrows(z.read('parcels.csv')) if r['variant']=='imagenet']
        splits=csvrows(z.read('splits.csv'))
    lookup={(int(r['fold']),r['session'],int(r['run'])):r['role'] for r in splits}
    check(len(lookup)==len(splits)==200,'Invalid Stage 6 splits')
    for i,sp in enumerate(m.folds(),1):
        for k,t in zip(m.ORDER,sp[::100]):
            check(lookup[(i,*k)]==('train','validation','test')[t],'Stage 6 splits changed')
    ref={}
    for atlas in ATLAS:
        for row in d.table(reference/f"ref{atlas}.csv"):
            if row["included"].lower() not in {"true","1"}:
                continue
            key = (atlas, int(row["id"]))
            check(key not in ref, "Duplicate reference parcel")
            ref[key] = (row["name"], float(row["nsd_rhi"]),
                        float(row["adjusted_base"]), float(row["adjusted_pls123"]))
    old={(int(r['atlas']),r['subject'],int(r['id'])):r for r in rows}
    check(len(rows)==len(old)==3000,'Unexpected Stage 6 table')
    return meta,old,ref

def pls(old,ref):
    # Fixed OOF predictions. Difference of squared errors is affine in y.
    # Thus the subject contributions below sum to the group SSE difference.
    stats=[]; units=[]
    signs=np.array(list(itertools.product([-1.,1.],repeat=len(SUB))))
    for a in ATLAS:
        ids=sorted(k for (atlas,s,k),r in old.items() if atlas==a and s=='group' and int(r['nsd_fixed']))
        check(ids==sorted(i for j,i in ref if j==a),'NSD mask mismatch')
        kept=[]
        for k in ids:
            row=old[a,'group',k]
            name,x,base,aug=ref[a,k]
            check(row['name']==name and abs(float(row['nsd_rhi'])-x)<1e-8,'Wrong NSD reference')
            y=np.array([float(old[a,s,k]['rhi'] or 'nan') for s in SUB])
            n=np.isfinite(y).sum()
            check(n==int(row['n_rhi']),'Stage 6 count mismatch')
            if n>=5:
                check(abs(np.nanmean(y)-float(row['rhi']))<1e-8,'Stage 6 group mismatch')
                kept.append((y,base,aug))
        yy=np.stack([u[0] for u in kept])
        b,u=[np.array([line[i] for line in kept]) for i in (1,2)]
        count=np.isfinite(yy).sum(1)
        y=np.nanmean(yy,1)
        den=np.sum((y-y.mean())**2)
        r0=1-((y-b)**2).sum()/den
        r1=1-((y-u)**2).sum()/den
        v=np.nansum(((yy-b[:,None])**2-(yy-u[:,None])**2)/count[:,None],axis=0)
        np.testing.assert_allclose(v.sum()/den,r1-r0,atol=1e-10)
        p=float(np.mean(abs(signs@v)>=abs(v.sum())-1e-12))
        stats.append(dict(atlas=a,n=len(y),base_r2=r0,augmented_r2=r1,delta_r2=r1-r0,
                          n_positive=int((v>0).sum()),n_patterns=len(signs),p_two_sided=p))
        for s,val,avail in zip(SUB,v,np.isfinite(yy).sum(0)):
            units.append(dict(atlas=a,subject=s,n=avail,weighted_sse_reduction=val))
    holm_two(stats,'p_two_sided')
    return stats,units

def partition():
    # Per session: five training, one validation, two selection and two scoring runs.
    rng=np.random.default_rng(SEED)
    role=np.zeros((4,10),int)
    for row in role:
        seq=rng.permutation(10)
        row[seq[5]]=1
        row[seq[6:8]]=2
        row[seq[8:]]=3
    labels=role.ravel()
    check(np.array_equal(np.bincount(labels),[20,4,8,8]),'Invalid partition')
    sp=np.repeat(labels.clip(max=2),100)
    which=np.repeat(labels[labels>=2],100)
    return labels,sp,which

def components(p,y):
    # Use Stage 6 within-run centering. Sufficient statistics for scoring and RHI.
    z=m.moments(p,y)
    np.testing.assert_allclose(z[4:].sum(0),z[0]-z[3],atol=1e-7)
    return z

def from_moments(z,valid,threshold=None,selection=None):
    den=z[0]
    ok=valid&(den>1e-10)
    r2=np.where(ok,1-z[3]/np.maximum(den,1e-10),np.nan)
    positive=(z[4:]/np.maximum(den,1e-10)).clip(min=0)
    mass=positive.sum(0)
    good=ok&(mass>1e-4)
    if selection is not None: good &= selection
    if threshold is not None: good &= r2>=threshold
    h=(positive[1]+2*positive[2])/np.where(good,mass,np.nan)
    return r2,h

def test_scaling(raw,sp):
    ys=[]; valid=np.ones(raw.shape[1],bool)
    for j in range(4):
        sl=slice(1000*j,1000*j+1000)
        y=raw[sl]; tr=y[sp[sl]==0]
        mu=tr.mean(0,dtype=float).astype('f4')
        sd=tr.std(0,dtype=float).astype('f4')
        valid &= sd>=1e-5
        ys.append((y[sp[sl]==2]-mu)/np.where(sd>=1e-5,sd,1.))
    return np.concatenate(ys),valid

def restore_or_fit(arr,ids,raw,sp,device,cache):
    if cache and cache.is_file():
        with np.load(cache,allow_pickle=False) as z:
            choice=z['chosen']
            p,valid=m.design_fit(arr,ids,raw,sp,device,choices=choice)
            y,ok=test_scaling(raw,sp)
            np.testing.assert_array_equal(ok,valid)
            np.testing.assert_array_equal(z['valid'],valid)
            moment=components(p,y)
            err=np.max(abs(moment[4:]-z['m'][4:])/np.maximum(1,z['m'][0]))
            check(err<1e-4,'Stage 6 cached weights cannot reproduce scores. Check original environment.')
            return p,y,valid,moment,'saved_choices'
    p,y,valid,_=m.design_fit(arr,ids,raw,sp,device)
    return p,y,valid,components(p,y),'refitted'

def shuffled_crossproducts(p,y,seed,batch,device,desc):
    # A different within-run permutation for every subject, run and draw.
    # All vertices, layers and atlases share each draw. Only 2*y dot p changes.
    n,v=y.shape
    check(n%100==0,'Expected 100 images per run')
    rng=np.random.default_rng(seed)
    order=np.empty((B+1,n),np.int32)
    order[0]=np.arange(n)
    for j in range(0,n,100):
        order[1:,j:j+100]=rng.permuted(np.broadcast_to(np.arange(j,j+100),(B,100)),axis=1)
    # float32 GPU products and reductions, audited against the float64 identity.
    # Chunk vertices to cap peak memory. Output indexed as draw x block x vertex.
    out=np.empty((B+1,3,v),np.float32)
    order=torch.as_tensor(order,dtype=torch.long,device=device)
    for start in range(0,v,8192):
        sl=slice(start,start+8192)
        def center(t):
            t=torch.as_tensor(t,device=device,dtype=torch.float32).contiguous().reshape(-1,100,t.shape[-1])
            return (t-t.mean(1,keepdim=True)).reshape(n,-1)
        z=center(y[:,sl])
        blocks=[center(q[:,sl]) for q in p]
        cross=torch.empty((B+1,3,z.shape[1]),dtype=torch.float32,device=device)
        for j in tqdm(range(0,B+1,batch),desc=desc+' '+str(start//8192+1)+'/'+str((v+8191)//8192),leave=False):
            yp=z[order[j:j+batch]]
            for k,block in enumerate(blocks):
                cross[j:j+batch,k]=(yp*block).sum(1)
        out[:,:,sl]=cross.cpu().numpy()
        del cross,z,blocks,yp
    return out

def shuffled_scores(p,y,mom,seed,batch,device,desc):
    a=shuffled_crossproducts(p,y,seed,batch,device,desc)
    err=np.max(abs(a[0].sum(0,dtype=float)-mom[2])/np.maximum(mom[0],1.))
    check(err<1e-5,'Permutation identity failed')
    # (2*y_perm - prediction) dot block. Use exact observed SSE numerator as offset.
    offset=mom[4:]-2*a[0].astype(float)
    a*=2
    a+=offset.astype('f4')
    return a

def parcel_draws(ats,split,obs,valid,selection=None):
    data={a.a:np.empty((B+1,3,len(a.ids)),float) for a in ats}
    for j in range(B+1):
        if j==0: z=obs
        else:
            z=obs.copy()
            z[4:]=split[j]
            z[3]=z[0]-z[4:].sum(0)
        r,h=from_moments(z,valid,.01 if selection is None else None,selection)
        for a in ats: data[a.a][j]=a.metrics(r,h)
    return data

def subject(sub,ctx):
    work,src,loc,ids_map,verts,arr,ats,cache,device,batch,old=ctx
    final=work/(sub+'.npz')
    if final.exists():
        print(sub,'complete, reusing',flush=True)
        return
    ids=np.array([i for key in m.ORDER for i in ids_map[sub,key]])
    check(len(np.unique(ids))==len(ids)==4000,'Bad ImageNet image index')
    raw=np.empty((4000,len(verts)),np.float32)
    for j,key in enumerate(tqdm(m.ORDER,desc=sub+' beta')):
        y,v,_=d.read_beta(loc[sub,key])
        check(len(y)==100 and np.array_equal(v,verts) and np.isfinite(y).all(),'Beta layout changed')
        raw[100*j:100*j+100]=y
    results={}
    ind=work/(sub+'_holdout.npz')
    if not ind.exists():
        _,sp,which=partition()
        print(sub,'independent split: 2000 train, 400 validation, 800 selection, 800 scoring',flush=True)
        p,y,valid,_=m.design_fit(arr,ids,raw,sp,device)
        sa=which==2
        ma=components(p[:,sa],y[sa])
        pb,yb=p[:,~sa],y[~sa]
        mb=components(pb,yb)
        ra,ha=from_moments(ma,valid,.01)
        rb,hb=from_moments(mb,valid,.01)
        sel=np.isfinite(ha)
        split=shuffled_scores(pb,yb,mb,SEED+int(sub[-2:])*100+80,batch,device,sub+' B')
        draws=parcel_draws(ats,split,mb,valid,sel)
        _,reverse=from_moments(ma,valid,selection=np.isfinite(hb))
        for a in ats:
            results['AB'+str(a.a)]=draws[a.a]
            results['BA'+str(a.a)]=a.metrics(ra,reverse)
            results['selected'+str(a.a)]=a.pool(ha,.05)[1]
            results['selected_r2'+str(a.a)]=np.stack([a.pool(np.where(sel,v,np.nan),.05)[0] for v in (ra,rb)])

        m.save(ind,**results)
        del p,y,pb,yb,draws,split
    else:
        with np.load(ind) as z: results.update({k:z[k] for k in z.files})
    # Reconstruct original predictions and checkpoint the running permutation sums.
    checkpoint=work/(sub+'_partial.npz')
    start=0
    if checkpoint.exists():
        with np.load(checkpoint) as z:
            start=int(z['next_fold'])
            total,ok,sums,sources=z['total'],z['ok'],z['sums'],list(z['sources'])
    else:
        total=np.zeros((7,len(verts)),float)
        ok=np.ones(len(verts),bool)
        sums=np.zeros((B+1,3,len(verts)),np.float32)
        sources=[]
    for j,sp in enumerate(m.folds()):
        if j<start: continue
        print(sub,'Stage 6 replay fold',j+1,'of 5',flush=True)
        cached=cache/f'{sub}_fold{j+1}.npz' if cache else None
        p,y,valid,mom,method=restore_or_fit(arr,ids,raw,sp,device,cached)
        sums+=shuffled_scores(p,y,mom,SEED+int(sub[-2:])*100+j,batch,device,sub+' OOF')
        total+=mom
        ok &= valid
        sources.append(method)
        m.save(checkpoint,total=total,ok=ok,sums=sums,sources=sources,next_fold=j+1)
        del p,y
    draws=parcel_draws(ats,sums,total,ok)
    for a in ats:
        ak=str(a.a)
        results['OOF'+ak]=draws[a.a]
        results['cuts'+ak]=np.stack([a.metrics(*from_moments(total,ok,t)) for t in CUTS])
        base=np.array([[float(old[a.a,sub,i][k] or 'nan') for i in a.ids] for k in ('full_r2','rhi','coverage')])
        np.testing.assert_allclose(draws[a.a][0],base,atol=1e-4,rtol=0,equal_nan=True,
                                   err_msg='Replay does not match Stage 6')
        results['error'+ak]=np.nanmax(abs(draws[a.a][0]-base))
    m.save(final,**results,sources=sources)
    # Only remove the transient file of this completed subject in our own cache.
    checkpoint.unlink(missing_ok=True)
    print('Saved',sub,flush=True)

def summarize(work,folder,subs,ats,old,ref,meta,pilot):
    dest=folder/('pilot' if pilot else 'run')
    dest.mkdir(parents=True,exist_ok=True)
    stats,unit=pls(old,ref)
    rows=[]; tests=[]; draws=[]; parcels=[]; replay=[]
    def stack(key):
        data=[]
        for sub in subs:
            with np.load(work/(sub+'.npz')) as z: data.append(z[key])
        return np.stack(data)
    def pooled(data):
        g=m.avg(data)
        g[...,1,:]=m.avg(data[...,1,:],min_n=len(subs)//2+1)
        return g
    def describe(a,x,kind,t):
        for region in ('fixed','no_V1V2'):
            mask=a.masks[region]
            y=x[1,mask]
            n=int(np.isfinite(y).sum())
            rows.append(dict(analysis=kind,atlas=a.a,region=region,threshold=t,n_fixed=int(mask.sum()),
                n_rhi=n,r_nsd=m.corr(a.x[mask],y),mean_coverage=m.avg(x[2,mask]),mean_r2=m.avg(x[0,mask])))
    for a in ats:
        ak=str(a.a)
        for sub,err,src in zip(subs,stack('error'+ak),stack('sources')):
            replay.append(dict(subject=sub,atlas=a.a,max_error=float(err),fold_sources=' '.join(src)))
        cuts=pooled(stack('cuts'+ak))
        for t,c in zip(CUTS,cuts): describe(a,c,'stage6_threshold',t)
        ab=stack('AB'+ak)
        ba=stack('BA'+ak)
        sel=stack('selected'+ak)
        selected_r2=stack('selected_r2'+ak)
        both=pooled(ba)
        describe(a,both,'B_select_A_score',.01)
        for j,sub in enumerate(subs):
            for i,k in enumerate(a.ids):
                if a.masks['fixed'][i]:
                    parcels.append(dict(atlas=a.a,id=k,subject=sub,name=a.names[i],nsd_rhi=a.x[i],
                        no12=int(a.masks['no_V1V2'][i]),A_selected_coverage=sel[j,i],
                        AB_selection_R2=selected_r2[j,0,i],AB_selected_test_R2=selected_r2[j,1,i],
                        AB_RHI=ab[j,0,1,i],AB_coverage=ab[j,0,2,i],BA_RHI=ba[j,1,i],BA_coverage=ba[j,2,i]))
        for name,values in [('A_select_B_score',pooled(ab)),('stage6_frozen_diagnostic',pooled(stack('OOF'+ak)))]:
            if name=='A_select_B_score': describe(a,values[0],name,.01)
            else: np.testing.assert_allclose(values[0],cuts[1],equal_nan=True)
            for region in ('fixed','no_V1V2'):
                mask=a.masks[region]
                dr,t=m.nullstats(values,mask,a.x,dict(analysis=name,atlas=a.a,region=region))
                if name=='stage6_frozen_diagnostic':
                    # Fold training sets overlap. This is NOT a permutation p-value.
                    for key in list(t):
                        if '_p_' in key: del t[key]
                    valid=np.array([r['r'] for r in dr[1:]])
                    valid=valid[np.isfinite(valid)]
                    t['null_abs_r_ge_observed']=int((abs(valid)>=abs(t['r'])).sum()) if len(valid) and np.isfinite(t['r']) else np.nan
                tests.append(t)
                draws.extend(dr)
    holm_two([t for t in tests if t['analysis']=='A_select_B_score' and t['region']=='fixed'],'r_p_conditional')
    labels,_,_=partition()
    split=[dict(session=k[0],run=k[1],role=['train','validation','A','B'][i]) for k,i in zip(m.ORDER,labels)]
    tables=dict(summary=rows,permutation=tests,draws=draws,holdout_parcels=parcels,
                pls=stats,pls_subjects=unit,replay=replay,holdout_runs=split)
    for key,val in tables.items(): d.write(dest/(key+'.csv'),val)
    d.js(dest/'status.json',dict(**meta,complete=True,scope='pilot' if pilot else 'full',subjects=subs,
        pls_scope='all nine original Stage 6 subjects, including when pilot',
        primary='A_select_B_score fixed. Two-sided conditional r permutation, Holm over 2 atlases.',
        diagnostic='Frozen OOF label shuffles are descriptive only. Insufficient null support is NA.'))
    output=folder/('NOD_stage7_pilot.zip' if pilot else 'NOD_stage7_review.zip')
    with zipfile.ZipFile(output.with_suffix('.tmp'),'w',zipfile.ZIP_DEFLATED) as z:
        for name in [k+'.csv' for k in tables]+['status.json']: z.write(dest/name,name)
    output.with_suffix('.tmp').replace(output)
    print('PASS', 'pilot' if pilot else 'run',output,flush=True)

def main():
    ap=argparse.ArgumentParser(description='Final, local ImageNet checks')
    ap.add_argument('stage',choices=['check','pilot','run'],nargs='?',default='check')
    ap.add_argument('--root',type=Path,default=Path('data/nsd/NOD'))
    ap.add_argument('--device',choices=['cuda','cpu'],default='cuda')
    ap.add_argument('--batch',type=int,default=4)
    opt=ap.parse_args()
    check(1<=opt.batch<=16,'Use --batch 1 to 16')
    root=opt.root.resolve()
    src=root/'results_v1'/'full'
    audit=src/'audit'
    prev=root/'results_stage6'
    report=prev/'NOD_stage6_review.zip'
    folder=root/'results_stage7'
    print('Input:',report,flush=True)
    reference=root.parent/"newresult"/"reference"
    meta6,old,ref=read6(report, reference)
    stats,units=pls(old,ref)
    for r in stats:
        print('PLS {atlas}: n={n}, delta={delta_r2:.4f}, positive={n_positive}/9, Holm p={p_holm2:.6f}'.format(**r),flush=True)
    check(meta6['source']==m.digest(Path(m.__file__)) and meta6['pipeline']==m.digest(Path(d.__file__)),
          'Keep the same NOD_stage6.py and NOD_pipeline_v11.py as the Stage 6 run.')
    state=d.read(audit/'status.json')
    check(state['complete'] and state['subjects']==SUB and state['index_hash']==meta6['index_hash'],'Audit mismatch')
    names=[r['image'] for r in d.table(audit/'images.csv')]
    idx={v:i for i,v in enumerate(names)}
    arr,features,_=d.feature_files(src,names)
    check(features['complete'] and features['next']==len(names)==len(idx)==36120,'Features incomplete')
    loc={}; ids_map=defaultdict(list)
    for r in d.table(audit/'runs.csv'):
        if r['session'] in m.SESS:
            key=r['subject'],(r['session'],int(r['run']))
            check(key not in loc,'Duplicate run')
            loc[key]=root/r['beta']
    for r in d.table(audit/'trials.csv'):
        if r['session'] in m.SESS:
            key=r['subject'],(r['session'],int(r['run']))
            check(len(ids_map[key])==int(r['beta_row']),'Trial ordering changed')
            ids_map[key].append(idx[r['image']])
    for sub in SUB:
        for k in m.ORDER:
            check(len(ids_map[sub,k])==100 and loc[sub,k].is_file(),f'Missing run: {sub} {k}')
    check(len({i for rows in ids_map.values() for i in rows})==4000*len(SUB),'Image overlap or missing rows')
    verts=np.load(audit/'vertices.npy')
    ats=[m.Atlas(root.parent,src,verts,a) for a in ATLAS]
    for a in ats:
        check(set(a.ids[a.masks['fixed']])=={i for j,i in ref if j==a.a},'NSD fixed mask changed')
        for i,k in enumerate(a.ids):
            row=old[a.a,'group',k]
            check(a.names[i]==row['name'] and (not a.masks['fixed'][i] or int(row['no12'])==int(a.masks['no_V1V2'][i])),
                  'Parcel mismatch')
    cache=prev/'cache'/d.digest({k:v for k,v in meta6.items() if k not in ['subjects','complete']})[:16]
    if not (cache/'run.json').is_file() or d.read(cache/'run.json').get('input_hash')!=meta6['input_hash']:
        cache=None
    n_cached=sum((cache/f'{s}_fold{j}.npz').is_file() for s in SUB for j in range(1,6)) if cache else 0
    device=d.device_for(opt)
    print('Device:',torch.cuda.get_device_name(0) if device.type=='cuda' else 'CPU')
    stamps=[(str(f),f.stat().st_size,f.stat().st_mtime_ns) for f in list(loc.values())+sorted((src/'features').glob('*.npy'))]
    inputs=[m.digest(audit/k) for k in ('images.csv','runs.csv','trials.csv','vertices.npy')]
    meta=dict(ref_hashes=[m.digest(reference/f"ref{a}.csv") for a in ATLAS],source=m.digest(Path(__file__)),stage6=m.digest(report),pipeline=meta6['pipeline'],
              prior_input=meta6['input_hash'],device=str(device),numpy=np.__version__,sklearn=m.sklearn.__version__,
              torch=str(torch.__version__),seed=SEED,perms=B,thresholds=CUTS,
              inputs=d.digest([inputs,stamps,features,[a.signature for a in ats]]))
    work=folder/'cache'/d.digest(meta)[:16]
    print('PASS check | 9 subjects | 36000 ImageNet |',n_cached,'of 45 prior fold choices found | missing folds will be refitted',flush=True)
    if opt.stage=='check': return
    work.mkdir(parents=True,exist_ok=True)
    d.js(work/'settings.json',meta)
    print('Stage 7 checkpoints:',work,flush=True)
    subs=SUB[:1] if opt.stage=='pilot' else SUB
    for s in tqdm(subs,desc='Subjects'):
        subject(s,(work,src,loc,ids_map,verts,arr,ats,cache,device,opt.batch,old))
    summarize(work,folder,subs,ats,old,ref,meta,opt.stage=='pilot')

# Frozen Stage 4F id, name, NSD RHI, baseline and adjusted PLS1-3 OOF prediction.
if __name__=="__main__":
    main()
