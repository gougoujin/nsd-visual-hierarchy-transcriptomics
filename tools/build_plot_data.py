"""Assemble figure inputs from the local NSD and NOD runs, with no embedded results."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import zipfile
import numpy as np
import pandas as pd

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nsd-root",type=Path,default=Path("data/nsd"))
    args=parser.parse_args()
    base=args.nsd_root/"newresult"
    nod=args.nsd_root/"NOD"
    ref=base/"reference"
    manifest=json.loads((ref/"source.json").read_text(encoding="utf8"))
    for name,sha in manifest["files"].items():
        if hashlib.sha256((ref/name).read_bytes()).hexdigest()!=sha:
            raise ValueError(f"Changed reference file: {name}")
    run=base/"stage4f"/manifest["run"]
    dest=base/"plot_data"
    dest.mkdir(parents=True,exist_ok=True)
    def write(df,stem):df.to_csv(dest/(stem+'.csv'),index=False,float_format='%.14g')
    def csv(p):return pd.read_csv(p)
    for zipname,pre,names in [(run,'nsd_', ['summary']+[str(a)+'_'+n for a in [400,200] for n in ['pc1','predictions','sensitivity_cv','heldout','mask','cv']]+['400_neuromaps_BH']),(nod/'results_stage7/NOD_stage7_review.zip','s7_',['holdout_parcels','permutation','summary','pls','pls_subjects'])]:
        if pre == "nsd_":
            for name in names:
                shutil.copyfile(run/(name+".csv"), dest/(pre+name+".csv"))
        else:
            with zipfile.ZipFile(zipname) as z:
                status=json.loads(z.read("status.json").decode("utf-8-sig"))
                if not status["complete"] or len(status["subjects"])!=9: raise ValueError("Incomplete Stage 7 results")
                expected = [manifest["files"][f"ref{a}.csv"] for a in (400, 200)]
                if status.get("ref_hashes") != expected:
                    raise ValueError("Different NSD reference used in Stage 7")
                for name in names:(dest/(pre+name+".csv")).write_bytes(z.read(name+".csv"))
    for folder,pre,names in [(nod/'inference5','s5_', ['summary','transfer','spatial','parcels']),(nod/'inference6','s6_', ['maps','spatial','transfer','COCO_checks','ImageNet'])]:
        for n in names:
            tb=csv(Path(folder)/(n+'.csv'))
            if n=='parcels':tb=tb[tb.variant.eq('first10') & tb.valid][['atlas','id','network','nsd_rhi','rhi','no12','n_rhi','pc1']]
            write(tb,pre+n)
    rs=[]
    for a in (400,200):

        for stage,files in [('4a',['functional_all_parcels.csv','wang2015_visual_hierarchy.csv']),('4b',['ahba_pcs_vs_visual_phenotypes.csv','stage4b_report.json']),('4c',['neuromaps_parcellated_lh.csv']),('4e_audit',['symmetric_GO_VisResp_ge_0.02_RHI.csv','symmetric_celltypes_14_audit.csv','ncsnr_controlled_spatial_nulls.csv','zero_leakage_loso_lodo_details.csv'])]:
            sub=f'stage{stage}_schaefer{a}'
            if a==400:
                (dest/sub).mkdir(exist_ok=True,parents=True)
                for f in files:
                    if f.endswith('json'):
                        d=json.loads((base/sub/f).read_text(encoding='utf-8-sig'))['pls_models']; (dest/sub/f).write_text(json.dumps({'pls_models':{m:{k:v for k,v in b.items() if k in ['pls1_r_tu','p_spin_r_tu']} for m,b in d.items()}},indent=2))
                    else:shutil.copy(base/sub/f,dest/sub/f)
        b=base/f'stage4b_schaefer{a}';c=base/f'stage4e_audit_schaefer{a}'
        d=json.loads((b/'stage4b_report.json').read_text(encoding='utf-8-sig'))['pls_models']
        pc=csv(b/'ahba_pcs_vs_visual_phenotypes.csv').query('ahba_pc=="PC1"').set_index('phenotype')
        resp=csv(c/"ncsnr_controlled_spatial_nulls.csv").set_index("scope").loc["VisResp_ge_0.02"]
        for nm,r in [('AHBA_PC1_vs_SplitLow',pc.loc['split_low','r']),('AHBA_PC1_vs_RHI',pc.loc['rhi_parcel_all','r']),('PLS1_SplitLow',d['Split_Low']['pls1_r_tu']),('PLS1_RHI',d['RHI_hierarchy']['pls1_r_tu']),('AHBA_PC1_vs_RHI_visresp',csv(dest/f'nsd_{a}_pc1.csv').iloc[0].r),('PLS1_RHI_visresp',np.sqrt(resp.pls1_R2))]:
            rs.append(dict(atlas='schaefer'+str(a),analysis=nm,r=r))
    write(pd.DataFrame(rs),'cross_resolution_summary_400_vs_200')
    p=dest/'stage4a_schaefer400'
    aln=csv(base/p.name/'aligned_left_function_and_genes.csv').sort_values('id')
    meta=set(csv(p/'functional_all_parcels.csv').columns); genes=[k for k in aln if k not in meta]
    xx=aln[genes].to_numpy(float)
    xx=(xx-xx.mean(0))/xx.std(0,ddof=1)
    mask=(aln.full_r2>=.02)&aln.rhi.notna()
    sel=aln.loc[mask,['id','network','rhi']].copy()
    y=sel.rhi.to_numpy()
    z=xx[mask]-xx[mask].mean(0)
    w=z.T@(y-y.mean())
    sel['pls1_t1']=z@(w/np.linalg.norm(w))
    sel['ahba_pc1']=csv(dest/'nsd_400_mask.csv').set_index('id').loc[sel.id,'pc1'].to_numpy()*np.linalg.norm(xx.T@csv(dest/'nsd_400_mask.csv').set_index('id').loc[aln.id,'pc1'].to_numpy())
    write(sel,'nsd_scores')
    weights=pd.DataFrame(dict(gene=genes,z=(w-w.mean())/w.std(ddof=1)))
    write(weights,'nsd_gene_weights')
    networks=[]
    for a in (400,200):
        f=csv(base/f"stage4a_schaefer{a}/functional_all_parcels.csv")
        networks.append(f.loc[f.hemisphere=="L",["id","network"]].assign(atlas=a))
    write(pd.concat(networks),"networks")
    print("Plot tables written to",dest)

if __name__=="__main__":
    main()
