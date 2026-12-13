#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""NSD Stage 4E (v2): independently sourced visual-gene-set targeted re-analysis.

Only reuses *already computed* gene-wise spin p-values from Stage 4D.
No NSD beta processing, no additional spin rotations, no tuning to p values.

Run from PS ./results>:
 & .\\.venv_ahba\\Scripts\\python.exe .\\NSD_stage4e_targeted_visual_genes.py --root .

Optional verified adult V1/V2 gene list (one gene per row, externally curated):
 & .\\.venv_ahba\\Scripts\\python.exe .\\NSD_stage4e_targeted_visual_genes.py --root . --adult-list .\\analysis\\gene_sets\\adult_V1V2_Table11_genes.csv

Scientific status: POST HOC / EXPLORATORY after full-transcriptome results were seen.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import re
from pathlib import Path
import sys
import urllib.parse
import urllib.request

import numpy as np
import pandas as pd

OUTCOMES = ('unique_clip', 'unique_middle', 'full')
GO_TERM = 'visual perception (GO:0007601)'
LIBRARY = 'GO_Biological_Process_2025'
BASE = 'https://maayanlab.cloud/Enrichr/geneSetLibrary'
# Download the WHOLE Enrichr library: the term= filtered endpoint may return
# an empty response even when the GO term exists. Match GO ID locally.
GO_URL = BASE + '?' + urllib.parse.urlencode({'mode':'text', 'libraryName': LIBRARY})


def sha256(path: Path) -> str:
    h=hashlib.sha256()
    with path.open('rb') as f:
        for part in iter(lambda:f.read(2**20),b''):h.update(part)
    return h.hexdigest()


def bh(p):
    p=np.asarray(p,dtype=float)
    if len(p)==0:return np.array([],float)
    if not np.isfinite(p).all() or np.any((p<0)|(p>1)):
        raise ValueError('BH input p-values invalid')
    order=np.argsort(p,kind='mergesort')
    x=p[order]*len(p)/np.arange(1,len(p)+1)
    x=np.minimum.accumulate(x[::-1])[::-1]
    out=np.empty(len(p),float)
    out[order]=np.minimum(1.,x)
    return out


def save_json(path,obj):
    path.write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')


def parse_enrichr_gmt(text):
    """Select exactly GO:0007601 from a complete GMT library, without guessing.

    Enrichr sometimes writes gene tokens as `GENE,extra_metadata`. As in
    published Enrichr clients, keep the gene symbol before the first comma.
    """
    rows=[]
    head=[]
    for line in text.splitlines():
        fields=line.lstrip('\ufeff').rstrip('\r\n').split('\t')
        if len(fields)<3: continue
        if len(head)<6: head.append(fields[0][:150])
        # The GO accession is the unique stable identifier. Do not match
        # by 'visual' or similar keywords; those mix unrelated GO terms.
        if re.search(r'(?<![0-9])GO\s*:\s*0*7601(?![0-9])',
                     ' '.join(fields[:2]), flags=re.IGNORECASE):
            rows.append(fields)
    if len(rows)!=1:
        raise ValueError(
            'Expected exactly one GO:0007601 term in Enrichr GO_BP_2025 GMT; '
            f'found {len(rows)} among {len(text.splitlines())} response lines. '
            f'Example term names: {head!r}. '
            'This usually means the server returned an unexpected response '
            'or the requested library has changed; no gene list was guessed.'
        )
    genes={token.split(',',1)[0].strip().upper()
           for token in rows[0][2:] if token.split(',',1)[0].strip()}
    if len(genes)<10 or len(genes)>2500:
        raise ValueError(f'Unexpected GO visual perception gene set size {len(genes)}; inspect source.')
    return sorted(genes)


def get_go_list(outdir:Path,offline_file):
    cache=outdir/'GO_visual_perception_Enrichr_GO_BP_2025.gmt'
    if offline_file:
        src=Path(offline_file).expanduser().resolve()
        if not src.is_file():raise FileNotFoundError(src)
        raw=src.read_text(encoding='utf-8-sig')
        if '\t' not in raw and 'GO:0007601' not in raw:
            # Plain gene names are accepted but their provenance is externally supplied.
            genes=sorted({x.strip().upper() for x in raw.splitlines() if x.strip() and not x.startswith('#')})
            if not 10<=len(genes)<=2500:raise ValueError('Unexpected local GO gene list length')
            return genes,{'source':'USER_SUPPLIED_GO_LIST_NOT_AUTOMATICALLY_VERIFIED','file':str(src),'sha256':sha256(src)}
        genes=parse_enrichr_gmt(raw)
        return genes,{'source':'USER_SUPPLIED_ENRICHR_GMT','file':str(src),'sha256':sha256(src)}
    if cache.is_file():
        genes=parse_enrichr_gmt(cache.read_text(encoding='utf-8-sig'))
        return genes,{'source':GO_URL,'local_file':str(cache),'sha256':sha256(cache),'cache_reused':True}
    print('Downloading complete GO_Biological_Process_2025 GMT from Enrichr; matching GO:0007601 locally...',flush=True)
    req=urllib.request.Request(GO_URL,headers={'User-Agent':'NSD-reproducible-research/1.0','Accept':'text/plain'})
    try:
        with urllib.request.urlopen(req, timeout=90) as response:
            raw=response.read(80_000_001)
            if len(raw)>80_000_000:raise ValueError('Unexpected oversized GO library response')
            source=raw.decode('utf-8-sig')
    except Exception as exc:
        raise RuntimeError('GO download failed. Check Clash/HTTPS_PROXY, or supply a verified GMT using --go-file. Original error: '+str(exc)) from exc
    try:
        genes=parse_enrichr_gmt(source)  # validate before caching
    except ValueError as exc:
        # Save only a short diagnostic, not an unverified gene set cache.
        diag=outdir/'GO_Enrichr_response_diagnostic.txt'
        diag.write_text('URL: '+GO_URL+'\n'+'Error: '+str(exc)+'\n'
                        +'First 1500 characters of response:\n'+repr(source[:1500])+'\n',
                        encoding='utf-8')
        raise ValueError(str(exc)+' Diagnostic saved to '+str(diag)) from exc
    cache.write_bytes(raw)
    return genes,{'source':GO_URL,'local_file':str(cache),'sha256':sha256(cache),'cache_reused':False}


def get_optional_adult_list(path):
    """Only accepts a previously extracted, documented adult-only symbol list.
    Does NOT infer adulthood from all-ages tables or automatically parse unknown columns.
    """
    if not path:return None,None
    f=Path(path).expanduser().resolve()
    if not f.is_file():raise FileNotFoundError(f)
    if f.suffix.lower() in ('.csv','.tsv'):
        delim='\t' if f.suffix.lower()=='.tsv' else ','
        table=pd.read_csv(f,sep=delim,dtype=str,keep_default_na=False)
        possible=[x for x in table.columns if x.strip().lower() in ('gene','gene_symbol','symbol','gene name','gene_name')]
        if len(possible)!=1:
            raise ValueError('Adult list must have an unambiguous gene/gene_symbol/symbol column; do not feed a raw multi-stage supplement table.')
        vals=table[possible[0]].tolist()
    elif f.suffix.lower() in ('.txt','.genes'):
        vals=f.read_text(encoding='utf-8-sig').splitlines()
    else:raise ValueError('Adult gene list must be .csv/.tsv/.txt; extract adult V1/V2 list from paper Supplementary Table 11 FIRST')
    genes=sorted({str(x).strip().upper() for x in vals if str(x).strip() and not str(x).startswith('#')})
    if len(genes)<3:raise ValueError('Too few adult V1/V2 genes')
    provenance={'source':'USER_VERIFIED_ADULT_V1_V2_LIST_FROM_QIAN_ET_AL_2025_SUPP_TABLE_11',
                'source_doi':'10.1038/s41586-025-09010-1',
                'warning':'Program cannot independently certify adult-only selection, cutoff or direction from this file; verify against original Supplementary Table 11.',
                'file':str(f),'sha256':sha256(f)}
    return genes,provenance


def load_spin_data(root):
    p=root/'analysis'/'stage4d_spin_fdr'/'all_gene_spin_fdr.csv'
    reportpath=root/'analysis'/'stage4d_spin_fdr'/'stage4d_report.json'
    if not p.is_file():raise FileNotFoundError(f'Missing complete Stage4D file: {p}; summaries / top3 cannot be used for valid targeted BH.')
    if not reportpath.is_file():raise FileNotFoundError(f'Missing Stage4D report: {reportpath}')
    rep=json.loads(reportpath.read_text(encoding='utf-8'))
    if rep.get('status')!='COMPLETE_SPIN_FDR_SENSITIVITY':raise ValueError('Only complete REAL spin results allowed, not smoke tests')
    if rep.get('n_parcels')!=100 or int(rep.get('n_genes',0))<1000:raise ValueError('Unexpected Stage4D input: 100 parcels and thousands of genes required')
    df=pd.read_csv(p)
    needed={'outcome','gene','partial_r_network_xyz','p_parametric','q_parametric_bh','p_spin_two_sided','q_spin_bh_within_outcome'}
    if not needed.issubset(df.columns):raise ValueError(f'Missing columns {sorted(needed-set(df.columns))}')
    if set(df.outcome)!=set(OUTCOMES):raise ValueError('Wrong outcome labels')
    df['gene']=df.gene.astype(str).str.strip().str.upper()
    if df.duplicated(['outcome','gene']).any():raise ValueError('Duplicated gene/outcome rows')
    expected=int(rep['n_genes'])
    for o in OUTCOMES:
        if len(df[df.outcome==o])!=expected:raise ValueError(f'Gene count for {o} differs from original Stage4D report')
    for c in ['p_spin_two_sided','p_parametric']:
        if not df[c].between(0,1).all() or df[c].isna().any():raise ValueError(f'Invalid p values in {c}')
    min_possible=1/(int(rep['spin']['n_permutations'])+1)
    if df['p_spin_two_sided'].min() < min_possible - 1e-8:raise ValueError('Spin p values inconsistent with permutation count')
    return df,rep,p,reportpath


def main():
    pa=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    pa.add_argument('--root',type=Path,default=Path('.'))
    pa.add_argument('--go-file',type=str,default=None,help='Offline Enrichr GO:0007601 GMT, or externally verified human GO list')
    pa.add_argument('--adult-list',type=str,default=None,help='OPTIONAL: verified ADULT V1/V2 genes extracted from Qian 2025 Supplementary Table 11, never mixed fetal data')
    args=pa.parse_args()
    root=args.root.resolve()
    out=root/'analysis'/'stage4e_targeted_visual_genes'
    out.mkdir(parents=True,exist_ok=True)
    allres,base,source_csv,source_report=load_spin_data(root)
    universe=set(allres.loc[allres.outcome==OUTCOMES[0],'gene'])
    go,go_meta=get_go_list(out,args.go_file)
    adult,adult_meta=get_optional_adult_list(args.adult_list)
    groups=[('GO_visual_perception_2025',go,go_meta)]
    if adult is not None:groups.append(('Adult_V1V2_Qian2025',adult,adult_meta))
    subframes=[]
    groupmeta=[]
    for name,genes,prov in groups:
        covered=sorted(set(genes)&universe)
        if len(covered)<3:
            raise ValueError(f'{name}: only {len(covered)} genes overlap AHBA. Refusing tiny/invalid target set.')
        if len(covered)>2500:raise ValueError(f'{name}: unexpected size; verify source')
        frame=allres[allres.gene.isin(covered)].copy()
        frame.insert(0,'gene_set',name)
        for o in OUTCOMES:
            ix=frame.outcome.eq(o)
            frame.loc[ix,'q_spin_bh_target_set_outcome']=bh(frame.loc[ix,'p_spin_two_sided'])
            frame.loc[ix,'q_ordinary_bh_target_set_outcome']=bh(frame.loc[ix,'p_parametric'])
        frame['targeted_set_exploratory_spin_hit']=frame.q_spin_bh_target_set_outcome < 0.05
        frame.sort_values(['outcome','p_spin_two_sided','gene'],inplace=True)
        frame.to_csv(out/(name+'_all_associations.csv'),index=False,encoding='utf-8-sig')
        subframes.append(frame)
        pd.Series(covered,name='gene').to_csv(out/(name+'_genes_in_AHBA.csv'),index=False,encoding='utf-8-sig')
        groupmeta.append({'set':name,'n_external_genes':len(set(genes)),'n_found_in_AHBA':len(covered),
                          'n_missing_from_AHBA':len(set(genes)-universe),
                          'provenance':prov})
    merged=pd.concat(subframes,ignore_index=True)
    # Conservative second view: deduplicate overlapping sets; BH on union of all target genes X all 3 outcomes.
    union=allres[allres.gene.isin(set(merged.gene))].copy().sort_values(['outcome','gene'])
    union['q_spin_bh_union_3outcomes']=bh(union.p_spin_two_sided)
    union['q_ordinary_bh_union_3outcomes']=bh(union.p_parametric)
    merged=merged.merge(union[['gene','outcome','q_spin_bh_union_3outcomes','q_ordinary_bh_union_3outcomes']],on=['gene','outcome'],how='left',validate='many_to_one')
    merged.sort_values(['gene_set','outcome','p_spin_two_sided','gene'],inplace=True)
    merged.to_csv(out/'all_targeted_gene_associations.csv',index=False,encoding='utf-8-sig')
    hits=merged[merged.q_spin_bh_target_set_outcome < 0.05].copy()
    hits.to_csv(out/'TARGETED_spin_BH05_exploratory_hits.csv',index=False,encoding='utf-8-sig')
    pooled=merged[merged.q_spin_bh_union_3outcomes < 0.05].copy()
    pooled.to_csv(out/'TARGETED_union3_spin_BH05_exploratory_hits.csv',index=False,encoding='utf-8-sig')
    top=merged.groupby(['gene_set','outcome'],sort=False,group_keys=False).head(20)
    top.to_csv(out/'targeted_top20_each_group_outcome.csv',index=False,encoding='utf-8-sig')
    summaries=[]
    for name,_,_ in groups:
        for o in OUTCOMES:
            f=merged[(merged.gene_set==name)&(merged.outcome==o)].sort_values('p_spin_two_sided')
            summaries.append({'gene_set':name,'outcome':o,'n_genes_tested':len(f),
                              'n_q_spin_bh_target_set_05':int((f.q_spin_bh_target_set_outcome<.05).sum()),
                              'n_q_ordinary_bh_target_set_05':int((f.q_ordinary_bh_target_set_outcome<.05).sum()),
                              'n_q_spin_bh_union_3outcomes_05':int((f.q_spin_bh_union_3outcomes<.05).sum()),
                              'best_spin_gene':str(f.iloc[0].gene),
                              'best_spin_p':float(f.iloc[0].p_spin_two_sided),
                              'best_spin_q_targeted':float(f.iloc[0].q_spin_bh_target_set_outcome),
                              'best_spin_q_union3':float(f.iloc[0].q_spin_bh_union_3outcomes)})
    summarydf=pd.DataFrame(summaries)
    summarydf.to_csv(out/'targeted_fdr_summary.csv',index=False,encoding='utf-8-sig')
    report={'status':'COMPLETE_POSTHOC_VISUAL_GENE_SET_SPIN_FDR',
            'completed_utc':datetime.now(timezone.utc).isoformat(),
            'python':sys.version.split()[0],
            'source_stage4d_all_csv':str(source_csv),'source_stage4d_all_csv_sha256':sha256(source_csv),
            'source_stage4d_report_sha256':sha256(source_report),
            'original_permutations':int(base['spin']['n_permutations']),
            'original_gene_universe_count':len(universe),'original_full_genome_spin_BH_hits':base.get('results',[]),
            'gene_sets':groupmeta,'outcomes':list(OUTCOMES),
            'targeted_union_genes':len(set(merged.gene)),
            'summary':summaries,
            'inferential_status':'POSTHOC EXPLORATORY ONLY. Gene sets selected after viewing full-transcriptome findings. Do NOT replace original Stage4C/D family, and do NOT call confirmed positive.',
            'multiple_comparisons':{'q_spin_bh_target_set_outcome':'BH on precomputed spatial spin p, within each pre-specified external gene set and phenotype',
                                    'q_spin_bh_union_3outcomes':'BH on unique union of targeted genes across ALL 3 phenotypes (no duplicated overlap)',
                                    'q_ordinary_bh_target_set_outcome':'BH on ordinary partial-correlation p, within target gene set and phenotype',
                                    'caution':'Empirical p precision limited by original 10000 rotations; gene co-expression and brain spatial statistics remain caveats.'},
            'adult_v1v2_note':('Adult gene set NOT run; supply an independently extracted adult-only Qian 2025 Supplementary Table 11 gene list for a second, separate exploratory analysis.' if adult is None else 'Adult candidate list provided by user; verify adult-only membership and enrichment direction independently.'),
            'original_reference_point':{'unique_clip_CRYZL2P':'Original primary standard-BH hit is CRYZL2P; standard BH q approximately 0.03855, spatial full-genome spin-BH not significant.'},
            'output_dir':str(out)}
    save_json(out/'stage4e_report.json',report)
    print('\nTargeted visual-gene-set reanalysis finished (POST HOC EXPLORATORY):')
    print(summarydf.to_string(index=False))
    print('\nFull-genome Stage4D values are UNCHANGED. New results:',out,flush=True)


if __name__=='__main__':
    try:main()
    except Exception as exc:
        print('\nERROR:',exc,file=sys.stderr)
        sys.exit(1)
