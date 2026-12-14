"""Build the annotations used by NSD v2 from local files or opt-in public downloads."""
import argparse
import importlib.util
from pathlib import Path
import pandas as pd

def legacy(filename):
    path = Path(__file__).resolve().parents[1]/"v1_pipeline"/filename
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--nsd-root",type=Path,default=Path("data/nsd"))
    ap.add_argument("--download",action="store_true",help="Retrieve missing GO and Allen resources, including a large HDF5 file")
    args = ap.parse_args()
    root = args.nsd_root
    gd = root/"analysis/stage4f_pathways_modules/gmt"
    wd = root/"analysis/stage4j_allen_celltypes"
    gd.mkdir(parents=True,exist_ok=True)
    (wd/"reference").mkdir(parents=True,exist_ok=True)
    for name in ["GO_Biological_Process_2025","GO_Cellular_Component_2025"]:
        cache=gd/(name+".gmt")
        if not cache.is_file() and not args.download:
            raise FileNotFoundError(cache)
        legacy("09_pathways_modules.py").retrieve_gmt(name,cache,None)
    if (wd/"WHB_supercluster_expression.npz").is_file():
        print("Reusing existing WHB cache.")
        return
    atlas=root/"newresult/stage4a_schaefer200"
    meta=set(pd.read_csv(atlas/"functional_all_parcels.csv",nrows=0))
    genes=[g for g in pd.read_csv(atlas/"aligned_left_function_and_genes.csv",nrows=0) if g not in meta]
    whb=legacy("NSD_stage4j_allen_celltypes.py")
    gene_file=wd/"reference/WHB_gene.csv"
    stats=wd/"reference/precomputed_stats.siletti.training.h5"
    for file,url in [(gene_file,whb.WHB_GENE_URL),(stats,whb.WHB_STATS_URL)]:
        if not file.is_file():
            if not args.download:
                raise FileNotFoundError(file)
            whb.fetch(url,file,allow_large=True)
    gene_ids,_,_=whb.load_gene_metadata(gene_file,genes)
    whb.summarize_whb_stats(stats,gene_ids,genes,wd)

if __name__=="__main__":
    main()
