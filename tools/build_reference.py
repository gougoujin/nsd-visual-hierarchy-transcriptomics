"""Export parcel-matched NSD references for NOD from one completed two-atlas run."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd

def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nsd-root", type=Path, default=Path("data/nsd"))
    parser.add_argument("--run", type=Path, required=True, help="Completed stage4f timestamp directory")
    args = parser.parse_args()
    base = args.nsd_root / "newresult"
    run = args.run.resolve()
    meta = json.loads((run / "run.json").read_text(encoding="utf-8-sig"))
    if not (meta["complete"] and meta["atlas"] == "both" and meta["n_null"] == 1999 and meta["repeats"] == 30):
        raise ValueError("Expected a complete two-atlas run with the manuscript settings.")
    if len(pd.read_csv(run/"summary.csv")) != 20:
        raise ValueError("Incomplete prediction family")
    out = base / "reference"
    out.mkdir(parents=True, exist_ok=True)
    record = out / "source.json"
    record.unlink(missing_ok=True)
    hashes = {}
    for a in (400,200):
        source = base / f"stage4a_schaefer{a}"
        mask = pd.read_csv(run/f"{a}_mask.csv").set_index("id",verify_integrity=True)
        f = pd.read_csv(source/"functional_all_parcels.csv").query("hemisphere=='L'").set_index("id",verify_integrity=True).loc[mask.index]
        maps = pd.read_csv(base/f"stage4c_schaefer{a}"/"neuromaps_parcellated_lh.csv").set_index("id",verify_integrity=True)
        oof = pd.read_csv(run/f"{a}_predictions.csv").set_index("id",verify_integrity=True)
        if mask.included.dtype != bool or not f.name.equals(mask.name) or len(f)!=a//2:
            raise ValueError("Invalid NSD parcel identifiers or eligibility")
        np.testing.assert_allclose(f[["full_r2","rhi"]], mask[["full_r2","rhi"]],equal_nan=True)
        np.testing.assert_array_equal(oof.index,mask.index[mask.included])
        np.testing.assert_allclose(oof.rhi,mask.loc[oof.index,"rhi"])
        ref = mask.rename(columns={"rhi":"nsd_rhi","full_r2":"nsd_full_r2"})
        ref = ref.join(f[["wang_V1V2_frac","wang_V3hV4_frac","ncsnr","network"]])
        ref = ref.join(maps[["hcps1200_myelinmap","hcps1200_thickness","hill2010_evoexp"]])
        ref = ref.join(oof[["outer","genes_only_pls123","adjusted_base","adjusted_pls123"]])
        if not np.isfinite(ref.loc[mask.included,["pc1","adjusted_base","adjusted_pls123"]]).all().all():
            raise ValueError("Incomplete NSD reference")
        ref.to_csv(out/f"ref{a}.csv")
        with np.load(source/"pairwise_distances_lh.npz") as geo:
            np.testing.assert_array_equal(geo["parcel_ids"],mask.index)
            np.savez_compressed(out/f"geo{a}.npz",ids=mask.index.to_numpy(),d=geo["dist_sphere_mm"].astype(float))
        for name in (f"ref{a}.csv",f"geo{a}.npz"):
            hashes[name]=digest(out/name)
    record.write_text(json.dumps(dict(run=run.name,files=hashes),indent=2),encoding="utf-8")
    print("Reference tables written to",out)

if __name__ == "__main__":
    main()
