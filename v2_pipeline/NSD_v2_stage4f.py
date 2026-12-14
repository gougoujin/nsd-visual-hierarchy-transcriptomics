"""NSD v2 Stage 4F | python NSD_v2_stage4f.py [--root data/nsd/newresult]
One file, no network, reads Stage 4A/B/C/E. Dependencies: numpy pandas scikit-learn.
Run with both resolutions in --root, or set --atlas 400 / --atlas 200.
--null 1999 --repeats 30 are the defaults. Small debugging runs are not for inference.

Left hemisphere only. PC1 sign follows Stage 4B (positive with full R2).
The prediction endpoint is RHI, not PC1. Primary comparison: nested 1..3 PLS
on residual genes and RHI vs NCSNR + myelin + thickness + expansion.
Spatial null: sign flips in a Moran eigenbasis restricted to the residual
space of the reduced model. Conditional on the mask, design, spectral amplitudes
and folds. Assumes exchangeable signs, not an exact model of cortical noise.
The reduced fit for generating null maps uses the full mask ONLY for simulation.
Every predictive nuisance fit, feature scale, and PLS fit uses training rows.
The 30 extra partitions are dependent sensitivity checks. Donor folds start from
the existing abagen cache, not a new raw AHBA preprocessing per fold.
"""
import argparse
import json
import os
from datetime import datetime
from pathlib import Path
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"
import numpy as np
import pandas as pd
import sklearn
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

SEED = 20261103
ANATOMY = ["hcps1200_myelinmap", "hcps1200_thickness", "hill2010_evoexp"]


def cor(a, b):
    ok = np.isfinite(a) & np.isfinite(b)
    return np.corrcoef(a[ok], b[ok])[0, 1] if ok.sum() >= 3 else np.nan


def bh(p):
    p = np.asarray(p, float)
    if not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
        raise ValueError("Invalid p values")
    i = np.argsort(p)
    q = p[i] * len(p) / np.arange(1, len(p)+1)
    return np.minimum(1, np.minimum.accumulate(q[::-1])[::-1])[np.argsort(i)]


def unit_scale(x):
    sd = x.std(axis=0)
    return np.where(sd < 1e-12, 1., sd)


def pc1(x, anchor, test=None):
    # Exact first PC via the smaller parcel Gram matrix.
    mu, sd = x.mean(0), unit_scale(x)
    z = (x-mu)/sd
    v = np.linalg.eigh(z @ z.T)[1][:, -1]
    v *= 1 if cor(v, anchor) >= 0 else -1
    if test is None:
        return v
    return ((test-mu)/sd) @ (z.T @ v)


def spectral_maps(y, c, d, count, seed, local=False):
    # B columns are orthonormal, B.T @ C = 0, B.T @ W @ B diagonal.
    if np.linalg.matrix_rank(c) != c.shape[1]:
        raise ValueError("Rank-deficient covariates")
    u = np.linalg.qr(c, mode="complete")[0][:, c.shape[1]:]
    w = np.exp(-d / np.median(np.sort(d, axis=1)[:, 5])) if local else 1/(d+np.eye(len(d)))
    np.fill_diagonal(w, 0.)
    b = u @ np.linalg.eigh(u.T @ w @ u)[1]
    a = b.T @ y
    e = b @ a
    signs = np.random.default_rng(seed).choice([-1., 1.], (len(a), count))
    r = b @ (a[:, None]*signs)
    # Audit reduced coefficients, residual sum of squares and spatial quadratic form.
    np.testing.assert_allclose(c.T @ r, 0., atol=1e-8)
    np.testing.assert_allclose((r*r).sum(0), e@e, atol=1e-9)
    np.testing.assert_allclose((r*(w@r)).sum(0), e@w@e, atol=1e-9)
    return (y-e)[:, None] + r


def predict(x, c, y, tr, te, external=None):
    """Fold-local OLS + PLS1 path (0,1,2,3 components) for many responses.
    Orthogonalising K y, K^2 y, K^3 y on TRAIN only gives the univariate PLS
    fitted values. Each column is an independent response, never a PLS2 fit.
    """
    h = c @ np.linalg.pinv(c[tr])
    base = h @ y[tr]
    r = y[tr] - base[tr]
    z = x - h @ x[tr]
    if external is not None:
        z[te] = external[te] - h[te] @ x[tr]
    z /= unit_scale(z[tr])
    k = z @ z[tr].T
    path = [base[te]]
    basis = []
    s = r
    for _ in range(3):
        q = k @ s
        for v in basis:
            q -= v * (v[tr]*q[tr]).sum(0)
        q /= np.maximum(np.linalg.norm(q[tr], axis=0), 1e-14)
        basis.append(q)
        s = q[tr]
        path.append(path[-1] + q[te]*(s*r).sum(0))
    return np.stack(path, axis=2)


def blocks(xyz, seed, first):
    xyz = StandardScaler().fit_transform(xyz)
    outer = KMeans(5, random_state=seed, n_init=30 if first else 1).fit_predict(xyz)
    inner = np.full((len(xyz), 5), -1)
    for f in range(5):
        m = outer != f
        inner[m, f] = KMeans(4, random_state=seed+f, n_init=10).fit_predict(xyz[m])
    return outer, inner


def nested(x, c, y, folds, external=None):
    outer, inner = folds
    out = np.full((*y.shape, 3), np.nan)
    choices = np.empty((5, 2), int)
    for f in range(5):
        tr = outer != f
        err = np.zeros((y.shape[1], 4))
        for g in range(4):
            val = inner[:, f] == g
            pred = predict(x, c, y, tr & ~val, val)
            err += ((pred-y[val, :, None])**2).sum(0)
        pred = predict(x, c, y, tr, ~tr, external)
        ks = np.c_[np.zeros(len(err), int), 1+err[:, 1:].argmin(1), err.argmin(1)]
        choices[f] = ks[0, 1:]
        out[~tr] = np.take_along_axis(pred, ks[None], axis=2)
    if external is None and not np.isfinite(out).all():
        raise ValueError("Non-finite predictions")
    return out, choices


def r2(y, pred):
    return 1 - ((y[:, :, None]-pred)**2).sum(0)/((y-y.mean(0))**2).sum(0)[:, None]


def testrow(test, a):
    return dict(test=test, observed=a[0], n_null=len(a)-1,
                p_upper=(1+np.sum(a[1:] >= a[0]-1e-12))/len(a),
                null_median=np.median(a[1:]), null_q95=np.quantile(a[1:], .95))


def prediction_suite(x, c, y, xyz, d, ids, args, save):
    nulls, tests, rows, deltas = {}, [], [], []
    fixed = blocks(xyz, SEED, True)
    oof = pd.DataFrame(dict(id=ids, rhi=y, outer=fixed[0]))
    for f, v in enumerate(fixed[1].T):
        oof[f"inner_{f}"] = v
    for name, design in [("genes_only", c[:, :1]), ("adjusted", c)]:
        sims = spectral_maps(y, design, d, args.null, SEED)
        local = spectral_maps(y, design, d, args.null, SEED+1, True)
        targets = np.column_stack([y, sims, local])
        pred, ks = nested(x, design, targets, fixed)
        scores = r2(targets, pred)
        for j, label in enumerate(["base", "pls123", "pls0123"]):
            oof[name+"_"+label] = pred[:, 0, j]
            rows.append(dict(model=name, partition=0, variant=label, r2=scores[0, j],
                             r=cor(y, pred[:, 0, j]), delta=scores[0, j]-scores[0, 0],
                             k=" ".join(map(str, ks[:, j-1])) if j else "0"))
        for j, label in [(1, "pls123"), (2, "pls0123")]:
            stat = scores[:, j].copy()
            if name == "adjusted":
                stat -= scores[:, 0]
            for tag, values in [("inverse", stat[1:args.null+1]), ("local", stat[args.null+1:])]:
                key = f"{name}_{label}_{tag}"
                nulls[key] = values
                tests.append(testrow(key, np.r_[stat[0], values]))
    save("predictions", oof)
    # Same null draw across all partitions. Do not treat partitions as independent.
    targets = np.column_stack([y, sims])
    for step in range(1, args.repeats+1):
        pred, ks = nested(x, c, targets, blocks(xyz, SEED+step, False))
        sc = r2(targets, pred)
        deltas.append(sc[:, 1:]-sc[:, :1])
        for j, label in enumerate(["base", "pls123", "pls0123"]):
            rows.append(dict(model="adjusted", partition=step, variant=label, r2=sc[0, j],
                             r=cor(y, pred[:, 0, j]), delta=sc[0, j]-sc[0, 0],
                             k=" ".join(map(str, ks[:, j-1])) if j else "0"))
        if step % 5 == 0:
            print("  repeated partitions", step, flush=True)
    for j, v in enumerate(np.median(deltas, axis=0).T):
        key = ["median_delta_pls123", "median_delta_pls0123"][j]
        nulls[key] = v[1:]
        tests.append(testrow(key, v))
    save("spatial_tests", tests)
    save("null_draws", pd.DataFrame(nulls))
    save("cv", rows)
    return tests


def spin(x, y, c, spins, mask):
    """Rotate full LH PC1, re-fit covariates on each rotation's finite overlap."""
    take = mask & np.isfinite(y) & np.isfinite(c).all(1)
    z = np.vstack((x[take], x[spins[:, take]]))
    valid = np.isfinite(z)
    n = valid.sum(1)
    design = c[take]
    pair = np.stack((np.nan_to_num(z), valid*y[take]), axis=2)
    # Batched least squares for each pattern of missing sampled parcels.
    gram = valid @ (design[:, :, None]*design[:, None, :]).reshape(len(design), -1)
    gram = gram.reshape(len(z), c.shape[1], c.shape[1])
    coef = np.linalg.pinv(gram, hermitian=True) @ (design.T @ pair)
    res = (pair - design @ coef)*valid[:, :, None]
    a, b = res[:, :, 0], res[:, :, 1]
    den = np.linalg.norm(a, axis=1)*np.linalg.norm(b, axis=1)
    rs = np.divide((a*b).sum(1), den, out=np.full(len(z), np.nan), where=den>1e-13)
    use = (n[1:] >= 20) & np.isfinite(rs[1:])
    p = np.nan
    if n[0] >= 20 and np.isfinite(rs[0]) and use.any():
        p = (1+(abs(rs[1:][use]) >= abs(rs[0])-1e-12).sum())/(1+use.sum())
    return dict(n=n[0], r=rs[0], p_spin_2s=p, valid_spins=use.sum())


def associations(f, x, c, spins, save):
    y, rel = f.rhi.values, f.full_r2.values
    primary = (rel >= .02) & np.isfinite(y)
    vis = f.network.values == "Vis"
    masks = {"primary": primary, "ge01": rel >= .01, "ge03": rel >= .03,
             "atlas_Vis_only": vis, "Wang_overlap_only": f.wang_any_frac.values > 0,
             "primary_nonVis": primary & ~vis, "all8": primary & (f.n_rhi.values == 8),
             "exclude_V1V2": primary & (f.wang_V1V2_frac.values == 0),
             "exclude_V1_to_hV4": primary & ((f.wang_V1V2_frac+f.wang_V3hV4_frac).values == 0)}
    variants = {"rhi": y, "rhi_parcel_all": f.rhi_parcel_all.values}
    for prefix in ("unique", "only"):
        l, m, h = np.maximum(f[[prefix+"_"+v for v in ("low","mid","clip")]].values.T, 0.)
        variants[prefix+"_positive"] = np.divide(m+2*h, l+m+h,
                                                out=np.full(len(f), np.nan), where=l+m+h>1e-6)
    rows = []
    for scope, mask in masks.items():
        for variant, target in variants.items():
            if scope != "primary" and variant != "rhi":
                continue
            for name, design in [("raw", c[:, :1]), ("snr", c[:, :2]), ("joint", c)]:
                s = spin(x, target, design, spins, mask)
                rows.append(dict(mask=scope, outcome=variant, covariates=name,
                                 agreement_rhi=cor(target[mask], y[mask]), **s))
    df = pd.DataFrame(rows)
    ok = df.p_spin_2s.notna()
    df.loc[ok, "q_BH_within_atlas"] = bh(df.p_spin_2s[ok])
    save("pc1", df)


def extra_cv(f, x, c, xyz, d, args, save):
    """Secondary, fixed-split sensitivity tests with their own BH family."""
    y, rel = f.rhi.values, f.full_r2.values
    v = rel >= .02
    no12 = f.wang_V1V2_frac.values == 0
    no14 = no12 & (f.wang_V3hV4_frac.values == 0)
    rows = []
    for label, eligible, target, design in [
        ("ge01", rel >= .01, y, c), ("ge03", rel >= .03, y, c),
        ("exclude_V1V2", v & no12, y, c), ("exclude_V1_to_hV4", v & no14, y, c),
        ("parcel_ratio", v, f.rhi_parcel_all.values, c),
        ("Wang_any_no_R2_cut", f.wang_any_frac.values > 0, y, c),
        ("add_full_R2", v, y, np.c_[c, rel])]:
        use = eligible & np.isfinite(target) & np.isfinite(x).all(1)
        b, t, dist = design[use], target[use], d[np.ix_(use, use)]
        folds = blocks(xyz[use], SEED, True)
        # Avoid fitting 3 residual components on underdetermined inner folds.
        if min(((folds[0]!=k) & (folds[1][:, k]!=g)).sum()
               for k in range(5) for g in range(4)) <= b.shape[1]+3:
            rows.append(dict(test=label,n=len(t),status="too few training parcels"))
            continue
        maps = np.c_[t, spectral_maps(t,b,dist,args.null,SEED)]
        pred, _ = nested(x[use], b, maps, folds)
        sc = r2(maps, pred)
        rows.append(dict(n=len(t), status="ok", base=sc[0,0], augmented=sc[0,1],
                         **testrow(label, sc[:,1]-sc[:,0])))
    df = pd.DataFrame(rows)
    ok = df.status == "ok"
    df.loc[ok, "q_BH_secondary"] = bh(df.p_upper[ok])
    save("sensitivity_cv", df)


def heldout(f, subjects, cache, x, c, xyz, save):
    """Unit AND spatial holdout. Predictions use no held-out outcome.
    Donors have no donor-specific fMRI. They test expression transport only.
    """
    rows, details = [], []
    y = f.rhi.values
    rel = f.full_r2.values

    def score(kind, unit, mask, train_y, test_y, design, train_x, test_x, anchor):
        # Eligibility & inner/outer folds are chosen before test outcomes are read.
        have = np.isfinite(train_x).all(1)
        use = mask & have & np.isfinite(train_y) & np.isfinite(design).all(1)
        tr, ext = train_x[use], test_x[use]
        folds = blocks(xyz[use], SEED, True)
        oof, _ = nested(tr, design[use], train_y[use, None], folds, ext)
        pred = oof[:, 0, :2]
        pc = pc1(train_x[have], anchor[have], ext)
        target = test_y[use]
        valid = np.isfinite(target) & np.isfinite(pred).all(1) & np.isfinite(pc)
        v, p = target[valid], pred[valid]
        if len(v) < 5:
            raise ValueError(f"Too few parcels in {unit}")
        base, aug = r2(v[:, None], p[:, None, :])[0]
        rows.append(dict(kind=kind, held_out=unit, genes=tr.shape[1], n_train_mask=use.sum(), n_eval=len(v),
                         pc1_r=cor(pc[valid], v), base_r2=base, augmented_r2=aug,
                         delta=aug-base, augmented_r=cor(p[:, 1], v)))
        details.append(pd.DataFrame(dict(kind=kind, held_out=unit, id=f.id.values[use],
                                         outer=folds[0], evaluate=valid, target=target,
                                         pc1_projection=pc, base=pred[:, 0], augmented=pred[:, 1])))

    def wide(name):
        return subjects.loc[subjects["map"] == name].pivot(
            index="id", columns="subject", values="value").reindex(f.id)
    ys, rs, sn = [wide(k) for k in ("rhi", "full_r2", "ncsnr")]
    for table, ref in [(ys, y), (rs, rel), (sn, c[:, 1])]:
        np.testing.assert_allclose(table.mean(1), ref, atol=1e-7, equal_nan=True)
    for unit in ys.columns:
        ty, anchor, noise = [tab.drop(columns=unit).mean(1).values for tab in (ys, rs, sn)]
        design = c.copy()
        design[:, 1] = noise
        score("subject", unit, anchor >= .02, ty, ys[unit].values, design, x, x, anchor)

    total, count = np.zeros_like(x), np.zeros(x.shape, np.int16)
    shared = np.ones(x.shape[1], bool)
    for unit in cache["donors"]:
        ar = cache["donor_"+unit]
        # Coverage only, independent of RHI. Do not discard an entire donor
        # because a single gene is unmeasured across all of their parcels.
        shared &= np.isfinite(ar[np.isfinite(ar).any(1)]).all(0)
        total += np.nan_to_num(ar)
        count += np.isfinite(ar)
    np.testing.assert_allclose((total / np.maximum(count, 1))[count>0], x[count>0],
                               rtol=1e-5, atol=1e-6)
    save("donor_excluded_genes", pd.DataFrame({"gene":cache["genes"][~shared]}))
    for unit in cache["donors"]:
        ext = cache["donor_"+unit].astype(float)
        rem = count - np.isfinite(ext)
        train = np.divide(total-np.nan_to_num(ext), rem, out=np.full_like(x, np.nan), where=rem>0)
        score("donor", unit, rel >= .02, y, y, c, train[:, shared], ext[:, shared], rel)
    save("heldout", rows)
    save("heldout_predictions", pd.concat(details, ignore_index=True))


def audit_e(folder, save):
    # Recalculate BH on the existing symmetric Stage 4E spatial p-values.
    rows = []
    def record(df, pcol, kind):
        for scope, g in df.groupby("scope"):
            q = bh(g[pcol])
            rows.append(dict(scope=scope, family=kind, test=pcol, n=len(g),
                             min_q=q.min(), significant=int((q < .05).sum())))
    go = sorted(folder.glob("symmetric_GO_*_RHI.csv"))
    if len(go) != 2:
        raise FileNotFoundError(f"Expected two symmetric GO tables in {folder}")
    for file in go:
        record(pd.read_csv(file), "p_spin_x", "GO")
    cells = pd.read_csv(folder/"symmetric_celltypes_14_audit.csv")
    for p in ["p_spin_x_cScore", "p_spin_x_ES"]:
        record(cells, p, "cell")
    save("enrichment_BH", rows)
    maps = pd.read_csv(folder/"variogram_x_neuromaps_visresp.csv")
    for col in ["p_spin_x", "p_vario_x", "p_spin_x_ncsnr", "p_vario_x_ncsnr"]:
        maps["q"+col[1:]+"_BH"] = maps.groupby("scope")[col].transform(bh)
    save("neuromaps_BH", maps)


def run(args, atlas, out):
    a, b, cdir, e = [args.root/f"stage4{part}_schaefer{atlas}" for part in ("a","b","c","e_audit")]
    print("Schaefer", atlas, flush=True)
    def save(label, table):
        pd.DataFrame(table).to_csv(out/f"{atlas}_{label}.csv", index=False, encoding="utf-8-sig")

    f = pd.read_csv(a/"functional_all_parcels.csv").query("hemisphere=='L'").sort_values("id")
    genes = pd.read_csv(a/"aligned_left_function_and_genes.csv").set_index("id")
    if not f.id.is_unique or len(f)*2 != int(atlas) or not genes.index.isin(f.id).all():
        raise ValueError("Check atlas and parcel IDs")
    ids = f.id.values
    maps = pd.read_csv(cdir/"neuromaps_parcellated_lh.csv").set_index("id").loc[ids, ANATOMY]
    design = np.column_stack([np.ones(len(f)), f.ncsnr, maps])
    with np.load(a/"pairwise_distances_lh.npz") as geo:
        np.testing.assert_array_equal(geo["parcel_ids"], ids)
        xyz, d = geo["mni_xyz"], geo["dist_sphere_mm"]
    candidates = list(b.glob(f"spin_indices_schaefer{atlas}_n10000_seed{SEED}_*.npy"))
    if len(candidates) != 1:
        raise ValueError(f"Expected one 10000-spin file in {b}, found {len(candidates)}")
    spins = np.load(candidates[0])
    if spins.shape != (10000,len(f)) or not (np.sort(spins, axis=1)==np.arange(len(f))).all():
        raise ValueError("Spin index mismatch")
    with np.load(a/"ahba_donor_expression_cache.npz") as cache:
        if "parcel_ids_all_lh" in cache:
            np.testing.assert_array_equal(cache["parcel_ids_all_lh"], ids)
            np.testing.assert_array_equal(cache["parcel_ids_sampled_lh"], np.sort(genes.index))
        else:
            # Legacy Schaefer-200 cache has no IDs. Verify counts and pooled data.
            counts = pd.read_csv(a/"ahba_tissue_sample_counts.csv", index_col=0)
            np.testing.assert_array_equal(counts.loc[ids, cache["donors"]].values, cache["counts"])
            np.testing.assert_array_equal(ids, np.sort(genes.index))
        x = genes.loc[:, cache["genes"]].reindex(ids).to_numpy(float)
        have = np.isfinite(x).all(1)
        if have.sum() != len(genes):
            raise ValueError("Incomplete gene table")
        del genes
        y = f.rhi.values
        primary = have & (f.full_r2.values >= .02) & np.isfinite(y)
        if not np.isfinite(design[primary]).all():
            raise ValueError("Missing primary covariates")
        pc = np.full(len(f), np.nan)
        pc[have] = pc1(x[have], f.full_r2.values[have])
        save("mask", dict(id=ids, name=f.name, full_r2=f.full_r2, rhi=y, pc1=pc,
                          sampled=have, included=primary, n_rhi=f.n_rhi))
        audit_e(e, save)
        associations(f, pc, design, spins, save)
        print("  n =", primary.sum(), "genes =", x.shape[1], "subject/donor validation", flush=True)
        heldout(f, pd.read_csv(a/"parcel_by_subject.csv"), cache, x, design, xyz, save)
    print("  spatial randomizations per kernel =", args.null, flush=True)
    tests = prediction_suite(x[primary], design[primary], y[primary], xyz[primary],
                             d[np.ix_(primary, primary)], ids[primary], args, save)
    extra_cv(f, x, design, xyz, d, args, save)
    return [dict(atlas=atlas, n=int(primary.sum()), **v) for v in tests]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("data/nsd/newresult"))
    p.add_argument("--atlas", choices=["400","200","both"], default="both")
    p.add_argument("--null", type=int, default=1999)
    p.add_argument("--repeats", type=int, default=30)
    args = p.parse_args()
    if args.null < 1 or args.repeats < 1:
        p.error("null and repeats must both be positive")
    if not args.root.is_dir():
        p.error(f"Missing --root {args.root}")
    out = args.root/"stage4f"/datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True)
    info = dict(seed=SEED, atlas=args.atlas, n_null=args.null, repeats=args.repeats,
                numpy=np.__version__, sklearn=sklearn.__version__, pandas=pd.__version__,
                analysis="stage4f_v1", spatial_weights="inverse sphere distance, exponential sensitivity",
                baseline=["intercept","ncsnr"]+ANATOMY, complete=False)
    def log():
        (out/"run.json").write_text(json.dumps(info, indent=2), encoding="utf8")
    log()
    atlases = ["400","200"] if args.atlas == "both" else [args.atlas]
    results = pd.DataFrame([v for atlas in atlases for v in run(args, atlas, out)])
    results["q_BH_all_reported_CV_tests"] = bh(results.p_upper)
    results.to_csv(out/"summary.csv", index=False, encoding="utf-8-sig")
    info["complete"] = True
    log()
    print(results.to_string(index=False))
    print("Completed:", out.resolve())


if __name__ == "__main__":
    main()
