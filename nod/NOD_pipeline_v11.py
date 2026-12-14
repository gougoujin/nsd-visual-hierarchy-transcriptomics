"""NOD v1.1. Validate run, image and map identity, extract features, fit encoding models
and aggregate left-hemisphere parcels. Network access for weights is opt-in."""
from __future__ import annotations
import argparse, csv, hashlib, json, math, os, re, sys, traceback, zipfile, gzip, struct
import xml.etree.ElementTree as ET
from pathlib import Path
from collections import Counter, defaultdict
from datetime import datetime
from importlib.metadata import version, PackageNotFoundError
import numpy as np
from tqdm import tqdm

SEED = 20261103
SURF = 32492
DIMS = dict(low=576, mid=4096, clip=768)
GROUPS = [(k, k+".npy", n) for k,n in DIMS.items()]
RUN = re.compile(r"ses-(imagenet\d+|coco)_task-(imagenet|coco)_run-(\d+)_")
IMAGE = re.compile(r"(?:n\d{8}_\d+|(?:COCO_\w+?20\d\d_)?\d{12})\.jpe?g", re.I)
VERSION = "NOD-1.0"
def require(ok, message):
    if not ok:
        raise ValueError(message)

def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()

def js(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf8")
    tmp.replace(path)

def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))

def table(path, sep=","):
    with path.open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f, delimiter=sep))

def write(path, rows):
    if not rows:
        return
    tmp=path.with_suffix(".writing")
    with tmp.open("w",encoding="utf-8-sig",newline="") as f:
        out=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        out.writeheader()
        out.writerows(rows)
    tmp.replace(path)

def bundle(out):
    path = out/"NOD_review.zip"
    with zipfile.ZipFile(path.with_suffix(".tmp"),"w",zipfile.ZIP_DEFLATED) as z:
        for folder in ["audit","reports"]:
            for f in sorted((out/folder).glob("*")):
                if f.suffix in (".csv",".json",".txt") and f.name not in ("trials.csv","images.csv"):
                    z.write(f,folder+"/"+f.name)
    path.with_suffix(".tmp").replace(path)
    print("Review:",path,flush=True)

def token(s):
    matches=IMAGE.findall(str(s))
    if len(matches)!=1:
        return ""
    return matches[0].lower().replace(".jpeg",".jpg").split("_")[-1] if matches[0].upper().startswith("COCO_") else matches[0].lower().replace(".jpeg",".jpg")

def alignment(events, text, mapnames, coco):
    field="condition" if coco else "stim_file"
    paths={}
    for i,row in enumerate(events):
        item=row[field].strip().replace("\\","/")
        if item.lower() in ("n/a","na","none",""):
            continue
        key=token(item)
        require(key and key not in paths,"event filename missing or duplicated: "+item)
        paths[key]=(i,"stimuli/"+item.removeprefix("stimuli/"),row["trial_type"])
    labels=[token(s) for s in IMAGE.findall(text)]
    count=120 if coco else 100
    require(len(labels)==len(paths)==count and set(labels)==set(paths),
            f"label/event mismatch ({len(labels)} labels, {len(paths)} events); examples {text[:100]!r} / {list(paths)[:2]}")
    require(len(mapnames)==count, f"map count {len(mapnames)} vs {count}")
    mapped=[token(s) for s in mapnames]
    if any(mapped):
        require(mapped==labels, f"CIFTI and label order differ. First names {list(mapnames)[:2]}, {labels[:2]}")
        evidence="CIFTI+label+event"
    else:
        # Author supplied a companion label file. Never infer beta order from the randomized event order.
        require(all(re.fullmatch(r"(?:map|scalar|image|series|index)?[\s_#-]*\d*\.?0*",str(v).strip(),re.I)
                    for v in mapnames), f"Unrecognised CIFTI names {list(mapnames)[:3]}")
        evidence="label+event_generic_axis"
    if not coco:
        require(labels==list(paths), "ImageNet beta labels differ from presentation order")
    return [paths[k] for k in labels],evidence

def read_beta(path):
    import nibabel as nib
    im=nib.load(str(path))
    require(isinstance(im,nib.Cifti2Image) and len(im.shape)==2,"Expected CIFTI-2 scalar matrix")
    ax=im.header.get_axis(1)
    lh="CIFTI_STRUCTURE_CORTEX_LEFT"
    require(ax.nvertices.get(lh)==SURF,"Expected left fsLR 32k surface, found "+str(ax.nvertices))
    col=np.flatnonzero(ax.name==lh)
    vert=np.asarray(ax.vertex[col],int)
    require(len(col)>0 and len(np.unique(vert))==len(col) and vert.min()>=0 and vert.max()<SURF,
            "Bad surface vertex index")
    order=np.argsort(vert)
    # The on-disk grayordinate order is not the full fsLR vertex order.
    a=np.ascontiguousarray(np.asarray(im.dataobj,dtype=np.float32)[:,col[order]])
    return a,vert[order],list(map(str,im.header.get_axis(0).name))

def colcorr(a,b):
    a=a-a.mean(0)
    b=b-b.mean(0)
    den=np.sqrt((a*a).sum(0)*(b*b).sum(0))
    return np.divide((a*b).sum(0),den,out=np.full_like(den,np.nan),where=den>1e-10)

def finite_stat(v):
    v=v[np.isfinite(v)]
    return float(np.median(v)) if len(v) else None

def norm(y):
    a=y-y.mean(0)
    return a/np.maximum(a.std(0),1e-8)

def overlap(nsd, coco_names, folder):
    paths=[nsd/"analysis"/"trial_image_index"/f"subj{i:02d}_trial_to_image.csv" for i in range(1,9)]
    lookup=nsd/"nsddata"/"experiments"/"nsd"/"nsd_stim_info_merged.csv"
    seen=defaultdict(set)
    covered=[]
    for path in paths:
        if not path.is_file():
            continue
        with path.open(encoding="utf-8-sig",newline="") as f:
            reader=csv.DictReader(f)
            if "cocoId" not in reader.fieldnames:
                continue
            total=0
            for row in reader:
                if row["cocoId"]:
                    seen[int(float(row["cocoId"]))].add(path.name[:6])
                    total+=1
            if total==[40,40,32,30,40,32,40,30][int(path.name[4:6])-1]*750:
                covered.append(path.name[:6])
    catalog=set()
    if lookup.is_file():
        with lookup.open(encoding="utf-8-sig",newline="") as f:
            for row in csv.DictReader(f):
                if row.get("cocoId"):
                    catalog.add(int(float(row["cocoId"])))
    rows=[]
    for name in sorted(coco_names):
        k=int(Path(name).stem)
        rows.append(dict(file=name,coco_id=k,in_catalog=int(k in catalog) if catalog else "",
                         nsd_subjects=" ".join(sorted(seen[k])),
                         seen=int(bool(seen[k])) if len(covered)==8 or seen[k] else ""))
    write(folder/"coco_overlap.csv",rows)
    return dict(trial_tables=len(covered), seen_by_NSD=sum(r["seen"]==1 for r in rows) if len(covered)==8 else None,
                in_NSD_catalog=sum(r["in_catalog"]==1 for r in rows) if catalog else None)

def run_files(root, subjects):
    manifest=root/"_manifest"/"nod_selected_objects.csv"
    if manifest.exists():
        keys=[v["Key"] for v in table(manifest) if v["Key"].endswith(("_beta.dscalar.nii","_label.txt","_events.tsv"))]
    else:
        keys=[]
        for s in subjects:
            for folder,glob in [(root/s,"**/*_events.tsv"),(root/"derivatives"/"ciftify"/s/"results","**/*_beta.dscalar.nii"),
                                (root/"derivatives"/"ciftify"/s/"results","**/*_label.txt")]:
                keys.extend(p.relative_to(root).as_posix() for p in folder.glob(glob))
    groups=defaultdict(dict)
    for key in keys:
        path=Path(key)
        m=RUN.search(path.name)
        sub=next((v for v in path.parts if re.fullmatch(r"sub-\d\d",v)),None)
        if m is None or sub not in subjects:
            continue
        ses,task,num=m.groups()
        require(ses.startswith(task) and not path.is_absolute() and ".." not in path.parts, key)
        name="beta" if key.endswith(".nii") else "events" if key.endswith(".tsv") else "label"
        run=groups[(sub,ses,int(num))]
        require(name not in run,"Duplicate key "+key)
        run[name]=key
    return {k:v for k,v in groups.items() if "beta" in v or "label" in v}

def audit(args, root, nsd, out, subjects):
    from PIL import Image
    folder=out/"audit"
    folder.mkdir(exist_ok=True,parents=True)
    status=folder/"status.json"
    js(status,dict(complete=False,subjects=subjects))
    groups=run_files(root,subjects)
    info=table(root/"stimuli"/"coco"/"coco_images.csv")
    by_id={int(r["index"]):token(r["stim"]) for r in info}
    require(len(by_id)==len(set(by_id.values()))==120, "Invalid COCO index")
    rows, trials, errors, repeats, samples=[],[],[],[],[]
    ref=None
    coco_offset=None
    used=set()
    summary=dict(complete=False,version=VERSION,subjects=subjects,expected_imagenet=4000*len(subjects),
                 expected_coco=120,runs_found=len(groups),index_source="companion labels checked against events and scalar names")
    for sub in subjects:
        expected={(sub,f"imagenet{s:02}",i) for s in range(1,5) for i in range(1,11)}
        expected.update((sub,"coco",i) for i in range(1,11 if sub=="sub-01" else 12))
        actual={k for k in groups if k[0]==sub}
        if expected!=actual:
            errors.append(f"{sub} missing {sorted(expected-actual)} unexpected {sorted(actual-expected)}")
    for sub in subjects:
        coco_arrays=[]
        im_names=set()
        for k in tqdm(sorted(v for v in groups if v[0]==sub),desc=f"{sub} beta QC"):
            _,ses,num=k
            files=groups[k]
            isc=ses=="coco"
            try:
                text=(root/files["label"]).read_text(encoding="utf-8-sig")
                events=table(root/files["events"],"\t")
                a,vertices,names=read_beta(root/files["beta"])
                if num==1 and len(samples)<12:
                    samples.append(dict(subject=sub,session=ses,shape=list(a.shape),maps=names[:3],
                                        labels=text[:140],event0=events[0]))
                ordered,evidence=alignment(events,text,names,isc)
                if ref is None:
                    ref=vertices
                require(np.array_equal(ref,vertices),"Surface vertex set changed")
                require(a.shape==(len(ordered),len(ref)),"Wrong beta dimensions")
                require(np.isfinite(a).all(),"Nonfinite beta value(s)")
                std=a.std(0)
                require(np.mean(std>1e-8)>.50,"More than half the LH vertices are constant")
                if isc:
                    ids=[int(float(r[2])) for r in ordered]
                    # The published COCO CSV is zero-based, while trial_type can be one-based.
                    offsets=[offset for offset in (0,1) if all(
                        by_id.get(n-offset)==token(item[1]) for n,item in zip(ids,ordered))]
                    require(len(offsets)==1 and (coco_offset is None or coco_offset==offsets[0]),
                            "COCO trial_type and CSV must match every filename at one consistent offset")
                    coco_offset=offsets[0]
                    order=np.argsort([v[1] for v in ordered])
                    coco_arrays.append((num,norm(a[order])))
                else:
                    im_names.update(r[1] for r in ordered)
                rows.append(dict(subject=sub,session=ses,run=num,rows=len(ordered),lh=len(vertices),
                                 std_median=float(np.median(std)),constant=int((std<=1e-8).sum()),
                                 axis=evidence,beta=files["beta"],label=files["label"],events=files["events"]))
                for j,(i,item,code) in enumerate(ordered):
                    require(not Path(item).is_absolute() and ".." not in Path(item).parts,item)
                    trials.append(dict(subject=sub,session=ses,run=num,beta_row=j,event_row=i,image=item,
                                       trial_type=code,primary=int(not isc or num<=10)))
                    used.add(item)
            except Exception as exc:
                errors.append(f"{k} {type(exc).__name__}: {exc}")
        if len(im_names)!=4000:
            errors.append(f"{sub}: unique ImageNet images={len(im_names)}")
        if len(coco_arrays)>=2:
            total=sum(v for _,v in coco_arrays)
            for num,v in coco_arrays:
                med=finite_stat(colcorr(v,(total-v)/(len(coco_arrays)-1)))
                repeats.append(dict(subject=sub,run=num,primary=int(num<=10),median_r_vs_other_runs=med))
        del coco_arrays
    write(folder/"runs.csv",rows)
    write(folder/"repeats.csv",repeats)
    js(folder/"examples.json",samples)
    if len(used)!=len(subjects)*4000+120:
        errors.append(f"Unexpected unique image count: {len(used)}")
    image_rows=[]
    for item in tqdm(sorted(used),desc="JPEG decode"):
        try:
            with Image.open(root/item) as im:
                im.load()
                image_rows.append(dict(image=item,width=im.width,height=im.height,mode=im.mode))
        except Exception as exc:
            errors.append(f"{item}: {exc}")
    write(folder/"images.csv",image_rows)
    write(folder/"trials.csv",trials)
    summary.update(runs_valid=len(rows),unique_images=len(used),beta_rows=len(trials),
                   coco_trial_type_minus_csv_index=coco_offset,
                   evidence=dict(Counter(r["axis"] for r in rows)),errors=errors[:60],error_count=len(errors),
                   left_vertices=len(ref) if ref is not None else 0)
    if ref is not None:
        np.save(folder/"vertices.npy",ref)
    try:
        summary["overlap"]=overlap(nsd,set(by_id.values()),folder)
    except Exception as exc:
        summary["overlap_warning"]=str(exc)
    summary["complete"]=not errors
    summary["index_hash"]=digest([rows,trials,summary.get("overlap")])
    js(status,summary)
    require(not errors, f"{len(errors)} QC problem(s). See audit/status.json. First: {errors[:1]}")
    print("AUDIT PASS",len(rows),"runs",len(used),"images",summary["overlap"] if "overlap" in summary else "")


def models(device):
    # User-provided NSD_v2_stage2_features.py classes, included for stand-alone use.
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    class RetinotopicGaborColorExtractor(nn.Module):
        """GPU quadrature-pair Gabor filter bank + 4x4 opponent color/contrast grid.

        Input:  uint8/float32 tensor [B, 3, H, W] in [0, 1] RGB.
        Output: float32 tensor [B, 576].
        """

        def __init__(self, img_size: int = 128, grid: int = 4):
            super().__init__()
            self.img_size = img_size
            self.grid = grid
            # 4 spatial wavelengths (pixels on 128x128 image) x 8 orientations
            wavelengths = (4.0, 8.0, 16.0, 32.0)
            n_ori = 8
            ksize = 31  # odd kernel covering up to lambda=32
            half = ksize // 2
            yy, xx = torch.meshgrid(
                torch.arange(-half, half + 1, dtype=torch.float32),
                torch.arange(-half, half + 1, dtype=torch.float32),
                indexing="ij",
            )
            cos_kernels = []
            sin_kernels = []
            for lam in wavelengths:
                sigma = 0.56 * lam  # ~1 octave spatial-frequency bandwidth
                gamma = 0.5  # aspect ratio
                for k in range(n_ori):
                    theta = k * math.pi / n_ori
                    xr = xx * math.cos(theta) + yy * math.sin(theta)
                    yr = -xx * math.sin(theta) + yy * math.cos(theta)
                    env = torch.exp(-0.5 * (xr**2 + (gamma * yr) ** 2) / (sigma**2))
                    c = env * torch.cos(2.0 * math.pi * xr / lam)
                    s = env * torch.sin(2.0 * math.pi * xr / lam)
                    # Zero-mean DC removal & unit L1 normalization for scale invariance
                    c = c - c.mean()
                    s = s - s.mean()
                    c = c / (c.abs().sum() + 1e-8)
                    s = s / (s.abs().sum() + 1e-8)
                    cos_kernels.append(c)
                    sin_kernels.append(s)

            # Shape: [32, 1, ksize, ksize]
            self.register_buffer("w_cos", torch.stack(cos_kernels, dim=0).unsqueeze(1))
            self.register_buffer("w_sin", torch.stack(sin_kernels, dim=0).unsqueeze(1))
            self.pad = half

        @torch.inference_mode()
        def forward(self, x_rgb_01: torch.Tensor) -> torch.Tensor:
            # Resize to 128x128 on GPU
            x = F.interpolate(
                x_rgb_01.float(),
                size=(self.img_size, self.img_size),
                mode="bilinear",
                align_corners=False,
            )
            r, g, b = x[:, 0:1], x[:, 1:2], x[:, 2:3]
            # Rec.709 luminance & perceptual opponent channels
            lum = 0.2126 * r + 0.7152 * g + 0.0722 * b
            rg = r - g
            by = 0.5 * (r + g) - b

            # Gabor quadrature energy
            e_cos = F.conv2d(lum, self.w_cos, padding=self.pad)
            e_sin = F.conv2d(lum, self.w_sin, padding=self.pad)
            energy = torch.sqrt(e_cos * e_cos + e_sin * e_sin + 1e-10)
            energy = torch.log1p(energy * 10.0)  # compress heavy tail
            gabor_grid = F.adaptive_avg_pool2d(energy, (self.grid, self.grid)).flatten(1)  # [B, 512]

            # Opponent color & local RMS contrast on 4x4 grid
            lum_mean = F.adaptive_avg_pool2d(lum, (self.grid, self.grid))
            lum_sq_mean = F.adaptive_avg_pool2d(lum * lum, (self.grid, self.grid))
            lum_std = torch.sqrt(torch.clamp(lum_sq_mean - lum_mean * lum_mean, min=0.0) + 1e-8)
            rg_mean = F.adaptive_avg_pool2d(rg, (self.grid, self.grid))
            by_mean = F.adaptive_avg_pool2d(by, (self.grid, self.grid))
            color_grid = torch.cat([lum_mean, lum_std, rg_mean, by_mean], dim=1).flatten(1)  # [B, 64]

            return torch.cat([gabor_grid, color_grid], dim=1)  # [B, 576]


    class SpatialResNet50MidExtractor(nn.Module):
        """Pretrained ResNet-50 layer3 with 2x2 spatial grid pooling -> 4096 dims."""

        def __init__(self, grid: int = 2):
            super().__init__()
            from torchvision import models

            weights = models.ResNet50_Weights.DEFAULT
            backbone = models.resnet50(weights=weights)
            # Keep only layers up through layer3 (faster, less VRAM)
            self.stem = nn.Sequential(
                backbone.conv1,
                backbone.bn1,
                backbone.relu,
                backbone.maxpool,
                backbone.layer1,
                backbone.layer2,
                backbone.layer3,
            )
            self.grid = grid
            self.register_buffer(
                "mean", torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1)
            )
            self.register_buffer(
                "std", torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1)
            )

        @torch.inference_mode()
        def forward(self, x_rgb_01: torch.Tensor) -> torch.Tensor:
            x = F.interpolate(x_rgb_01, size=(224, 224), mode="bilinear", align_corners=False)
            x = (x - self.mean) / self.std
            feat = self.stem(x)  # [B, 1024, 14, 14]
            pooled = F.adaptive_avg_pool2d(feat, (self.grid, self.grid)).flatten(1)  # [B, 4096]
            return pooled


    class OpenCLIPExtractor(nn.Module):
        """OpenAI CLIP ViT-L-14 (or specified model) GPU-native preprocessing + image encoder."""

        def __init__(self, model_name: str = "ViT-L-14", pretrained: str = "openai"):
            super().__init__()
            try:
                import open_clip
            except ImportError as exc:
                raise SystemExit(
                    "Missing open_clip_torch. Install with: pip install open_clip_torch"
                ) from exc

            model, _, _ = open_clip.create_model_and_transforms(model_name, pretrained=pretrained)
            self.visual = model.visual
            # Determine input image size cleanly
            img_size = getattr(self.visual, "image_size", 224)
            self.img_size = int(img_size[0]) if isinstance(img_size, (tuple, list)) else int(img_size)
            self.embed_dim = int(getattr(self.visual, "output_dim", 768))
            # Official OpenAI CLIP normalization constants
            self.register_buffer(
                "mean", torch.tensor([0.48145466, 0.4578275, 0.40821073], dtype=torch.float32).view(1, 3, 1, 1)
            )
            self.register_buffer(
                "std", torch.tensor([0.26862954, 0.26130258, 0.27577711], dtype=torch.float32).view(1, 3, 1, 1)
            )

        @torch.inference_mode()
        def forward(self, x_rgb_01: torch.Tensor) -> torch.Tensor:
            x = F.interpolate(
                x_rgb_01,
                size=(self.img_size, self.img_size),
                mode="bicubic",
                align_corners=False,
                antialias=True,
            ).clamp(0.0, 1.0)
            x = (x - self.mean) / self.std
            emb = self.visual(x)
            emb = emb.float()
            emb = emb / (emb.norm(dim=-1, keepdim=True) + 1e-6)
            return emb


    return [m.to(device).eval() for m in
            (RetinotopicGaborColorExtractor(),SpatialResNet50MidExtractor(),OpenCLIPExtractor())]

def device_for(args):
    import torch
    if args.device=="cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable in this Python. Use the environment used for NSD v2.")
    return torch.device(("cuda" if torch.cuda.is_available() else "cpu") if args.device=="auto" else args.device)

def feature_batch(paths, nets, device):
    """Resize each native RGB input exactly as in NSD. No intermediate square crop."""
    from PIL import Image
    import torch
    import torch.nn.functional as F
    by_shape=defaultdict(list)
    for i,p in enumerate(paths):
        with Image.open(p) as im:
            a=np.asarray(im.convert("RGB"),np.uint8)
        by_shape[a.shape].append((i,a))
    inputs=[torch.empty((len(paths),3,n,n),device=device) for n in (128,224,224)]
    with torch.inference_mode():
        for group in by_shape.values():
            indices=[i for i,_ in group]
            x=torch.as_tensor(np.stack([v for _,v in group]),device=device).permute(0,3,1,2).float()/255.
            for j,buf in enumerate(inputs):
                buf[indices]=F.interpolate(x,size=tuple(buf.shape[-2:]),mode="bicubic" if j==2 else "bilinear",
                                           align_corners=False,antialias=(j==2))
        low=nets[0](inputs[0])
        dtype=torch.bfloat16 if device.type=="cuda" and torch.cuda.is_bf16_supported() else torch.float16
        with torch.autocast(device_type=device.type,enabled=device.type=="cuda",dtype=dtype):
            mid=nets[1](inputs[1])
            clip=nets[2](inputs[2])
    return [low.cpu().numpy(),mid.half().cpu().numpy(),clip.float().cpu().numpy()]

def feature_files(out,names,modify=False):
    dest=out/"features"
    dest.mkdir(exist_ok=True)
    statefile=dest/"progress.json"
    key=digest([VERSION, names, DIMS, "resnet50_default_layer3", "ViT-L-14:openai","stretch_native_frame"])
    if statefile.is_file():
        state=read(statefile)
        require(state["signature"]==key,"Feature index changed. Use a new --out folder.")
    else:
        require(modify,"Run features first.")
        state=dict(signature=key,n=len(names),next=0,complete=False)
    arrays={}
    for label,dim in DIMS.items():
        p=dest/(label+".npy")
        dtype=np.float16 if label=="mid" else np.float32
        shape=(len(names),dim)
        if not p.is_file():
            require(modify and state["next"]==0, f"Missing feature matrix {p}")
            arrays[label]=np.lib.format.open_memmap(p,mode="w+",shape=shape,dtype=dtype)
        else:
            arrays[label]=np.load(p,mmap_mode="r+" if modify else "r")
            require(arrays[label].shape==shape and arrays[label].dtype==dtype,"Feature shape/dtype mismatch")
    return arrays,state,statefile

def load_models(args,device):
    import socket
    from unittest.mock import patch
    print("Loading NSD v2 models on",device,flush=True)
    if args.allow_weights:
        # Explicit opt-in for the user's local process only.
        nets=models(device)
    else:
        os.environ.update(HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1")
        with patch.object(socket.socket,"connect",side_effect=OSError("Offline mode: use cached NSD weights")):
            nets=models(device)
    require(nets[2].img_size==224 and nets[2].embed_dim==768,"Incompatible OpenCLIP model")
    return nets

def features(args,root,out,names):
    import torch
    device=device_for(args)
    arrays,state,dest=feature_files(out,names,True)
    if state["complete"]:
        print("Features already complete",dest)
        return
    env={k:version(k) for k in ["torch","torchvision","open_clip_torch","Pillow"]}
    cfg=dict(packages=env,device=device.type,bf16=device.type=="cuda" and torch.cuda.is_bf16_supported())
    require(not state["next"] or state.get("config")==cfg, "Environment changed during feature extraction. Use a new --out.")
    state["config"]=cfg
    nets=load_models(args,device)
    with tqdm(total=len(names),initial=state["next"],desc="NSD v2 features") as bar:
        for a in range(state["next"],len(names),args.batch):
            b=min(len(names),a+args.batch)
            blocks=feature_batch([root/item for item in names[a:b]],nets,device)
            for k,block in zip(DIMS,blocks):
                require(block.shape==(b-a,DIMS[k]) and np.isfinite(block).all(),"Invalid features "+k)
                arrays[k][a:b]=block
            if b-state["next"]>=512 or b==len(names):
                for buf in arrays.values():
                    buf.flush()
                state.update(next=b,complete=b==len(names))
                js(dest,state)
                js(out/"reports"/"features.json",state)
            bar.update(b-a)

# Adapted from user-provided NSD_v2_stage3_banded_ridge.py

def make_simplex_grid(n_groups: int, steps: int = 5, floor: float = 1e-4) -> np.ndarray:
    """Barycentric simplex grid for n_groups in {1, 2, 3}.

    Replacing exact zeros with `floor` (1e-4) gives a 10,000x larger penalty on
    that feature block, allowing a vertex to effectively switch off irrelevant tiers
    while keeping the linear system strictly positive definite.
    """
    if n_groups == 1:
        return np.array([[1.0]], dtype=np.float64)
    if n_groups == 2:
        pts = []
        for i in range(steps + 1):
            w = np.array([i, steps - i], dtype=np.float64) / steps
            w = np.where(w == 0.0, floor, w)
            w /= w.sum()
            pts.append(w)
        return np.asarray(pts, dtype=np.float64)
    if n_groups == 3:
        pts = []
        for i in range(steps + 1):
            for j in range(steps + 1 - i):
                k = steps - i - j
                w = np.array([i, j, k], dtype=np.float64) / steps
                w = np.where(w == 0.0, floor, w)
                w /= w.sum()
                pts.append(w)
        return np.asarray(pts, dtype=np.float64)
    raise ValueError(f"Unsupported n_groups={n_groups}")


def build_block_design(
    arrays: dict[str, np.ndarray],
    ids: np.ndarray,
    splits: np.ndarray,
    pca_dims: dict[str, int],
    seed: int,
):
    """Strictly training-only standardization + PCA + eigenvalue-preserving block scaling.

    Each feature block g is normalized so that mean(||X_{g,train}||_2^2) == 1.0,
    preserving natural PCA variance decay inside each block while making simplex
    weights gamma_g directly comparable across blocks.
    """
    train_unique = np.unique(ids[splits == 0])
    all_unique, inv_idx = np.unique(ids, return_inverse=True)
    tr_mask = splits == 0

    blocks = []
    slices = {}
    notes = {}
    cursor = 0
    for key, _, _ in GROUPS:
        raw = arrays[key]
        learn = np.asarray(raw[train_unique], dtype=np.float32)
        uniq_mat = np.asarray(raw[all_unique], dtype=np.float32)
        if not np.isfinite(learn).all() or not np.isfinite(uniq_mat).all():
            raise ValueError(f"Non-finite values in feature group {key}")

        mu = learn.mean(axis=0, dtype=np.float64).astype(np.float32)
        sd = learn.std(axis=0, dtype=np.float64).astype(np.float32)
        sd[sd < 1e-6] = 1.0
        learn = (learn - mu) / sd
        uniq_mat = (uniq_mat - mu) / sd

        k = min(int(pca_dims[key]), learn.shape[1], learn.shape[0] - 1)
        if k < learn.shape[1]:
            pca = PCA(n_components=k, svd_solver="randomized", random_state=seed)
            pca.fit(learn)
            uniq_proj = pca.transform(uniq_mat).astype(np.float32)
            var_kept = float(pca.explained_variance_ratio_.sum())
        else:
            uniq_proj = uniq_mat
            var_kept = 1.0

        trials = uniq_proj[inv_idx]
        # Center on training trials, scale whole block by RMS norm (preserving PC spectrum!)
        tr_sub = trials[tr_mask]
        block_mean = tr_sub.mean(axis=0, dtype=np.float64).astype(np.float32)
        trials = trials - block_mean
        tr_sub = trials[tr_mask]
        block_rms = float(np.sqrt(np.mean(np.sum(tr_sub.astype(np.float64) ** 2, axis=1))))
        if block_rms < 1e-8:
            raise RuntimeError(f"Degenerate block variance for {key}")
        trials = (trials / block_rms).astype(np.float32)

        blocks.append(np.ascontiguousarray(trials))
        slices[key] = np.arange(cursor, cursor + k, dtype=np.int64)
        cursor += k
        notes[key] = {
            "raw_dim": int(raw.shape[1]),
            "pca_dim": int(k),
            "pca_variance_retained": round(var_kept, 5),
            "block_rms_norm": round(block_rms, 5),
        }

    X = np.ascontiguousarray(np.concatenate(blocks, axis=1), dtype=np.float32)
    return X, slices, notes


def _solve_banded_grid_gpu(
    xx_tr: np.ndarray,
    xx_val: np.ndarray,
    xty_tr: np.ndarray,
    xty_val: np.ndarray,
    y2_val: np.ndarray,
    X_test: np.ndarray,
    group_dims: list[int],
    alpha_scales: np.ndarray,
    simplex: np.ndarray,
    n_tr: int,
    n_val: int,
    device: torch.device,
    return_splits: bool = True,
):
    """Exact per-vertex Banded Ridge CV selection + refit on train+val + test evaluation."""
    d = xx_tr.shape[0]
    n_v = xty_tr.shape[1]
    assert sum(group_dims) == d

    # Prepare GPU tensors (float64 for small dxd solves; float32 for dxV matrices to save VRAM)
    A_tr_g = torch.from_numpy(xx_tr).to(device=device, dtype=torch.float64)
    A_val_g = torch.from_numpy(xx_val).to(device=device, dtype=torch.float32)
    A_tv_g = torch.from_numpy(xx_tr + xx_val).to(device=device, dtype=torch.float64)
    B_tr_g = torch.from_numpy(xty_tr).to(device=device, dtype=torch.float32)
    B_val_g = torch.from_numpy(xty_val).to(device=device, dtype=torch.float32)
    B_tv_g = B_tr_g + B_val_g
    y2_v_g = torch.from_numpy(np.maximum(y2_val, 1e-12)).to(device=device, dtype=torch.float32)

    # Precompute group index vector for diagonal penalty construction
    g_ids = np.concatenate([np.full(gd, i, dtype=np.int64) for i, gd in enumerate(group_dims)])

    # Build flat list of (gamma_vec, alpha_rel)
    combos = []
    for g_vec in simplex:
        for a_rel in alpha_scales:
            combos.append((g_vec, float(a_rel)))

    best_r2 = torch.full((n_v,), -1e9, device=device, dtype=torch.float32)
    best_idx = torch.zeros((n_v,), device=device, dtype=torch.int32)

    # 1. Per-vertex validation search
    with torch.inference_mode():
        for c_idx, (g_vec, a_rel) in enumerate(tqdm(combos,desc="Banded ridge grid")):
            pen = (a_rel * max(n_tr, 1)) / g_vec[g_ids]
            M = A_tr_g.clone()
            M.diagonal().add_(torch.from_numpy(pen).to(device=device, dtype=torch.float64))
            # Invert tiny dxd matrix in float64 -> cast to float32 for fast GEMM
            L = torch.linalg.cholesky(M)
            M_inv = torch.cholesky_inverse(L).to(torch.float32)
            W = M_inv @ B_tr_g  # [d, V]
            proj = A_val_g @ W  # [d, V]
            sse = y2_v_g - 2.0 * (W * B_val_g).sum(dim=0) + (W * proj).sum(dim=0)
            r2_val = 1.0 - sse / y2_v_g
            better = r2_val > best_r2
            best_r2 = torch.where(better, r2_val, best_r2)
            best_idx = torch.where(better, torch.tensor(c_idx, device=device, dtype=torch.int32), best_idx)

        # 2. Refit each vertex on train + val using its exact optimal (gamma, alpha)
        X_te_g = torch.from_numpy(X_test).to(device=device, dtype=torch.float32)

        Yhat_full = torch.empty((len(X_test),n_v), device=device,dtype=torch.float32)
        Yhat_blocks = (
            [torch.empty_like(Yhat_full) for _ in group_dims] if return_splits else None
        )

        # Offsets for each feature block
        offsets = [0]
        for gd in group_dims:
            offsets.append(offsets[-1] + gd)

        n_tv = max(n_tr + n_val, 1)
        unique_combos = torch.unique(best_idx).cpu().tolist()
        for c_idx in unique_combos:
            g_vec, a_rel = combos[int(c_idx)]
            mask = best_idx == int(c_idx)
            pen = (a_rel * n_tv) / g_vec[g_ids]
            M = A_tv_g.clone()
            M.diagonal().add_(torch.from_numpy(pen).to(device=device, dtype=torch.float64))
            L = torch.linalg.cholesky(M)
            M_inv = torch.cholesky_inverse(L).to(torch.float32)
            W_sub = M_inv @ B_tv_g[:, mask]
            if return_splits:
                acc = torch.zeros((X_te_g.shape[0], W_sub.shape[1]), device=device, dtype=torch.float32)
                for b_i in range(len(group_dims)):
                    s0, s1 = offsets[b_i], offsets[b_i + 1]
                    pred_b = X_te_g[:, s0:s1] @ W_sub[s0:s1, :]
                    Yhat_blocks[b_i][:, mask] = pred_b
                    acc += pred_b
                Yhat_full[:, mask] = acc
            else:
                Yhat_full[:, mask] = X_te_g @ W_sub

        return np.stack([block.cpu().numpy() for block in Yhat_blocks]),best_idx.cpu().numpy()


def score_predictions(pred, repeats, valid):
    # No test response is passed into model selection or prediction.
    y=repeats.mean(0,dtype=np.float64)
    y-=y.mean(0)
    centered=pred.astype(np.float64)-pred.mean(1,keepdims=True,dtype=np.float64)
    full=centered.sum(0)
    tot=(y*y).sum(0)
    good=valid & (tot>1e-10)
    denom=np.maximum(tot,1e-10)
    r2=1-((y-full)**2).sum(0)/denom
    split=np.stack([((2*y-full)*v).sum(0)/denom for v in centered])
    require(np.isfinite(r2[good]).all() and good.any(),"No valid predictions")
    err=float(np.max(abs(r2[good]-split[:,good].sum(0))))
    require(err<1e-5,"Split R2 sum check failed")
    pos=split.clip(min=0)
    mass=pos.sum(0)
    ratio=np.divide(pos[1]+2*pos[2],mass,out=np.full_like(mass,np.nan),where=mass>1e-4)
    half=colcorr(repeats[::2].mean(0),repeats[1::2].mean(0))
    vn=repeats.var(0,ddof=1).mean(0)
    vs=(y.var(0,ddof=1)-vn/len(repeats)).clip(min=0)
    snr=np.sqrt(np.divide(vs,vn,out=np.full_like(vs,np.nan),where=vn>1e-10))
    vals=dict(full_r2=r2,full_r=colcorr(y,full),rhi=np.where(r2>=.01,ratio,np.nan),
              rhi_unthresholded=ratio,split_low=split[0],split_mid=split[1],split_clip=split[2],
              repeat_r=half,ncsnr_est=snr)
    return {k:np.where(good,v,np.nan).astype("f4") for k,v in vals.items()},err

def encode_one(root,out,subject,trial_rows,run_rows,features_by_key,ix,device):
    # Hold out one complete ImageNet run within each of the four sessions.
    sessions=[f"imagenet{i:02d}" for i in range(1,5)]
    validation={s:int(r) for s,r in zip(sessions,np.random.default_rng(SEED).integers(1,11,4))}
    trials=defaultdict(list)
    for r in trial_rows:
        if r["subject"]==subject:
            trials[(r["session"],int(r["run"]))].append(r)
    files={(r["session"],int(r["run"])):root/r["beta"] for r in run_rows if r["subject"]==subject}
    order=[(s,i) for s in sessions for i in range(1,11)]
    keys=[r["image"] for k in order for r in trials[k]]
    test=sorted(r["image"] for r in trials["coco",1])
    splits=np.r_[np.repeat([int(i==validation[s]) for s,i in order],100),np.full(120,2)]
    require(len(keys)==len(set(keys))==4000 and not set(keys).intersection(test),"Image split failed")
    ids=np.array([ix[v] for v in keys+test])
    print(subject,"ImageNet 3600 fit, 400 validation; COCO 120 test",flush=True)
    x,slices,notes=build_block_design(features_by_key,ids,splits,{k:128 for k in DIMS},SEED)
    vertices=np.load(out/"audit"/"vertices.npy")
    def load(k):
        arr,v,_=read_beta(files[k])
        require(np.array_equal(v,vertices) and np.isfinite(arr).all(),f"Beta changed: {files[k]}")
        return arr
    # One ImageNet session at a time. Validation outcomes are never used to scale training outcomes.
    n=len(vertices)
    valid=np.ones(n,bool)
    xy=np.zeros((2,x.shape[1],n),np.float32)
    val_ss=np.zeros(n,np.float64)
    for j,s in enumerate(tqdm(sessions,desc=subject+" statistics")):
        raw=np.concatenate([load((s,i)) for i in range(1,11)])
        use=slice(j*1000,(j+1)*1000)
        tr=splits[use]==0
        mu=raw[tr].mean(0,dtype=np.float64).astype("f4")
        sd=raw[tr].std(0,dtype=np.float64).astype("f4")
        valid &= sd>=1e-5
        raw-=mu
        raw/=np.where(sd>=1e-5,sd,1.)
        xy[0]+=x[use][tr].T@raw[tr]
        xy[1]+=x[use][~tr].T@raw[~tr]
        val_ss+=(raw[~tr]**2).sum(0,dtype=np.float64)
        del raw
    require(valid.any(),"No variable ImageNet responses")
    xt,xv=x[splits==0],x[splits==1]
    alpha=10.**np.arange(-2.,2.01,.5)
    print(subject,"Fitting 21 x 9 banded ridge candidates on",device,flush=True)
    pred,choices=_solve_banded_grid_gpu(xt.astype(float).T@xt,xv.astype(float).T@xv,
                         xy[0],xy[1],val_ss,x[splits==2],[len(slices[k]) for k in DIMS],
                         alpha,make_simplex_grid(3),len(xt),len(xv),device)
    require(np.isfinite(pred).all(),"Nonfinite predictions")
    del xy
    # COCO is a different task/session. Standardize the outcome across images
    # separately for each run. No test-derived calibration of predicted values.
    repeats=[]
    for k in sorted(k for k in files if k[0]=="coco"):
        names=[r["image"] for r in trials[k]]
        require(sorted(names)==test,"COCO image sets differ")
        repeats.append(norm(load(k)[np.argsort(names)]))
    repeats=np.stack(repeats)
    meta=dict(subject=subject,validation_runs=validation,seed=SEED,features=notes,device=str(device),
              n_coco_runs=len(repeats),maps={},test_scale="within-run z before averaging, no prediction rescaling")
    variants={"first10":repeats[:10],"allruns":repeats}
    if len(repeats)>10:
        variants["last10"]=repeats[-10:]
    # Conservative overlap check based only on complete NSD exposure logs.
    meta["nonoverlap_images"]=None
    overlap_file=out/"audit"/"coco_overlap.csv"
    if read(out/"audit"/"status.json").get("overlap",{}).get("trial_tables")==8 and overlap_file.is_file():
        by_name={r["file"]:r["seen"] for r in table(overlap_file)}
        require(all(token(p) in by_name for p in test),"Missing COCO overlap code")
        unseen=np.array([by_name[token(p)]=="0" for p in test])
        meta["nonoverlap_images"]=int(unseen.sum())
        if 30<=unseen.sum()<120:
            # Re-standardizing the retained subset cancels the previous affine
            # transform per run/vertex and removes scale dependence on excluded images.
            variants["nonoverlap"]=np.stack([norm(run[unseen]) for run in repeats[:10]])
            meta["nonoverlap_standardization"]="within retained images in each of first ten runs"
    result={"vertices":vertices,"best_combo_index":choices}
    for variant,yy in variants.items():
        estimates=pred[:,unseen] if variant=="nonoverlap" else pred
        metrics,err=score_predictions(estimates,yy,valid)
        meta["maps"][variant]=dict(split_sum_error=err,n_rhi=int(np.isfinite(metrics["rhi"]).sum()),
                                  medians={k:finite_stat(v) for k,v in metrics.items()})
        result.update({variant+"_"+k:v for k,v in metrics.items()})
    return result,meta

def encode(args,root,out,subjects,names,status):
    global torch,PCA
    import torch
    from sklearn.decomposition import PCA
    device=device_for(args)
    arrays,state,_=feature_files(out,names)
    require(state["complete"] and state["next"]==len(names),"Incomplete feature extraction")
    trials=table(out/"audit"/"trials.csv")
    runs=table(out/"audit"/"runs.csv")
    ix={p:i for i,p in enumerate(names)}
    dest=out/"encoding"
    dest.mkdir(exist_ok=True)
    exposure=out/"audit"/"coco_overlap.csv"
    tag=digest([status["index_hash"],state,VERSION,"subset-z-v11",SEED,table(exposure) if exposure.exists() else []])
    for sub in subjects:
        path=dest/(sub+".npz")
        report=out/"reports"/(sub+".json")
        if report.exists() and path.exists() and read(report).get("signature")==tag:
            print(sub,"already encoded")
            continue
        result,meta=encode_one(root,out,sub,trials,runs,arrays,ix,device)
        tmp=dest/(sub+".tmp.npz")
        np.savez(tmp,**result)
        tmp.replace(path)
        js(report,dict(signature=tag,**meta))
        print(sub,meta["maps"]["first10"],flush=True)
        bundle(out)


def parse_cifti2_dlabel_lh_pure_python(path: Path, name_to_id: dict[str, int], expected_n_verts: int = 32492) -> np.ndarray:
    """Pure-Python CIFTI-2 .dlabel.nii parser immune to nibabel>=5.2 HeaderDataError (pixdim <= 0)."""
    with open(path, "rb") as f:
        magic2 = f.read(2)
    if magic2 == b"\x1f\x8b":
        with gzip.open(path, "rb") as f:
            raw = f.read()
    else:
        with open(path, "rb") as f:
            raw = f.read()

    if len(raw) < 548:
        raise ValueError(f"File too short to be NIfTI-2/CIFTI-2: {len(raw)} bytes")

    hdr_le = struct.unpack_from("<i", raw, 0)[0]
    hdr_be = struct.unpack_from(">i", raw, 0)[0]
    if hdr_le == 540:
        end = "<"
    elif hdr_be == 540:
        end = ">"
    else:
        raise ValueError(f"Not a valid NIfTI-2 file (sizeof_hdr LE={hdr_le}, BE={hdr_be})")

    datatype, _bitpix = struct.unpack_from(end + "hh", raw, 12)
    dims = struct.unpack_from(end + "8q", raw, 16)
    vox_offset = struct.unpack_from(end + "q", raw, 168)[0]
    scl_slope, scl_inter = struct.unpack_from(end + "dd", raw, 176)

    if raw[540] == 0:
        raise ValueError("NIfTI-2 file has no CIFTI XML extension")
    pos = 544
    xml_bytes = None
    while pos + 8 <= vox_offset:
        esize, ecode = struct.unpack_from(end + "ii", raw, pos)
        if esize < 8:
            break
        if ecode == 32:
            xml_bytes = raw[pos + 8 : pos + esize].rstrip(b"\x00")
            break
        pos += esize
    if xml_bytes is None:
        raise ValueError("CIFTI XML extension (ecode=32) not found")

    root = ET.fromstring(xml_bytes.decode("utf-8", errors="replace"))

    def tag_name(elem):
        return elem.tag.rsplit("}", 1)[-1]

    key_to_pid = {}
    sample_names = []
    for elem in root.iter():
        if tag_name(elem) == "Label":
            key_attr = elem.attrib.get("Key")
            nm = (elem.text or "").strip()
            if len(sample_names) < 8 and nm and nm != "???":
                sample_names.append(nm)
            if key_attr is not None and nm in name_to_id:
                key_to_pid[int(key_attr)] = int(name_to_id[nm])

    lh_bm = None
    for elem in root.iter():
        if tag_name(elem) == "BrainModel":
            if "CORTEX_LEFT" in elem.attrib.get("BrainStructure", "").upper():
                lh_bm = elem
                break
    if lh_bm is None:
        raise ValueError("CIFTI_STRUCTURE_CORTEX_LEFT not found in CIFTI XML")

    idx_offset = int(lh_bm.attrib["IndexOffset"])
    idx_count = int(lh_bm.attrib["IndexCount"])
    n_surf_verts = int(lh_bm.attrib.get("SurfaceNumberOfVertices", expected_n_verts))

    verts = None
    for child in lh_bm:
        if tag_name(child) == "VertexIndices" and child.text:
            verts = np.fromstring(child.text.strip(), sep=" ", dtype=np.int64)
            break
    if verts is None:
        verts = np.arange(idx_count, dtype=np.int64)
    if len(verts) != idx_count:
        raise ValueError(f"VertexIndices length {len(verts)} != IndexCount {idx_count}")

    dtype_map = {
        2: np.uint8, 4: np.int16, 8: np.int32, 16: np.float32,
        64: np.float64, 256: np.int8, 512: np.uint16, 768: np.uint32,
    }
    if datatype not in dtype_map:
        raise ValueError(f"Unsupported NIfTI-2 datatype code: {datatype}")
    np_dt = np.dtype(dtype_map[datatype]).newbyteorder(end)
    ndim = int(dims[0])
    shape_c = tuple(int(dims[i]) for i in range(1, ndim + 1))
    total_elems = int(np.prod(shape_c))
    data = np.frombuffer(raw, dtype=np_dt, count=total_elems, offset=int(vox_offset)).astype(np.float64)
    if np.isfinite(scl_slope) and scl_slope != 0.0:
        data = data * scl_slope + (scl_inter if np.isfinite(scl_inter) else 0.0)
    if data.size < idx_offset + idx_count:
        raise ValueError(f"Data length {data.size} < {idx_offset + idx_count}")

    raw_keys = np.rint(data[idx_offset : idx_offset + idx_count]).astype(np.int64)
    lh_labels = np.zeros(n_surf_verts, dtype=np.int16)
    mapped = np.array([key_to_pid.get(int(k), 0) for k in raw_keys], dtype=np.int16)
    lh_labels[verts] = mapped
    return lh_labels



def parcels(nsd,out,subjects):
    nsdout=nsd/"newresult"
    report=out/"reports"
    results=[]
    for n in [400,200]:
        a=nsdout/f"stage4a_schaefer{n}"
        atlas=nsdout/"atlases"/"schaefer2018_fslr32k"/f"Schaefer2018_{n}Parcels_7Networks_order.dlabel.nii"
        if not atlas.is_file():
            atlas=nsd/"atlases"/"schaefer2018_fslr32k"/atlas.name
        if not atlas.is_file() or not (a/"functional_all_parcels.csv").is_file():
            print(f"Schaefer-{n} atlas or NSD map missing; vertex results retained.")
            results.append(dict(atlas=n,status="missing",path=str(atlas)))
            continue
        nsdrows=[r for r in table(a/"functional_all_parcels.csv") if r["hemisphere"]=="L"]
        match={r["name"].strip():int(r["id"]) for r in nsdrows}
        labels=parse_cifti2_dlabel_lh_pure_python(atlas,match)
        require(len(labels)==SURF and set(labels)-{0}==set(match.values()),"Atlas label mismatch")
        ab=a/"aligned_left_function_and_genes.csv"
        with ab.open(encoding="utf-8-sig",newline="") as f:
            reader=csv.reader(f)
            ix=next(reader).index("id")
            sampled={int(v[ix]) for v in reader}
        raw=[]
        variants=["first10","allruns","last10"]
        extra=[read(report/(s+".json"))["nonoverlap_images"] for s in subjects]
        if all(v is not None and 30<=v<120 for v in extra):
            variants.append("nonoverlap")
        for sub in subjects:
            with np.load(out/"encoding"/(sub+".npz")) as z:
                labels_ok=labels[z["vertices"]]
                for variant in variants:
                    src="first10" if variant=="last10" and sub=="sub-01" else variant
                    require(src+"_rhi" in z,"Missing encoding output for "+variant)
                    vals={k[len(src)+1:]:z[k] for k in z if k.startswith(src+"_")}
                    for r in nsdrows:
                        pid=int(r["id"])
                        hit=labels_ok==pid
                        row=dict(subject=sub,variant=variant,id=pid,name=r["name"],n_lh_vertices=int(hit.sum()))
                        for name,v in vals.items():
                            keep=v[hit & np.isfinite(v)]
                            frac=len(keep)/max(1,hit.sum())
                            if name=="rhi":
                                row["coverage"]=frac
                            row[name]=float(keep.mean()) if len(keep)>=5 and frac>=(.05 if name.startswith("rhi") else .20) else None
                        raw.append(row)
        write(report/f"parcels_{n}.csv",raw)
        group=[]
        for variant in variants:
            for r in nsdrows:
                pid=int(r["id"])
                subrows=[v for v in raw if v["variant"]==variant and v["id"]==pid]
                row=dict(variant=variant,id=pid,name=r["name"],nsd_rhi=r["rhi"],nsd_full_r2=r["full_r2"])
                row["nsd_fixed"]=int(pid in sampled and float(r["full_r2"] or "nan")>=.02 and
                                       np.isfinite(float(r["rhi"] or "nan")))
                for name in vals:
                    v=[d[name] for d in subrows if d[name] is not None]
                    row[name]=float(np.mean(v)) if v else None
                    if name=="rhi":
                        row["n_subjects"]=len(v)
                group.append(row)
            subset=[r for r in group if r["variant"]==variant and r["nsd_fixed"]]
            kept=[r for r in subset if r["n_subjects"]>len(subjects)//2]
            results.append(dict(atlas=n,variant=variant,n_subjects=len(subjects),fixed_n=len(subset),
                                valid_n=len(kept),status="descriptive_only",
                                r=float(np.corrcoef([float(r["nsd_rhi"]) for r in kept],[r["rhi"] for r in kept])[0,1])
                                if len(kept)>=10 else None))
        write(report/f"group_{n}.csv",group)
    write(report/"parcel_summary.csv",results)
    print("NSD comparison (descriptive, no inference):",results)


def check_runtime(nsd,root,out,env):
    import importlib.util
    report=dict(packages=env,python=sys.version.split()[0],cuda_available=False)
    missing=[mod for mod in ("torch","torchvision","open_clip","PIL","numpy","tqdm")
             if importlib.util.find_spec(mod) is None]
    report["missing_for_features"]=missing
    try:
        import torch
        report["torch_build"]=str(torch.__version__)
        report["cuda_build"]=torch.version.cuda
        report["cuda_available"]=bool(torch.cuda.is_available())
        if report["cuda_available"]:
            report["gpu"]=torch.cuda.get_device_name(0)
            report["vram_GiB"]=round(torch.cuda.get_device_properties(0).total_memory/2**30,1)
    except Exception as exc:
        report["torch_error"]=str(exc)
    if not missing:
        try:
            import torchvision,open_clip
            report["import_ok"]=True
        except Exception as exc:
            report["import_ok"]=False
            report["import_error"]=str(exc)
    ready=report.get("import_ok",False) and report["cuda_available"]
    report["current_gpu_imports_ok"]=ready
    print("CUDA:",report.get("gpu","not available"),"missing:",missing,flush=True)
    print("NEXT: smoke --device cuda" if ready else
          "USE NSD GPU ENVIRONMENT before features. Check reports/runtime.json.",flush=True)
    js(out/"reports"/"runtime.json",report)
    return ready


def visual_masks(nsd,vertices):
    """One atlas only for reliability. Its Vis parcels are independent of NOD scores."""
    masks={"left_all":np.ones(len(vertices),bool)}
    for n in (400,200):
        name=f"Schaefer2018_{n}Parcels_7Networks_order.dlabel.nii"
        f=nsd/"newresult"/f"stage4a_schaefer{n}"/"functional_all_parcels.csv"
        atlas=next((p/"atlases"/"schaefer2018_fslr32k"/name for p in [nsd/"newresult",nsd]
                    if (p/"atlases"/"schaefer2018_fslr32k"/name).is_file()),None)
        if not f.is_file() or atlas is None:
            continue
        ref=[r for r in table(f) if r["hemisphere"]=="L"]
        lookup={r["name"].strip():int(r["id"]) for r in ref}
        labels=parse_cifti2_dlabel_lh_pure_python(atlas,lookup)
        require(len(labels)==SURF and set(labels)-{0}==set(lookup.values()),"Atlas labels do not match NSD")
        ids=[int(r["id"]) for r in ref if r.get("network")=="Vis" or "_Vis_" in r["name"]]
        use=np.isin(labels[vertices],ids)
        if use.any():
            masks[f"Vis_{n}"]=use
            masks[f"other_{n}"]=(labels[vertices]>0)&~use
            break
    return masks


def repeat_check(root,nsd,out,subjects):
    """Descriptive QC only. No selection of runs, subjects or regions from these results."""
    report=out/"reports"
    runlist=table(out/"audit"/"runs.csv")
    trials=defaultdict(list)
    for row in table(out/"audit"/"trials.csv"):
        if row["session"]=="coco":
            trials[row["subject"],int(row["run"])].append(row)
    overlap={r["file"]:r["seen"] for r in table(out/"audit"/"coco_overlap.csv")}
    vertices=np.load(out/"audit"/"vertices.npy")
    warnings=[]
    try:
        masks=visual_masks(nsd,vertices)
    except Exception as e:
        warnings.append(str(e))
        masks={"left_all":np.ones(len(vertices),bool)}
    if len(masks)==1:
        warnings.append("No matching local fslr32k Vis atlas. Only left_all was evaluated.")
    summaries,details=[],[]
    for s in tqdm(subjects,desc="COCO repeat QC"):
        files={int(r["run"]):r["beta"] for r in runlist if r["session"]=="coco" and r["subject"]==s}
        require(sorted(files)==list(range(1,11 if s=="sub-01" else 12)),s+" bad run list")
        labels=sorted(overlap)
        require(len(labels)==120,"Invalid COCO test set")
        arrays=[]
        for i in sorted(files):
            seq=sorted(trials[s,i],key=lambda r:int(r["beta_row"]))
            keys=[token(r["image"]) for r in seq]
            y,v,names=read_beta(root/files[i])
            require(sorted(keys)==labels and list(range(120))==[int(r["beta_row"]) for r in seq],
                    f"{s} {i} trial map mismatch")
            if any(token(k) for k in names):
                require([token(k) for k in names]==keys,f"{s} {i} beta names changed")
            require(np.array_equal(v,vertices) and np.isfinite(y).all(),s+" beta data changed")
            arrays.append(norm(y[np.argsort(keys)]))
        a=np.stack(arrays)
        del arrays
        for mode,indices in [("first10",np.arange(10)),("last10",np.arange(len(a)-10,len(a))),
                             ("allruns",np.arange(len(a)))]:
            if len(a)==10 and mode!="first10":
                continue
            odd=a[indices[indices%2==0]].mean(0)
            even=a[indices[indices%2==1]].mean(0)
            tests={"all120":np.ones(len(labels),bool)}
            if mode=="first10" and all(overlap[k] in ("0","1") for k in labels):
                unseen=np.array([overlap[k]=="0" for k in labels])
                if 30<=unseen.sum()<120:
                    tests["unseen_by_NSD"]=unseen
            for subset,take in tests.items():
                if subset=="unseen_by_NSD":
                    small=np.stack([norm(a[i,take]) for i in indices])
                    r=colcorr(small[::2].mean(0),small[1::2].mean(0))
                else:
                    r=colcorr(odd[take],even[take])
                for label,m in masks.items():
                    vals=r[m & np.isfinite(r)]
                    summaries.append(dict(subject=s,scope=label,variant=mode,images=subset,
                                          n_images=int(take.sum()),n_vertices=len(vals),n_runs=len(indices),
                                          median_odd_even_r=finite_stat(vals),
                                          positive_fraction=float((vals>0).mean()) if len(vals) else None))
        total=a.sum(0)
        for j in range(len(a)):
            rc=colcorr(a[j],(total-a[j])/(len(a)-1))
            for label,m in masks.items():
                details.append(dict(subject=s,scope=label,run=j+1,median_vs_others=finite_stat(rc[m])))
        del a
    write(report/"COCO_split_half.csv",summaries)
    write(report/"COCO_per_run.csv",details)
    qc=dict(warnings=warnings,scope_sizes={k:int(v.sum()) for k,v in masks.items()},
            notes="Medians of vertex-wise Pearson r. No reliability-based run exclusion.")
    for group in masks:
        values=[r["median_odd_even_r"] for r in summaries if r["scope"]==group and
                r["variant"]=="first10" and r["images"]=="all120" and r["median_odd_even_r"] is not None]
        qc[group]=float(np.median(values)) if values else None
    print("Median split-half QC:",qc,flush=True)
    js(report/"COCO_QC.json",qc)


def smoke(args,root,out,names):
    # The real weights and eight actual files. No feature cache is created.
    dev=device_for(args)
    nets=load_models(args,dev)
    coco=[k for k in names if k.startswith("stimuli/coco/")]
    train=[k for k in names if k.startswith("stimuli/imagenet/")]
    paths=[root/group[i] for group in (train,coco) for i in np.linspace(0,len(group)-1,4,dtype=int)]
    blocks=feature_batch(paths,nets,dev)
    checks={}
    for k,v in zip(DIMS,blocks):
        require(v.shape==(8,DIMS[k]) and np.isfinite(v).all(),f"Invalid {k} outputs")
        require(float(v.astype(float).std(0).mean())>1e-9,f"Constant {k} outputs")
        checks[k]=dict(shape=list(v.shape),dtype=str(v.dtype))
    norms=np.linalg.norm(blocks[-1],axis=1)
    require(np.allclose(norms,1.,atol=.003),"CLIP normalization error")
    js(out/"reports"/"smoke.json",dict(device=str(dev),features=checks,passed=True))
    print("Model checks:",checks,flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",nargs="?",default="check",choices=["audit","check","smoke","features","encode","parcels","all"])
    parser.add_argument("--root",type=Path,default=Path("data/nsd/NOD"))
    parser.add_argument("--nsd",type=Path,help="Default: parent of NOD root")
    parser.add_argument("--out",type=Path)
    parser.add_argument("--subjects",nargs="+",type=int,choices=range(1,10))
    parser.add_argument("--batch",type=int,default=32)
    parser.add_argument("--device",choices=["auto","cuda","cpu"],default="auto")
    parser.add_argument("--allow-weights",action="store_true",help="Allow fetching missing model weights")
    args=parser.parse_args()
    root=args.root.resolve()
    require(root.is_dir(),f"Missing root {root}")
    require(args.batch>0,"--batch must be positive")
    nsd=args.nsd or root.parent
    subjects=[f"sub-{s:02d}" for s in sorted(set(args.subjects or range(1,10)))]
    scope="full" if len(subjects)==9 else "_".join(s[-2:] for s in subjects)
    out=(args.out or root/"results_v1")/scope
    report=out/"reports"
    report.mkdir(exist_ok=True,parents=True)
    env={}
    for name in ("numpy","Pillow","nibabel","tqdm","torch","torchvision","open_clip_torch","scikit-learn"):
        try:
            env[name]=version(name)
        except PackageNotFoundError:
            env[name]="not installed"
    state=dict(version=VERSION,script_revision="1.1",stage=args.stage,started=datetime.now().isoformat(),subjects=subjects,
               python=sys.version,packages=env,complete=False)
    print("Output:",out,flush=True)
    try:
        if args.stage in ("audit","all"):
            audit(args,root,nsd,out,subjects)
            bundle(out)
        if args.stage!="audit":
            status=read(out/"audit"/"status.json")
            require(status["complete"] and status["subjects"]==subjects,"Run audit with the same --subjects first.")
            names=[r["image"] for r in table(out/"audit"/"images.csv")]
            require(names==sorted(set(names)) and len(names)==4000*len(subjects)+120,"Invalid image list")
            if args.stage=="check":
                check_runtime(nsd,root,out,env)
                repeat_check(root,nsd,out,subjects)
            if args.stage=="smoke":
                check_runtime(nsd,root,out,env)
                smoke(args,root,out,names)
            if args.stage in ("features","all"):
                features(args,root,out,names)
            if args.stage in ("encode","all"):
                encode(args,root,out,subjects,names,status)
            if args.stage in ("parcels","encode","all"):
                parcels(nsd,out,subjects)
        state["complete"]=True
        print("CHECK FINISHED (see runtime.json)" if args.stage=="check" else "PASS "+args.stage,flush=True)
    except BaseException as exc:
        state.update(error=str(exc),traceback=traceback.format_exc())
        raise
    finally:
        if args.stage in ("smoke","check"):
            js(report/(args.stage+"_status.json"),state)
        else:
            js(report/"latest.json",state)
        bundle(out)

if __name__=="__main__":
    main()
