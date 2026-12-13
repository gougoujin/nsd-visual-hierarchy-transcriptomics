#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""NSD Stage 2: prepare natural-image feature matrices, by HDF5 row index.

This script does NOT fit fMRI encoding models yet. It creates one feature row
per image, so the Stage-1 trial tables can reference each row directly using
nsd_image_index_0based. Output is stored under ./data/nsd

Modes:
  low    Hand-engineered low-level visual statistics, offline, CPU
  cnn    Pretrained ResNet18: early (layer1), middle (layer3) features
  clip   Pretrained CLIP ViT-B/32 image embedding (requires open_clip_torch)

To test without touching the full output:
  py NSD_stage2_features.py --root ./results --mode low --limit 64
To process all stimuli:
  py NSD_stage2_features.py --root ./results --mode low
  py NSD_stage2_features.py --root ./results --mode cnn
  py NSD_stage2_features.py --root ./results --mode clip

Pretrained model weights download automatically on first use. They should be
cached by PyTorch / open_clip, so future runs need not re-download them.

This is a stimulus feature engineering stage, NOT a biological inference stage.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import h5py
import numpy as np
from numpy.lib.format import open_memmap
from PIL import Image
from tqdm import tqdm


FEATURES = {
    'low': [('low_level.npy', 78)],
    'cnn': [('cnn_early.npy', 64), ('cnn_middle.npy', 256)],
    'clip': [('clip_semantic.npy', 512)],
}


def low_features(im: np.ndarray) -> np.ndarray:
    """78 features: RGB hist 24 + means/std 6 + luminance-grid 16 +
    gradient orientation 8 + FFT radial bands 8 + RGB grid 3x? Wait!
    We intentionally return exactly 78 features (documented below).
    """
    # RGB hist: 8 bins per channel -> 24
    # RGB mean/std -> 6
    # Luminance in 4x4 spatial bins -> 16
    # Sobel/gradient orientation (8 orientation bins) -> 8
    # FFT radially binned spectrum -> 8
    # RGB each 2x2 spatial-grid means (12) -> 12
    # Luminance global std, gradients mean/std, contrast = 4
    # Total 24+6+16+8+8+12+4=78
    rgb = np.asarray(Image.fromarray(im, 'RGB').resize((64,64)), dtype=np.float32) / 255.0
    vals: list[np.ndarray] = []
    for ch in range(3):
        vals.append(np.histogram(rgb[...,ch], bins=8, range=(0,1), density=False)[0].astype(np.float32)/4096)
    vals.append(rgb.mean(axis=(0,1)).astype(np.float32))
    vals.append(rgb.std(axis=(0,1)).astype(np.float32))
    gray = rgb @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
    vals.append(gray.reshape(4,16,4,16).mean(axis=(1,3)).reshape(-1))
    # Central differences; orientations ignore exactly zero-magnitude responses.
    gx = np.empty_like(gray); gy = np.empty_like(gray)
    gx[:,1:-1] = .5*(gray[:,2:]-gray[:,:-2]); gx[:,0] = gray[:,1]-gray[:,0]; gx[:,-1]=gray[:,-1]-gray[:,-2]
    gy[1:-1,:] = .5*(gray[2:,:]-gray[:-2,:]); gy[0,:] = gray[1,:]-gray[0,:]; gy[-1,:]=gray[-1,:]-gray[-2,:]
    magn = np.hypot(gx,gy)
    ori = np.mod(np.arctan2(gy,gx),np.pi)
    hist = np.histogram(ori, bins=8, range=(0,np.pi), weights=magn)[0].astype(np.float32)
    vals.append(hist / (hist.sum()+1e-8))
    centered = gray - gray.mean()
    ft = np.abs(np.fft.fftshift(np.fft.fft2(centered)))**2
    fr = np.fft.fftshift(np.fft.fftfreq(64))
    yy,xx = np.meshgrid(fr,fr,indexing='ij')
    radius = np.sqrt(xx**2+yy**2)
    bands = []
    edges = np.linspace(0,.7072,9)
    for a,b in zip(edges[:-1],edges[1:]):
        z=ft[(radius>=a)&(radius<b)]
        bands.append(np.log1p(float(z.mean())) if len(z) else 0.0)
    vals.append(np.asarray(bands,dtype=np.float32))
    vals.append(rgb.reshape(2,32,2,32,3).mean(axis=(1,3)).reshape(-1))
    vals.append(np.array([gray.std(),magn.mean(),magn.std(),
                          float(np.quantile(gray,.9)-np.quantile(gray,.1))],dtype=np.float32))
    output = np.concatenate(vals).astype(np.float32)
    assert output.size == 78, output.shape
    return output


def image_from_hdf5(h5, i: int) -> Image.Image:
    raw=np.asarray(h5['imgBrick'][i], dtype=np.uint8)
    if raw.ndim != 3: raise ValueError(f'Image {i}: unexpected shape {raw.shape}')
    if raw.shape[0] == 3 and raw.shape[-1] != 3: raw=np.moveaxis(raw,0,-1)
    if raw.shape[-1]!=3: raise ValueError(f'Image {i}: unsupported shape {raw.shape}')
    return Image.fromarray(raw, 'RGB')


def save_json(path: Path, obj: dict):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False),encoding='utf-8')
    os.replace(tmp,path)


def outputs_for(mode: str, dst: Path, n: int):
    state_file=dst/f'{mode}_progress.json'
    targets=FEATURES[mode]
    existing=[(dst/name).exists() for name,_ in targets]
    if any(existing) and not all(existing):
        raise RuntimeError(f'Incomplete {mode} output set: {existing}. Do not manually delete individual matrices.')
    if state_file.exists():
        state=json.loads(state_file.read_text(encoding='utf-8'))
        if state.get('images_total')!=n:
            raise RuntimeError(f'{mode} progress recorded for {state.get("images_total")} images, now {n}')
        if not all(existing): raise RuntimeError(f'{mode} progress exists but feature arrays missing')
        out={name:np.load(dst/name,mmap_mode='r+') for name,_ in targets}
        for name,dim in targets:
            if out[name].shape!=(n,dim):
                raise RuntimeError(f'{name}: shape {out[name].shape}, expected {(n,dim)}')
        start=state['next_index']
    else:
        if any(existing): raise RuntimeError('Feature arrays exist but progress state missing; refusing to overwrite')
        out={name:open_memmap(dst/name, mode='w+', dtype=np.float32,shape=(n,dim)) for name,dim in targets}
        start=0
        state={'mode':mode,'images_total':n,'next_index':0,'completed':False}
        save_json(state_file,state)
    return out, state_file, state, start


def flush_progress(arrays, state_file, state, next_index):
    for arr in arrays.values(): arr.flush()
    state.update(next_index=next_index, completed=(next_index>=state['images_total']),
                 last_update_utc=datetime.now(timezone.utc).isoformat())
    save_json(state_file,state)


def low_run(h5, outputs, state_file, state, start, n, batch):
    prog=tqdm(range(start,n),desc='Low-level image features',unit='image')
    for j,i in enumerate(prog,1):
        outputs['low_level.npy'][i]=low_features(np.asarray(image_from_hdf5(h5,i),dtype=np.uint8))
        if j%batch==0: flush_progress(outputs,state_file,state,i+1)
    flush_progress(outputs,state_file,state,n)


def run_cnn(h5,outputs,state_file,state,start,n,batch,device):
    import torch
    from torchvision import models
    from torchvision.transforms import v2
    model=models.resnet18(weights=models.ResNet18_Weights.DEFAULT).to(device).eval()
    transform=models.ResNet18_Weights.DEFAULT.transforms()
    activations={}
    handles=[]
    handles.append(model.layer1.register_forward_hook(lambda m,i,o: activations.__setitem__('early',o)))
    handles.append(model.layer3.register_forward_hook(lambda m,i,o: activations.__setitem__('middle',o)))
    try:
        with torch.inference_mode():
            for st in tqdm(range(start,n,batch),desc='ResNet18 feature extraction',unit='batch'):
                ed=min(st+batch,n)
                input_batch=torch.stack([transform(image_from_hdf5(h5,i)) for i in range(st,ed)]).to(device)
                _=model(input_batch)
                early=activations['early'].mean(dim=(-2,-1)).cpu().numpy().astype(np.float32)
                middle=activations['middle'].mean(dim=(-2,-1)).cpu().numpy().astype(np.float32)
                outputs['cnn_early.npy'][st:ed]=early
                outputs['cnn_middle.npy'][st:ed]=middle
                flush_progress(outputs,state_file,state,ed)
                activations.clear()
    finally:
        for h in handles: h.remove()


def run_clip(h5,outputs,state_file,state,start,n,batch,device):
    import torch
    try: import open_clip
    except ImportError as e:
        raise SystemExit('CLIP mode needs open_clip_torch: py -m pip install open_clip_torch') from e
    model,_,preproc=open_clip.create_model_and_transforms('ViT-B-32',pretrained='openai',device=device)
    model.eval()
    with torch.inference_mode():
        for st in tqdm(range(start,n,batch),desc='CLIP image features',unit='batch'):
            ed=min(st+batch,n)
            inputs=torch.stack([preproc(image_from_hdf5(h5,i)) for i in range(st,ed)]).to(device)
            emb=model.encode_image(inputs)
            emb=emb/(emb.norm(dim=-1,keepdim=True)+1e-6)
            features=emb.float().cpu().numpy()
            if features.shape[1]!=512: raise RuntimeError(f'Expected 512 CLIP features, got {features.shape}')
            outputs['clip_semantic.npy'][st:ed]=features
            flush_progress(outputs,state_file,state,ed)


def main():
    ap=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--root',type=Path,default=Path('./data/nsd'))
    ap.add_argument('--mode',choices=FEATURES.keys(),default='low')
    ap.add_argument('--batch-size',type=int,default=32)
    ap.add_argument('--limit',type=int,default=None,help='test on first N images, outputs separate in _test_N')
    ap.add_argument('--device',choices=['auto','cpu','cuda'],default='auto')
    a=ap.parse_args()
    if a.batch_size<1: ap.error('--batch-size must be >= 1')
    h5_path=a.root/'nsddata_stimuli'/'stimuli'/'nsd'/'nsd_stimuli.hdf5'
    if not h5_path.is_file(): raise SystemExit(f'NSD image file not found: {h5_path}')
    dst=a.root/'analysis'/'features'
    with h5py.File(h5_path,'r') as h5:
        if 'imgBrick' not in h5: raise SystemExit('imgBrick not found in HDF5')
        n_available=h5['imgBrick'].shape[0]
        if n_available!=73000: raise SystemExit(f'Expected 73000 images, got {n_available}')
        n=min(n_available,a.limit) if a.limit is not None else n_available
        if n<1: ap.error('--limit must be >=1')
        if a.limit is not None: dst=dst/f'_test_{n}'
        dst.mkdir(parents=True,exist_ok=True)
        out, state_file,state,start=outputs_for(a.mode,dst,n)
        if start>=n:
            print(f'Already complete: mode={a.mode}, images={n}, location={dst}')
            return
        device='cpu'
        if a.mode!='low':
            try: import torch
            except ImportError as e: raise SystemExit('Install pytorch + torchvision first') from e
            device='cuda' if (a.device=='auto' and torch.cuda.is_available()) else ('cpu' if a.device=='auto' else a.device)
            if device=='cuda' and not torch.cuda.is_available():
                raise SystemExit('CUDA device requested but not available; use --device cpu')
        print(f'Root: {a.root} | Mode: {a.mode} | Images: {n} | Starting at: {start} | Device: {device}')
        if a.mode=='low': low_run(h5,out,state_file,state,start,n,a.batch_size)
        elif a.mode=='cnn': run_cnn(h5,out,state_file,state,start,n,a.batch_size,device)
        elif a.mode=='clip': run_clip(h5,out,state_file,state,start,n,a.batch_size,device)
        print(f'COMPLETE: {a.mode}, feature matrices in {dst}')

if __name__=='__main__': main()
