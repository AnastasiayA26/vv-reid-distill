"""Evaluate raw frozen RADIO global/patch descriptors, without any SKU training."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from .data import ManifestDataset
from .models import SKUEncoder, RADIO_MODELS
from .pipeline_eval import encode_dataset, retrieval_report
from .train import resolve_device
from .utils import load_yaml


def main():
    p=argparse.ArgumentParser(description='Zero-training C-RADIO gallery/query retrieval baseline')
    p.add_argument('--config', type=Path, required=True)
    p.add_argument('--gallery-manifest', type=Path, default=None)
    p.add_argument('--query-manifest', type=Path, default=None)
    p.add_argument('--gallery-split', default='train')
    p.add_argument('--query-split', default='val')
    p.add_argument('--pooling', choices=('summary','mean','gem'), default=None)
    p.add_argument('--device', default='auto')
    p.add_argument('--batch-size', type=int, default=24)
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--output', type=Path, default=Path('runs/radio_raw_probe.json'))
    args=p.parse_args()
    cfg=load_yaml(args.config)
    data=cfg['data']; model_cfg=cfg['model']
    if model_cfg['name'] not in RADIO_MODELS:
        raise ValueError('sku-radio-probe requires a C-RADIO model.name')
    if list(map(float,data.get('mean',[0,0,0])))!=[0.,0.,0.] or list(map(float,data.get('std',[1,1,1])))!=[1.,1.,1.]:
        raise ValueError('RADIO expects raw float RGB; mean must be 0 and std must be 1')
    radio=dict(model_cfg.get('radio') or {})
    if args.pooling:
        radio['pooling']=args.pooling
    if radio.get('pooling')=='attention':
        raise ValueError('Raw RADIO probe cannot use untrained attention pooling; use summary/mean/gem')
    device=resolve_device(args.device)
    model=SKUEncoder(model_cfg['name'], pretrained=True, head='radio_raw', radio=radio).to(device).eval()
    def dataset(manifest, split):
        return ManifestDataset(
            manifest=manifest, split=split, image_size=int(data['image_size']),
            train=False, mean=data.get('mean',[0,0,0]), std=data.get('std',[1,1,1]),
            preprocessing=data.get('preprocessing'),
            source_allowlist=['custom'],require_masked=bool(data.get('require_masked',True)),
            reprocess_preprocessed=bool(data.get('reprocess_preprocessed',False)),
        )
    g=dataset(args.gallery_manifest or Path(data['manifest']),args.gallery_split)
    q=dataset(args.query_manifest or Path(data['manifest']),args.query_split)
    gv=encode_dataset(model,g,device,args.batch_size,args.workers)
    qv=encode_dataset(model,q,device,args.batch_size,args.workers)
    report,_=retrieval_report(
        gv,g.df.sku_id.astype(str).tolist(),qv,q.df.sku_id.astype(str).tolist(),
        backend='exact',top_k=5,max_annoy_distance=0.8,
        positive_annoy_distance_limit=0.8,
    )
    payload={'backbone':model_cfg['name'], 'version':radio.get('version', RADIO_MODELS[model_cfg['name']][0]),'pooling':radio.get('pooling','mean'),
             'num_gallery':len(g),'num_queries':len(q),'embedding_dim':model.embedding_dim,
             'metrics':report}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(payload,indent=2,allow_nan=False),encoding='utf-8')
    print(json.dumps(payload,indent=2))

if __name__=='__main__':
    main()
