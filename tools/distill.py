"""Standalone, resumable ReID distillation. No OpenAI/agent dependency."""
import argparse, collections, csv, hashlib, json, os, random, sys, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset, Subset
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'vendor/sku-reid/src'))
from sku_reid.data import ManifestDataset, PKBatchSampler
from sku_reid.models import SKUEncoder, encoder_from_checkpoint, load_encoder_state
from sku_reid.losses import ArcFaceLoss
from sku_reid.episodic_validation import support_query_indices, arcface_prototype_logits

def seed(n=42):
    random.seed(n); np.random.seed(n); torch.manual_seed(n)

def save_json(p, x):
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + '.tmp'); tmp.write_text(json.dumps(x, indent=2, default=str)); tmp.replace(p)

def atomic_save(x, p):
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix('.tmp'); torch.save(x, tmp); tmp.replace(p)

def checkpoint():
    return torch.load(ROOT/'weights/radio_reid.pt', map_location='cpu', weights_only=True)

def dataset(c, classes, train=False, size=None):
    d = c['config']['data']
    return ManifestDataset(manifest=None, split='all', cutouts_root=ROOT/'data/all_stage5_cutouts',
        image_size=size or d['image_size'], train=train, mean=(0,0,0), std=(1,1,1),
        augmentation=d.get('augmentation'), preprocessing=d.get('preprocessing'),
        source_allowlist=['custom'], require_masked=True, include_sku_ids=classes)

def prepare():
    c = checkpoint(); train = sorted(c['class_to_idx']); held = sorted(c['unseen_holdout_skus'])
    folders = sorted(p.name for p in (ROOT/'data/all_stage5_cutouts').iterdir() if p.is_dir())
    assert len(train)==53 and len(held)==13 and not set(train)&set(held)
    assert set(train+held)<=set(folders), 'Checkpoint classes missing in dataset'
    extra = sorted(set(folders)-set(train+held))
    split = dict(seed=42, train=train, heldout=held, extra_unused=extra,
        source='checkpoint metadata; user explicitly approved 53/13 over remembered alphabetical57')
    save_json(ROOT/'splits/checkpoint53_13.json', split)
    # Verify every source image on CPU before scheduling GPU workloads.
    counts=collections.Counter(); hashes={}; cross=[]; modes=collections.Counter()
    for p in sorted((ROOT/'data/all_stage5_cutouts').glob('*/*.png')):
        with Image.open(p) as im: im.verify()
        with Image.open(p) as im: modes[im.mode]+=1
        counts[p.parent.name]+=1
        h=hashlib.sha256(p.read_bytes()).hexdigest()
        if h in hashes and hashes[h].parent.name!=p.parent.name: cross.append([str(hashes[h]),str(p)])
        hashes[h]=p
    assert not cross, f'Identical files with different labels: {cross[:3]}'
    ds=dataset(c,held); s,q,manifest=support_query_indices(ds,held,support_images=5,seed=42)
    assert not set(s)&set(q)
    save_json(ROOT/'splits/support_query.json',manifest)
    save_json(ROOT/'results/data_audit.json',dict(images=sum(counts.values()),counts=counts,modes=modes,
        support=len(s),query=len(q),checkpoint_metrics=c.get('metrics'),checkpoint_epoch=c.get('epoch'),
        caveat='Video-adjacent frames may inflate support/query similarity; no cross-video separation claimed.'))
    print('AUDIT OK',len(train),len(held),len(extra),sum(counts.values()),flush=True)

def teacher(c):
    m=encoder_from_checkpoint(c); load_encoder_state(m,c['model'])
    return m.eval().requires_grad_(False)

def amp(): return torch.autocast('cuda',dtype=torch.float16)

def benchmark(m,size):
    import subprocess
    m.eval(); x=torch.zeros(1,3,size,size,device='cuda'); result={}
    before=torch.cuda.memory_allocated(); torch.cuda.reset_peak_memory_stats()
    with torch.inference_mode():
        for precision in ['fp32','fp16']:
            from contextlib import nullcontext
            def call():
                with (amp() if precision=='fp16' else nullcontext()): return m(x)
            for _ in range(10):call()
            torch.cuda.synchronize(); times=[]
            for _ in range(50):
                t=time.perf_counter();call();torch.cuda.synchronize();times.append((time.perf_counter()-t)*1000)
            result[precision]=dict(median_ms=float(np.median(times)),p95_ms=float(np.percentile(times,95)))
    result.update(batch=1,input_size=size,total_parameters=sum(p.numel() for p in m.parameters()),
        peak_allocated_bytes=torch.cuda.max_memory_allocated(),resident_before_bytes=before,
        caveat='Shared GPU: timings provisional, not isolated performance claims. Precision labels describe outer autocast; RADIO wrapper internally uses BF16 on supported CUDA.',
        gpu_snapshot=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used,utilization.gpu','--format=csv'],text=True))
    return result

class Student(nn.Module):
    def __init__(self,name,pretrained=True):
        super().__init__(); self.encoder=SKUEncoder(name,512,pretrained=pretrained,head='projection')
        self.register_buffer('mean',torch.tensor([.485,.456,.406]).view(1,3,1,1))
        self.register_buffer('std',torch.tensor([.229,.224,.225]).view(1,3,1,1))
    def forward(self,x): return self.encoder((x-self.mean)/self.std)

def encode(m,ds,batch=2):
    out=[]
    with torch.inference_mode():
        for x,*_ in DataLoader(ds,batch_size=batch,num_workers=2):
            with amp(): z=m(x.cuda())
            out.append(F.normalize(z.float(),dim=-1).cpu())
    return torch.cat(out)

def retrieval(z, ds, held):
    s,q,_=support_query_indices(ds,held,support_images=5,seed=42)
    labels=[str(x) for x in ds.df.sku_id]; gids=np.array([labels[i] for i in s]); qids=np.array([labels[i] for i in q])
    scores=(z[q]@z[s].T).numpy(); order=np.argsort(-scores,axis=1,kind='stable'); hits=gids[order]==qids[:,None]
    proto=F.normalize(torch.stack([z[[i for i in s if labels[i]==k]].mean(0) for k in held]),dim=-1)
    y=torch.tensor([held.index(k) for k in qids]); p=z[q]@proto.T
    loss=F.cross_entropy(arcface_prototype_logits(z[q],proto,y,margin=.3,scale=32),y).item()
    ap=((np.cumsum(hits,axis=1)/np.arange(1,len(s)+1))*hits).sum(1)/hits.sum(1)
    return dict(recall_at_1=float(hits[:,0].mean()),recall_at_5=float(hits[:,:5].any(1).mean()),
        prototype_accuracy=float((p.argmax(1)==y).float().mean()),mAP=float(ap.mean()),
        episodic_arcface=loss,query_images=len(q),support_images=len(s),
        per_class_recall={k:float(hits[qids==k,0].mean()) for k in held})

def eval_teacher():
    assert (ROOT/'results/assets_ready.json').exists(), 'Asset prefetch failed; see logs/prefetch.log'
    c=checkpoint(); split=json.loads((ROOT/'splits/checkpoint53_13.json').read_text())
    ds=dataset(c,split['heldout']); m=teacher(c).cuda(); z=encode(m,ds)
    result=retrieval(z,ds,split['heldout']); result['benchmark']=benchmark(m,ds.image_size); save_json(ROOT/'results/teacher.json',result)
    np.save(ROOT/'cache/teacher_heldout.npy',z.numpy())
    expected=c.get('metrics',{}).get('val_episodic_arcface')
    print('TEACHER',result, 'checkpoint_loss',expected,flush=True)
    # Different image corpus may legitimately change loss; investigate rather than silently continue.
    if result['recall_at_1']<.90 or (expected is not None and abs(result['episodic_arcface']-expected)>.05):
        raise RuntimeError('Teacher reproduction differs substantially; see results/teacher.json. Training blocked.')

def cache_views(views=4):
    c=checkpoint(); split=json.loads((ROOT/'splits/checkpoint53_13.json').read_text())
    ds=dataset(c,split['train'],train=True); m=teacher(c).cuda()
    target=ROOT/'cache/train_views'; target.mkdir(parents=True,exist_ok=True)
    # Save exact FP32 student inputs: teacher sees original augmented384, student its224 resize.
    rows=[]
    with torch.inference_mode():
        for i in range(len(ds)):
            for v in range(views):
                name=f'{i:05d}_{v:02d}.pt'; path=target/name
                rows.append(dict(file=name,label=int(ds.targets[i]),sku=str(ds.df.iloc[i].sku_id),source=str(ds.df.iloc[i].path)))
                if path.exists(): continue
                seed(42+i*views+v); x,y,_,_=ds[i]
                with amp(): z=m(x[None].cuda())
                small=F.interpolate(x[None],size=(224,224),mode='bilinear',align_corners=False)[0].contiguous()
                atomic_save(dict(image=small.cpu(),target=F.normalize(z.float(),dim=-1)[0].cpu()),path)
            if i%50==0: print('CACHE',i,'/',len(ds),flush=True)
    save_json(target/'manifest.json',dict(rows=rows,classes=ds.class_to_idx,views=views,
        teacher_checkpoint_sha256=hashlib.sha256((ROOT/'weights/radio_reid.pt').read_bytes()).hexdigest(),
        protocol='4 fixed strong augmented views/image; identical views for all baselines/KD; no heldout training'))

class Cached(Dataset):
    def __init__(self):
        self.root=ROOT/'cache/train_views'; self.meta=json.loads((self.root/'manifest.json').read_text()); self.rows=self.meta['rows']; self.targets=[r['label'] for r in self.rows]
    def __len__(self): return len(self.rows)
    def __getitem__(self,i):
        x=torch.load(self.root/self.rows[i]['file'],weights_only=True,map_location='cpu')
        return x['image'],self.rows[i]['label'],x['target']

def train(name,weight,epochs=30):
    seed(); torch.set_num_threads(4)
    ds=Cached(); tag=f'{name}_kd{weight:g}'; folder=ROOT/'runs'/tag; folder.mkdir(parents=True,exist_ok=True)
    # Each epoch has approximately one pass over original training images, not all4 views.
    sampler=PKBatchSampler(ds.targets,8,4,batches_per_epoch=max(1,len(ds)//ds.meta['views']//32))
    loader=DataLoader(ds,batch_sampler=sampler,num_workers=4,pin_memory=True)
    exists=(folder/'last.pt').exists(); m=Student(name,pretrained=not exists).cuda()
    loss_fn=ArcFaceLoss(512,len(ds.meta['classes']),32,.3).cuda()
    opt=torch.optim.AdamW(list(m.parameters())+list(loss_fn.parameters()),lr=1e-4,weight_decay=1e-4)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs,eta_min=1e-6); scaler=torch.amp.GradScaler('cuda')
    start=0
    if exists:
        c=torch.load(folder/'last.pt',weights_only=True,map_location='cpu'); m.load_state_dict(c['model']); loss_fn.load_state_dict(c['arcface']); opt.load_state_dict(c['optimizer']); sched.load_state_dict(c['scheduler']); scaler.load_state_dict(c['scaler']); start=c['epoch']+1
    config=dict(model=name,kd_weight=weight,epochs=epochs,seed=42,batch=32,P=8,K=4,lr=1e-4,
        input=224,teacher_input=384,fixed_views=ds.meta['views'],batches_per_epoch=len(sampler),
        selection='last epoch, no heldout tuning',normalization='ImageNet in Student.forward',
        split=str(ROOT/'splits/checkpoint53_13.json'))
    save_json(ROOT/'configs_exp'/f'{tag}.json',config)
    for epoch in range(start,epochs):
        seed(42+epoch); m.train(); t=time.monotonic(); totals=np.zeros(3)
        for x,y,zt in loader:
            x=x.cuda(non_blocking=True); y=y.cuda(non_blocking=True); zt=zt.cuda(non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with amp(): zs=m(x)
            arc=loss_fn(zs.float(),y); kd=(1-F.cosine_similarity(zs.float(),zt.float(),dim=-1)).mean(); loss=arc+weight*kd
            if not torch.isfinite(loss): raise RuntimeError('Non-finite loss')
            scaler.scale(loss).backward(); scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(list(m.parameters())+list(loss_fn.parameters()),1.)
            scaler.step(opt); scaler.update(); totals += [loss.item(),arc.item(),kd.item()]
        sched.step(); seconds=time.monotonic()-t
        atomic_save(dict(model=m.state_dict(),arcface=loss_fn.state_dict(),optimizer=opt.state_dict(),scheduler=sched.state_dict(),scaler=scaler.state_dict(),epoch=epoch,config=config),folder/'last.pt')
        record=dict(epoch=epoch+1,seconds=seconds,loss=totals[0]/len(loader),arcface=totals[1]/len(loader),kd=totals[2]/len(loader))
        with (folder/'history.jsonl').open('a') as f:f.write(json.dumps(record)+'\n')
        print(tag,record, 'remaining_hours_estimate',seconds*(epochs-epoch-1)/3600,flush=True)
    m.eval(); split=json.loads((ROOT/'splits/checkpoint53_13.json').read_text()); ev=dataset(checkpoint(),split['heldout'],size=224)
    z=encode(m,ev,batch=32); metrics=retrieval(z,ev,split['heldout']); metrics.update(run=tag,parameters=sum(p.numel() for p in m.parameters()),checkpoint_bytes=(folder/'last.pt').stat().st_size)
    atomic_save(dict(model=m.state_dict(),config=config),folder/'inference.pt'); metrics['inference_weights_bytes']=(folder/'inference.pt').stat().st_size
    metrics['benchmark']=benchmark(m,224)
    np.save(folder/'heldout_embeddings.npy',z.numpy()); save_json(ROOT/'results'/f'{tag}.json',metrics)
    print('RESULT',metrics,flush=True)

def cpu_test():
    seed(); a=torch.randn(8,512,requires_grad=True); b=torch.randn(8,512)
    loss=(1-F.cosine_similarity(a,b,dim=-1)).mean()+ArcFaceLoss(512,4)(a,torch.arange(8)%4)
    loss.backward(); assert torch.isfinite(a.grad).all()
    assert abs((1-F.cosine_similarity(b,b,dim=-1)).mean().item())<1e-5
    for name in ['repvit_m1_1','resnet50']:
        model=Student(name,pretrained=False).train(); x=torch.rand(2,3,224,224)
        z=model(x); assert z.shape==(2,512) and torch.isfinite(z).all()
        (z*b[:2]).sum().backward(); assert model.encoder.embedding.weight.grad is not None
        del model
    print('CPU KD/ArcFace gradient tests OK',flush=True)

def summary():
    rows=[]
    for p in sorted((ROOT/'results').glob('*.json')):
        d=json.loads(p.read_text())
        if 'recall_at_1' in d: rows.append({k:v for k,v in {**d,'run':d.get('run',p.stem)}.items() if not isinstance(v,dict)})
    if rows:
        keys=sorted(set().union(*(r.keys() for r in rows)))
        with (ROOT/'results/summary.csv').open('w') as f:
            w=csv.DictWriter(f,fieldnames=keys); w.writeheader(); w.writerows(rows)
    save_json(ROOT/'results/summary.json',rows)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['prepare','cpu-test','teacher','cache','train','summary']);p.add_argument('--model',default='repvit_m1_1',choices=['repvit_m1_1','resnet50']);p.add_argument('--weight',type=float,default=0);p.add_argument('--epochs',type=int,default=30);a=p.parse_args()
    torch.set_num_threads(4)
    if a.stage=='prepare':prepare()
    elif a.stage=='cpu-test':cpu_test()
    elif a.stage=='teacher':eval_teacher()
    elif a.stage=='cache':cache_views()
    elif a.stage=='train':train(a.model,a.weight,a.epochs)
    else:summary()
