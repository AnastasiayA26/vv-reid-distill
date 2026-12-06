"""Honest held-out evaluation v2: more classes, video-disjoint support/query, open-set gallery, 1-shot, class-bootstrap CI."""
import argparse, hashlib, json, random, re, sys, time
from collections import defaultdict
from pathlib import Path
import numpy as np, torch
from torch.nn import functional as F
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'tools'))
import distill as D
OUT = ROOT/'results/eval_v2'; OUT.mkdir(parents=True, exist_ok=True)
DATA = ROOT/'data/all_stage5_cutouts'

def video_key(name):
    m = re.search(r'(\d{6}-\d+Z__[0-9a-f]+)_mp4_frame_(\d+)', name)
    if m: return m.group(1), int(m.group(2))
    m = re.search(r'^(.*?)_frame_(\d+)_(\d+)', name)
    if m: return m.group(1), int(m.group(2))
    return 'single', 0

def load_model(tag):
    c = D.checkpoint()
    if tag == 'teacher': return D.teacher(c), c['config']['data']['image_size']
    ck = torch.load(ROOT/'runs'/tag/'inference.pt', map_location='cpu', weights_only=True)
    m = D.Student(ck['config']['model'], pretrained=False); m.load_state_dict(ck['model'])
    return m.eval(), 224

def embed(tag, batch):
    out = OUT/f'emb_{tag}.npy'
    if out.exists(): print('exists', out); return
    classes = sorted(p.name for p in DATA.iterdir() if p.is_dir())
    m, size = load_model(tag); m = m.cuda()
    ds = D.dataset(D.checkpoint(), classes, size=size)
    t = time.time(); z = D.encode(m, ds, batch=batch)
    np.save(out, z.numpy())
    index = dict(paths=[str(p) for p in ds.df.path], labels=[str(s) for s in ds.df.sku_id], size=size)
    ip = OUT/'index.json'
    if ip.exists():
        assert json.loads(ip.read_text())['paths'] == index['paths'], 'image order differs between models'
    else: D.save_json(ip, index)
    print('EMBED', tag, z.shape, f'{time.time()-t:.0f}s', flush=True)

def sha_rng(seed, key): return random.Random(int.from_bytes(hashlib.sha256(f'{seed}:{key}'.encode()).digest()[:8], 'big'))

def make_protocols(paths, labels, split):
    by = defaultdict(list)
    for i, (p, l) in enumerate(zip(paths, labels)): by[l].append(i)
    held13 = sorted(split['heldout']); held54 = sorted(split['heldout'] + split['extra_unused']); all107 = sorted(by)
    def random_k(c, k):  # same as repository: sha256 seed per class over path-sorted entries
        idx = sorted(by[c], key=lambda i: paths[i]); ch = set(sha_rng(42, c).sample(range(len(idx)), k))
        return [idx[j] for j in sorted(ch)], [idx[j] for j in range(len(idx)) if j not in ch]
    def video_k(c, k, gap=5):
        vids = defaultdict(list)
        for i in by[c]:
            v, f = video_key(Path(paths[i]).name); vids[v].append((f, i))
        order = sorted(vids)
        first = [i for _, i in sorted(vids[order[0]])]
        pos = np.linspace(0, len(first)-1, k).round().astype(int) if k > 1 else [len(first)//2]
        sup = [first[j] for j in pos]
        if len(order) > 1:   # video-disjoint queries
            qry = [i for v in order[1:] for _, i in sorted(vids[v])]
        else:                # single video: contiguous block for support, gap, queries after
            sup = first[:k]; qry = first[k+gap:]
        return sup, qry
    P = {}
    def add(name, query_classes, gallery_classes, fn, k):
        sup, qry = [], []
        for c in gallery_classes:
            s, q = fn(c, k); sup += s
            if c in query_classes: qry += q
        P[name] = dict(support=sup, query=qry, classes=gallery_classes, query_classes=query_classes)
    add('held13_random5', held13, held13, random_k, 5)       # previous protocol (reference)
    add('held13_video5', held13, held13, video_k, 5)
    add('held54_random5', held54, held54, random_k, 5)
    add('held54_video5', held54, held54, video_k, 5)
    add('held54_video1', held54, held54, video_k, 1)
    add('open107_video5', held54, all107, video_k, 5)         # gallery has ALL SKUs, train ones are distractors
    add('open107_video1', held54, all107, video_k, 1)
    return P

def metrics(z, labels, pr, boot=1000):
    labels = np.asarray(labels); s, q = np.array(pr['support']), np.array(pr['query'])
    zs, zq = torch.from_numpy(z[s]), torch.from_numpy(z[q]); gl, ql = labels[s], labels[q]
    sc = (zq @ zs.T).numpy(); order = np.argsort(-sc, 1, kind='stable'); hits = gl[order] == ql[:, None]
    classes = pr['classes']; proto = F.normalize(torch.stack([zs[torch.from_numpy(gl == c)].mean(0) for c in classes]), dim=-1)
    pred_proto = np.asarray(classes)[(zq @ proto.T).argmax(1).numpy()]
    top1 = gl[order[:, 0]]; r1 = hits[:, 0]; pa = pred_proto == ql
    ap = ((np.cumsum(hits, 1) / np.arange(1, hits.shape[1]+1)) * hits).sum(1) / np.maximum(hits.sum(1), 1)
    qc = pr['query_classes']; per = {c: np.where(ql == c)[0] for c in qc}
    rng = np.random.default_rng(42); b1, bp = [], []
    for _ in range(boot):
        pick = np.concatenate([per[c] for c in rng.choice(qc, len(qc))]); b1.append(r1[pick].mean()); bp.append(pa[pick].mean())
    conf = defaultdict(int)
    for t, p in zip(ql, top1):
        if t != p: conf[f'{t} -> {p}'] += 1
    return dict(recall_at_1=float(r1.mean()), recall_at_1_ci95=[float(np.percentile(b1, 2.5)), float(np.percentile(b1, 97.5))],
        recall_at_5=float(hits[:, :5].any(1).mean()), prototype_accuracy=float(pa.mean()),
        prototype_accuracy_ci95=[float(np.percentile(bp, 2.5)), float(np.percentile(bp, 97.5))],
        mAP=float(ap.mean()), errors_at_1=int((~r1).sum()), queries=int(len(q)), support=int(len(s)), gallery_classes=len(classes),
        per_class_recall_at_1={c: float(r1[per[c]].mean()) for c in qc},
        top_confusions=dict(sorted(conf.items(), key=lambda kv: -kv[1])[:15]),
        errors=[dict(query=int(q[i]), top1=int(s[order[i, 0]]), true=str(ql[i]), pred=str(top1[i]), score=float(sc[i, order[i, 0]])) for i in np.where(~r1)[0]])

def evaluate():
    idx = json.loads((OUT/'index.json').read_text()); split = json.loads((ROOT/'splits/checkpoint53_13.json').read_text())
    P = make_protocols(idx['paths'], idx['labels'], split)
    D.save_json(OUT/'protocols.json', {k: dict(support=[idx['paths'][i] for i in v['support']], query=[idx['paths'][i] for i in v['query']]) for k, v in P.items()})
    rows = []
    for e in sorted(OUT.glob('emb_*.npy')):
        tag = e.stem[4:]; z = np.load(e); res = {}
        for name, pr in P.items():
            res[name] = metrics(z, idx['labels'], pr)
            r = res[name]; rows.append(dict(run=tag, protocol=name, R1=r['recall_at_1'], R1_lo=r['recall_at_1_ci95'][0], R1_hi=r['recall_at_1_ci95'][1],
                R5=r['recall_at_5'], proto=r['prototype_accuracy'], mAP=r['mAP'], errors=r['errors_at_1'], queries=r['queries'], gallery_classes=r['gallery_classes']))
        D.save_json(OUT/f'metrics_{tag}.json', res)
    import csv
    with (OUT/'summary_v2.csv').open('w') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    # Duplicate-candidate audit with the teacher: cosine between class means.
    zt = np.load(OUT/'emb_teacher.npy'); lab = np.asarray(idx['labels']); cls = sorted(set(lab))
    mu = F.normalize(torch.stack([torch.from_numpy(zt[lab == c]).mean(0) for c in cls]), dim=-1); S = (mu @ mu.T).numpy(); np.fill_diagonal(S, -1)
    pairs = sorted({tuple(sorted((cls[i], cls[j]))): float(S[i, j]) for i in range(len(cls)) for j in range(len(cls)) if S[i, j] > 0.6}.items(), key=lambda kv: -kv[1])
    D.save_json(OUT/'class_similarity_top.json', [dict(a=a, b=b, cos=c) for (a, b), c in pairs[:40]])
    print('EVAL done', len(rows), 'rows', flush=True)

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('stage', choices=['embed', 'evaluate']); ap.add_argument('--tag'); ap.add_argument('--batch', type=int, default=32); a = ap.parse_args()
    torch.set_num_threads(8)
    embed(a.tag, a.batch) if a.stage == 'embed' else evaluate()
