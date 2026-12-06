"""Error analysis + report for eval_v2 (and bench if present). Static PNG charts, light surface, palette validated (blue/orange/aqua)."""
import json, sys, re
from pathlib import Path
from collections import defaultdict
import numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from PIL import Image, ImageDraw, ImageFont
FONT = ImageFont.truetype(str(Path(matplotlib.get_data_path()) / "fonts/ttf/DejaVuSans.ttf"), 11)
ROOT = Path(__file__).resolve().parents[1]; EV = ROOT/'results/eval_v2'; OUT = ROOT/'results/analysis'; OUT.mkdir(parents=True, exist_ok=True)
SURF, INK, INK2, GRID = '#fcfcfb', '#0b0b0b', '#52514e', '#e4e3df'
C = {'teacher': '#2a78d6', 'repvit': '#eb6834', 'resnet': '#1baf7a'}
plt.rcParams.update({'figure.facecolor': SURF, 'axes.facecolor': SURF, 'axes.edgecolor': GRID, 'axes.labelcolor': INK2, 'xtick.color': INK2, 'ytick.color': INK2,
    'text.color': INK, 'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': .8, 'axes.spines.top': False, 'axes.spines.right': False, 'font.size': 10})
PROTS = ['held13_random5', 'held54_video5', 'open107_video5', 'open107_video1']
PNAME = {'held13_random5': '13 кл., случайные 5 эталонов (старый протокол)', 'held13_video5': '13 кл., эталоны из другого видео',
    'held54_random5': '54 кл., случайные 5', 'held54_video5': '54 кл., эталоны из другого видео', 'held54_video1': '54 кл., 1 эталон',
    'open107_video5': 'галерея 107 кл., 5 эталонов из другого видео', 'open107_video1': 'галерея 107 кл., 1 эталон'}
PAIRS = [('barilla_penne', 'barilla_phalaphele'), ('tender_peas_can', 'young_peas'), ('bonduelle_peas', 'young_peas'), ('bonduelle_pickles', 'six_sotok_pickles'),
    ('monini_anchovy', 'monini_olives'), ('lemon_juice', 'lime_juice'), ('olive_oil_extra_virgin_hispania', 'olive_oil_raf_extra_virgin_hispania'),
    ('delicados_salsa', 'salsa'), ('heinz_bbq_sauce', 'heinz_teriyaki'), ('pasta', 'sugar_corn_sticks')]

def arch(run): return 'teacher' if run == 'teacher' else 'repvit' if 'repvit' in run else 'resnet'
def kd(run): m = re.search(r'kd(\d+)', run); return int(m.group(1)) if m else None
def label(run):
    if run == 'teacher': return 'C-RADIOv4-H (учитель)'
    v = ' v2' if run.startswith('v2_') else ' v1'
    return ('RepViT-M1.1' if 'repvit' in run else 'ResNet-50') + f' λ={kd(run)}' + v

def load():
    M = {p.stem[8:]: json.loads(p.read_text()) for p in sorted(EV.glob('metrics_*.json'))}
    order = ['teacher'] + sorted([r for r in M if r != 'teacher'], key=lambda r: (r.startswith('v2_'), 'resnet' in r, kd(r)))
    return {r: M[r] for r in order}

def bench():
    p = ROOT/'results/bench/bench.json'
    if not p.exists(): return None
    b = json.loads(p.read_text()); rows = b['rows'] if isinstance(b, dict) else b
    return {r['model']: r for r in rows}, (b if isinstance(b, dict) else {})

def bench_for(run, B):
    if B is None: return None
    key = 'teacher_radio_h_384' if run == 'teacher' else 'repvit_m1_1_224_reparam' if 'repvit' in run else 'resnet50_224'
    return B[0].get(key)

def table(M, B):
    L = ['| Модель | ' + ' | '.join(PNAME[p] for p in PROTS) + ' | Параметры | GPU fp16 b1, мс | GPU fp16 b32, мс/шт | CPU b1, мс |', '|' + '---|'*(len(PROTS)+5)]
    for r, m in M.items():
        cells = []
        for p in PROTS:
            x = m[p]; cells.append(f"{x['recall_at_1']:.3f} [{x['recall_at_1_ci95'][0]:.2f}–{x['recall_at_1_ci95'][1]:.2f}]")
        b = bench_for(r, B)
        if b: extra = [f"{b['params']/1e6:.1f}M", f"{b['gpu']['fp16_b1']['median_ms']:.2f}", f"{b['gpu']['fp16_b32']['per_image_ms']:.3f}", f"{b['cpu']['fp32_b1']['median_ms']:.0f}"]
        else: extra = ['—']*4
        L.append(f'| {label(r)} | ' + ' | '.join(cells) + ' | ' + ' | '.join(extra) + ' |')
    return '\n'.join(L)

def detail_table(M):
    L = ['| Модель | Протокол | Recall@1 | Recall@5 | Prototype acc | mAP | Ошибок / запросов |', '|---|---|---|---|---|---|---|']
    for r, m in M.items():
        for p in ['held54_video5', 'open107_video5', 'open107_video1']:
            x = m[p]; L.append(f"| {label(r)} | {PNAME[p]} | {x['recall_at_1']:.3f} | {x['recall_at_5']:.3f} | {x['prototype_accuracy']:.3f} | {x['mAP']:.3f} | {x['errors_at_1']} / {x['queries']} |")
    return '\n'.join(L)

def pairs_table(M, prot='open107_video5'):
    L = ['| Пара (A ↔ B) | ' + ' | '.join(label(r) for r in M) + ' |', '|---|' + '---|'*len(M)]
    for a, b in PAIRS:
        row = []
        for r, m in M.items():
            c = m[prot]['errors']; ab = sum(e['true'] == a and e['pred'] == b for e in c); ba = sum(e['true'] == b and e['pred'] == a for e in c); row.append(f'{ab} / {ba}')
        L.append(f'| {a} ↔ {b} | ' + ' | '.join(row) + ' |')
    return '\n'.join(L)

def thumb(path, size=170, text=None, ok=True):
    im = Image.open(path).convert('RGBA'); bg = Image.new('RGBA', im.size, (40, 40, 40, 255)); bg.alpha_composite(im); im = bg.convert('RGB')
    im.thumbnail((size, size)); canvas = Image.new('RGB', (size, size+28), (252, 252, 251)); canvas.paste(im, ((size-im.width)//2, (size-im.height)//2))
    d = ImageDraw.Draw(canvas)
    if text: d.text((3, size+4), text[:30], font=FONT, fill=(11, 11, 11) if ok else (180, 40, 40))
    return canvas

def error_grid(run, m, idx, prot='open107_video5', n=24):
    errs = sorted(m[prot]['errors'], key=lambda e: -e['score'])[:n]
    if not errs: return None
    paths, labels = idx['paths'], np.asarray(idx['labels'])
    sup = json.loads((EV/'protocols.json').read_text())[prot]['support']; sup_by = defaultdict(list)
    for p in sup: sup_by[Path(p).parent.name].append(p)
    rows = [[thumb(paths[e['query']], text='запрос: '+e['true']), thumb(paths[e['top1']], text=f"ответ: {e['pred']} ({e['score']:.2f})", ok=False), thumb(sup_by[e['true']][0], text='эталон верного класса')] for e in errs]
    w, h = rows[0][0].size; cols = 2; G = Image.new('RGB', (cols*3*w + (cols-1)*20, ((len(rows)+cols-1)//cols)*h), (252, 252, 251))
    for k, trip in enumerate(rows):
        x0 = (k % cols)*(3*w+20); y0 = (k//cols)*h
        for j, t in enumerate(trip): G.paste(t, (x0+j*w, y0))
    f = OUT/f'errors_{run}.png'; G.save(f); return f

def margin_hist(M, idx, runs, prot='open107_video5'):
    pr = json.loads((EV/'protocols.json').read_text())[prot]; pos = {p: i for i, p in enumerate(idx['paths'])}
    s = np.array([pos[p] for p in pr['support']]); q = np.array([pos[p] for p in pr['query']]); lab = np.asarray(idx['labels'])
    fig, axes = plt.subplots(1, len(runs), figsize=(4*len(runs), 3.2), sharey=True)
    for ax, r in zip(np.atleast_1d(axes), runs):
        z = np.load(EV/f'emb_{r}.npy'); S = z[q] @ z[s].T; same = lab[s][None, :] == lab[q][:, None]
        best_pos = np.where(same, S, -2).max(1); best_neg = np.where(~same, S, -2).max(1)
        bins = np.linspace(-.2, 1, 49)
        ax.hist(best_pos, bins, color=C['teacher'], alpha=.85, label='ближайший эталон своего класса')
        ax.hist(best_neg, bins, color=C['repvit'], alpha=.75, label='ближайший эталон чужого класса')
        ax.set_title(label(r), fontsize=10, color=INK); ax.set_xlabel('косинус')
    np.atleast_1d(axes)[0].set_ylabel('запросов'); np.atleast_1d(axes)[0].legend(frameon=False, fontsize=8, loc='upper left')
    fig.suptitle('Запас по сходству: своё vs самое похожее чужое (галерея 107 кл.)', fontsize=11, color=INK); fig.tight_layout(); f = OUT/'margin_hist.png'; fig.savefig(f, dpi=150); plt.close(fig); return f

def tradeoff(M, B, prot='open107_video5'):
    if B is None: return []
    from matplotlib.ticker import FixedLocator, FixedFormatter, NullLocator
    short = lambda r: 'учитель RADIO-H' if r == 'teacher' else ('RepViT' if 'repvit' in r else 'ResNet-50') + f' λ={kd(r)}'
    files = []
    for key, xlabel, fname, ticks in [('gpu', 'задержка на GPU RTX 4090, fp16, batch 1, мс (лог. шкала)', 'tradeoff_gpu.png', [1, 2, 3, 5, 10, 20, 30]),
                                       ('cpu', 'задержка на CPU, 8 потоков, batch 1, мс (лог. шкала)', 'tradeoff_cpu.png', [5, 10, 20, 50, 100, 200, 500, 1000, 2000])]:
        fig, ax = plt.subplots(figsize=(7.5, 4.4))
        for a in ['teacher', 'repvit', 'resnet']:
            pts = []
            for r, m in M.items():
                b = bench_for(r, B)
                if arch(r) != a or not b: continue
                x = b['gpu']['fp16_b1']['median_ms'] if key == 'gpu' else b['cpu']['fp32_b1']['median_ms']; y = m[prot]['recall_at_1']; lo, hi = m[prot]['recall_at_1_ci95']
                ax.errorbar(x, y, yerr=[[y-lo], [hi-y]], fmt='o', ms=8, color=C[a], ecolor=C[a], elinewidth=1.2, alpha=1, capsize=0, mec=SURF, mew=1.5, zorder=3)
                pts.append((y, x, r))
            pts.sort(reverse=True); placed = []
            for y, x, r in pts:
                ly = y
                for py in placed:
                    if abs(ly - py) < 0.008: ly = py - 0.008
                placed.append(ly)
                left = a == 'repvit'
                ax.annotate(short(r) + f'  {y:.3f}', xy=(x, y), xytext=(x/1.08 if left else x*1.08, ly), textcoords='data', fontsize=8.5, color=INK2, va='center', ha='right' if left else 'left',
                            arrowprops=dict(arrowstyle='-', color=GRID, lw=.8) if abs(ly-y) > 1e-9 else None)
        ax.set_xscale('log'); ax.xaxis.set_major_locator(FixedLocator(ticks)); ax.xaxis.set_major_formatter(FixedFormatter([str(t) for t in ticks])); ax.xaxis.set_minor_locator(NullLocator())
        xs = [bench_for(r, B)['gpu']['fp16_b1']['median_ms'] if key == 'gpu' else bench_for(r, B)['cpu']['fp32_b1']['median_ms'] for r in M if bench_for(r, B)]
        ax.set_xlim(min(xs)/4.0, max(xs)*2.4)
        ax.set_xlabel(xlabel); ax.set_ylabel('Recall@1, галерея 107 кл.')
        ax.set_title('Качество против скорости (доученные студенты; усы — 95% ДИ)', fontsize=11, color=INK)
        fig.tight_layout(); f = OUT/fname; fig.savefig(f, dpi=150); plt.close(fig); files.append(f)
    return files

def main():
    M = load(); idx = json.loads((EV/'index.json').read_text()); B = bench()
    V2 = {r: m for r, m in M.items() if r == 'teacher' or r.startswith('v2_')}
    students = [r for r in V2 if r != 'teacher']
    best = max(students, key=lambda r: V2[r]['open107_video5']['recall_at_1'])
    worst_rep = 'v2_repvit_m1_1_kd0'
    grids = [error_grid(r, M[r], idx) for r in ['teacher', best, 'v2_repvit_m1_1_kd1']]
    mh = margin_hist(M, idx, ['teacher', 'v2_repvit_m1_1_kd0', 'v2_repvit_m1_1_kd1', 'v2_resnet50_kd0']); tr = tradeoff(V2, B)
    sim = json.loads((EV/'class_similarity_top.json').read_text())[:12]
    conf = {r: M[r]['open107_video5']['top_confusions'] for r in ['teacher', best, 'v2_repvit_m1_1_kd1']}
    D = dict(main_table=table(M, B), detail_table=detail_table(M), pairs_table=pairs_table(V2), best=best, worst_repvit=worst_rep,
        grids=[str(g) for g in grids if g], margin=str(mh), tradeoff=[str(t) for t in tr], similar_classes=sim, top_confusions=conf,
        bench_meta=(B[1] if B else None))
    (OUT/'analysis.json').write_text(json.dumps(D, ensure_ascii=False, indent=2)); print('ANALYSIS ok best', best, flush=True)

if __name__ == '__main__': main()
