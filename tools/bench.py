"""Latency / memory / size benchmark: teacher RADIO-H+head vs students. Records external GPU load for every measurement."""
import json, subprocess, sys, time, copy
from pathlib import Path
import numpy as np, torch
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT/'tools'))
import distill as D
OUT = ROOT/'results/bench'; OUT.mkdir(parents=True, exist_ok=True)

def gpu_util():
    q = subprocess.check_output(['nvidia-smi', '-i', str(torch.cuda.get_device_properties(0).uuid), '--query-gpu=utilization.gpu,memory.used', '--format=csv,noheader,nounits'], text=True)
    u, mem = [int(x) for x in q.strip().split(',')]; return u, mem

def models():
    c = D.checkpoint(); yield 'teacher_radio_h_384', D.teacher(c), 384
    for tag in ['repvit_m1_1_kd0', 'resnet50_kd0']:
        ck = torch.load(ROOT/'runs'/tag/'inference.pt', map_location='cpu', weights_only=True)
        m = D.Student(ck['config']['model'], pretrained=False); m.load_state_dict(ck['model']); m.eval()
        name = ck['config']['model']; yield f'{name}_224', m, 224
        if 'repvit' in name:
            from timm.utils.model import reparameterize_model
            r = copy.deepcopy(m); bb = r.encoder.backbone; bb.stem = reparameterize_model(bb.stem); bb.stages = reparameterize_model(bb.stages); yield f'{name}_224_reparam', r, 224

def timeit(fn, warm, iters, cuda=True):
    for _ in range(warm): fn()
    if cuda: torch.cuda.synchronize()
    t = []
    for _ in range(iters):
        s = time.perf_counter(); fn()
        if cuda: torch.cuda.synchronize()
        t.append((time.perf_counter()-s)*1000)
    return float(np.median(t)), float(np.percentile(t, 95))

def main():
    res = []
    for name, m, size in models():
        params = sum(p.numel() for p in m.parameters())
        row = dict(model=name, input=size, params=params, fp32_MB=params*4/2**20, fp16_MB=params*2/2**20, gpu={}, cpu={})
        with torch.inference_mode():
            for prec in ['fp32', 'fp16']:
                g = copy.deepcopy(m).cuda(); teach = 'teacher' in name
                if prec == 'fp16' and not teach: g = g.half()
                if 'teacher' not in name: g = g.to(memory_format=torch.channels_last)
                for bs in [1, 8, 32]:
                    x = torch.rand(bs, 3, size, size, device='cuda', dtype=torch.float16 if prec == 'fp16' and not teach else torch.float32)
                    if 'teacher' not in name: x = x.to(memory_format=torch.channels_last)
                    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(); base = torch.cuda.memory_allocated()
                    def call(g=g, x=x, ac=(teach and prec == 'fp16')):
                        if ac:
                            with torch.autocast('cuda', dtype=torch.float16): return g(x)
                        return g(x)
                    reps = []
                    for r in range(3):
                        u0, _ = gpu_util(); med, p95 = timeit(call, 20, 100 if bs < 32 or 'teacher' not in name else 30); u1, _ = gpu_util()
                        reps.append(dict(median_ms=med, p95_ms=p95, ext_util_before=u0, ext_util_after=u1))
                    best = min(reps, key=lambda d: d['median_ms'])
                    row['gpu'][f'{prec}_b{bs}'] = dict(**best, per_image_ms=best['median_ms']/bs, imgs_per_s=1000*bs/best['median_ms'],
                        peak_alloc_MB=torch.cuda.max_memory_allocated()/2**20, weights_MB=base/2**20, all_reps=reps)
                    print(name, prec, bs, row['gpu'][f'{prec}_b{bs}']['median_ms'], flush=True)
                del g; torch.cuda.empty_cache()
            torch.set_num_threads(8); c = copy.deepcopy(m).float()
            for bs in [1, 8]:
                x = torch.rand(bs, 3, size, size)
                med, p95 = timeit(lambda: c(x), 3, 10 if 'teacher' in name else 30, cuda=False)
                row['cpu'][f'fp32_b{bs}'] = dict(median_ms=med, p95_ms=p95, per_image_ms=med/bs, threads=8)
                print(name, 'cpu', bs, med, flush=True)
        res.append(row); D.save_json(OUT/'bench.json', res)
    D.save_json(OUT/'bench.json', dict(rows=res, gpu=torch.cuda.get_device_name(0), torch=torch.__version__,
        note='Teacher fp16 = torch.autocast (RADIO wrapper itself runs BF16 internally); students fp16 = model.half(), channels_last; RepViT reparameterized variant also reported. GPU timing = best of 3 repeats of median over 100 iters; ext_util = GPU utilization reported by nvidia-smi around the measurement (includes our own load). CPU: 8 threads on shared 32-core server.'))

if __name__ == '__main__': main()
