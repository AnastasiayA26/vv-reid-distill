import sys, json, copy, torch
from pathlib import Path
ROOT = Path.cwd(); sys.path.insert(0, str(ROOT/'tools')); import distill as D
name = sys.argv[1]; res = {}
if name == 'teacher':
    m = D.teacher(D.checkpoint()); size = 384
else:
    ck = torch.load(ROOT/'runs/v2_repvit_m1_1_kd1/inference.pt' if 'repvit' in name else ROOT/'runs/v2_resnet50_kd0/inference.pt', map_location='cpu', weights_only=True)
    m = D.Student(ck['config']['model'], pretrained=False); m.load_state_dict(ck['model']); m.eval(); size = 224
    if name == 'repvit_reparam':
        from timm.utils.model import reparameterize_model
        bb = m.encoder.backbone; bb.stem = reparameterize_model(bb.stem); bb.stages = reparameterize_model(bb.stages)
torch.cuda.reset_peak_memory_stats(); m = m.cuda()
if name != 'teacher': m = m.half()
w = torch.cuda.memory_allocated()
with torch.inference_mode():
    for bs in [1, 32]:
        torch.cuda.reset_peak_memory_stats()
        x = torch.rand(bs, 3, size, size, device='cuda', dtype=torch.float32 if name == 'teacher' else torch.float16)
        if name == 'teacher':
            with torch.autocast('cuda', dtype=torch.float16): m(x)
        else: m(x)
        torch.cuda.synchronize(); res[f'b{bs}_peak_MB'] = torch.cuda.max_memory_allocated()/2**20
res['weights_on_gpu_MB'] = w/2**20; res['precision'] = 'teacher: fp32 weights + autocast; students: fp16 weights'
print(json.dumps({name: res}))
