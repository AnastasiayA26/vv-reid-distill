import os,sys,json,time,traceback
from pathlib import Path
r=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(r/'tools'))
import distill
for name in ['repvit_m1_1','resnet50']:
 print('Checking pretrained student',name,flush=True)
 m=distill.Student(name,pretrained=True)
 del m
print('Checking full teacher on CPU',flush=True)
m=distill.teacher(distill.checkpoint())
print('Full teacher checkpoint loaded successfully',flush=True)
distill.save_json(r/'results/assets_ready.json',{'ready':True,'teacher_parameters':sum(p.numel() for p in m.parameters()),'timestamp':time.time()})
