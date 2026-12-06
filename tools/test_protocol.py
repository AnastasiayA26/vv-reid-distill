import sys,types,collections,tempfile
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import distill as d
import pandas as pd
import torch
r=d.ROOT
labels=['a']*7+['b']*7+['c']*7
fake=types.SimpleNamespace(df=pd.DataFrame({'sku_id':labels,'path':[f'/class/{i}.png' for i in range(21)]}))
z=torch.eye(3).repeat_interleave(7,0)
metrics=d.retrieval(z,fake,['a','b','c'])
assert metrics['recall_at_1']==metrics['recall_at_5']==metrics['prototype_accuracy']==metrics['mAP']==1
s,q,_=d.support_query_indices(fake,['a','b','c'],support_images=5,seed=42)
assert len(s)==15 and len(q)==6 and not set(s)&set(q)
# Serialization matches the weights_only=True resume path.
m=torch.nn.Linear(3,2);o=torch.optim.AdamW(m.parameters());x=torch.ones(2,3)
m(x).sum().backward();o.step();path=r/'cache/protocol_test.pt'
d.atomic_save({'model':m.state_dict(),'optimizer':o.state_dict(),'epoch':0},path)
c=torch.load(path,weights_only=True,map_location='cpu');n=torch.nn.Linear(3,2);n.load_state_dict(c['model'])
assert torch.equal(m(x),n(x));oo=torch.optim.AdamW(n.parameters());oo.load_state_dict(c['optimizer']);path.unlink()
# Regression: summary must accept runs that already contain a `run` key.
probe=r/'results/test_protocol_summary.json';d.save_json(probe,{'run':'test_protocol','recall_at_1':1.})
d.summary();probe.unlink();d.summary()
print('PASS: exact retrieval/prototype/mAP, deterministic disjoint split, optimizer checkpoint roundtrip, summary')
