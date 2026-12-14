import json,torch,os
from predict import load_model
from data import Images
from torch.utils.data import DataLoader
from fastapi.testclient import TestClient
from app import app
from pathlib import Path
os.environ.pop('GEMINI_API_KEY',None)
torch.set_num_threads(4)
rows=[(r['path'],int(r['label']=='hazardous')) for r in json.load(open('weights/split.json'))['splits']['test']]
net=torch.jit.load('weights/hazard_screen.ts').eval()
models=[load_model('weights/'+name+'.pt')[0] for name in ('hfwc','vmamba','hybrid')]
with torch.inference_mode():
 scores=torch.cat([net(x) for x,y in DataLoader(Images(rows,192),48)])
 preds=torch.cat([sum(m(x).softmax(1) for m in models).argmax(1) for x,y in DataLoader(Images(rows,48),64)])
y=torch.tensor([bool(t) for p,t in rows])
flag=scores>=net.cutoff
from matcher import classify
b=torch.load('weights/matcher.pt',weights_only=True)
with torch.no_grad():
 xs=torch.cat([torch.nn.functional.normalize(net.features(x)) for x,y in DataLoader(Images(rows,192),48)])
 raw=torch.cat([sum(m(x).softmax(1) for m in models)/3 for x,y in DataLoader(Images(rows,48),64)])
 winner=classify(xs,raw,b)[0].argmax(1)
for name,mask in [('Average',preds==7),('Screen',flag),('Combined',flag|(preds==7)|(winner==7))]:
 print(name,int((mask&y).sum()),'of 43 hazardous,',int((mask&~y).sum()),'of 975 others flagged',flush=True)
client=TestClient(app)
paths=[Path(rows[int(i)][0]) for i in [scores.argmin(),scores.argmax()]]
r=client.post('/api/analyze',files=[('files',(p.name,p.read_bytes(),'image/jpeg')) for p in paths],data={'views':'["front","back"]','model':'all'})
d=r.json();h=d['prediction']['hazard_screen']
assert h['flagged'] and h['view']=='back' and d['condition']['hazard'] and h['scores']['front']<h['threshold']
print('PASS two-view alert and restricted recommendations')
