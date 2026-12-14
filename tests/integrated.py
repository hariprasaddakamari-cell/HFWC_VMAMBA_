"""Validate the supplied dataset, checkpoint labels and upload API offline."""
from pathlib import Path
import csv, os, sys, json
from collections import Counter
root = Path(__file__).resolve().parents[1]
os.chdir(root)
sys.path.insert(0, str(root))
os.environ.pop('GEMINI_API_KEY', None)
import torch
from fastapi.testclient import TestClient
from app import app
torch.set_num_threads(2)
s = json.loads(Path('weights/split.json').read_text())
classes = s['classes']
assert len(classes) == 14
paths = set()
for part, rows in s['splits'].items():
    assert Counter(r['label'] for r in rows) == {c:((206 if part=='train' else 43) if c=='hazardous' else (350 if part=='train' else 75)) for c in classes}
    for r in rows:
        p = Path(r['path'])
        assert p.exists() and p.parent.name == r['label'] and p not in paths
        paths.add(p)
with open('dataset/sources.csv') as f:
    assert paths == {Path('dataset/raw') / r['file'] for r in csv.DictReader(f)}
print('PASS 6792 paths match source records and disjoint splits')
client = TestClient(app)
for c in classes:
    p = Path(next(r['path'] for r in s['splits']['test'] if r['label']==c))
    res = client.post('/api/analyze',files={'files':(p.name,p.read_bytes(),'image/jpeg')},data={'views':'["front"]','model':'all'})
    assert res.status_code == 200, res.text
    pred=res.json()['prediction']
    assert set(pred['models_used']) == {'hfwc','vmamba','hybrid'}
    for model in pred['model_scores'].values():
        assert model['classes']==classes and len(model['class_scores'])==14
print('PASS upload of one test photo per class across three checkpoints with matching class lists')
