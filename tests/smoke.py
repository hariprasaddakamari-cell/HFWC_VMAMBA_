import sys, tempfile, pathlib, io
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]))
import torch
from PIL import Image
from models.networks import build_model,SelectiveScan2D
from predict import load_model,predict_views
from recommendation import conservative,validate
from fastapi.testclient import TestClient
import app as app_module
from app import app
import os
os.environ.pop("GEMINI_API_KEY",None);os.environ.pop("GEMINI_MODEL",None)

torch.set_num_threads(2);torch.manual_seed(42)
# Synthetic tensors only. Never presented as training on a waste dataset.
u=torch.rand(2,17,3);a=torch.rand_like(u);state=torch.zeros_like(u[:,0]);expected=[]
for i in range(u.shape[1]):state=a[:,i]*state+u[:,i];expected.append(state)
assert torch.allclose(SelectiveScan2D.scan(u,a),torch.stack(expected,1),atol=1e-6)
print('PASS associative scan against serial recurrence')
for name in ['hfwc','vmamba','hybrid']:
    m=build_model(name,14);opt=torch.optim.AdamW(m.parameters());x=torch.rand(2,3,64,64);y=m(x);assert y.shape==(2,14);loss=torch.nn.functional.cross_entropy(y,torch.tensor([0,13]));loss.backward();opt.step()
    with tempfile.TemporaryDirectory() as t:
        p=pathlib.Path(t)/'test.pt';torch.save({'model':name,'classes':[str(i) for i in range(14)],'size':64,'width':16,'official':False,'state':m.state_dict()},p);m2,ck=load_model(p);r=predict_views(m2,ck,[Image.new('RGB',(32,32)),Image.new('RGB',(32,32))],['front','back']);assert len(r['per_view'])==2;assert len(r['class_scores'])==14;assert abs(sum(z['score'] for z in r['class_scores'])-1)<1e-5;assert r['per_view'][0]['view']=='front';assert len(r['per_view'][0]['class_scores'])==14
    print(f'PASS {name}: 14 outputs, backward, optimizer, reload, 2-view inference; parameters={sum(p.numel() for p in m.parameters()):,}')
assert conservative('plastic',['front'])['overall']=='unknown'
d=validate({'views':{'front':{'severity':'moderate','observations':'dent'}},'hazard':False,'reuse_potential':'high','recommendations':[]},'battery',['front'],[]);assert d['hazard'] and d['recommendations'][0]['type']=='disposal/recycling'
print('PASS recommendation fallback and battery restriction')
client=TestClient(app);assert client.get('/').status_code==200;assert client.get('/api/status').status_code==200
temp=tempfile.TemporaryDirectory();app_module.ROOT=pathlib.Path(temp.name);(app_module.ROOT/'weights').mkdir()
b=io.BytesIO();Image.new('RGB',(32,32)).save(b,format='PNG');payload={'files':('test.png',b.getvalue(),'image/png')}
r=client.post('/api/analyze',files=payload,data={'views':'["front"]','manual_category':'cardboard'});assert r.status_code==200,r.text;assert r.json()['prediction']['confidence'] is None;assert r.json()['condition']['overall']=='unknown';print('PASS frontend route and no-checkpoint analyze API')
# Exercise all-model comparison with random synthetic checkpoints (not waste training).
classes=[f'class_{i}' for i in range(14)]
for name in ['hfwc','vmamba','hybrid']:
    model=build_model(name,14,width=8);torch.save({'model':name,'classes':classes,'size':32,'width':8,'official':False,'state':model.state_dict()},app_module.ROOT/'weights'/f'{name}.pt')
r=client.post('/api/analyze',files={'files':('test.png',b.getvalue(),'image/png')},data={'views':'["front"]','model':'all'});assert r.status_code==200,r.text;pred=r.json()['prediction'];assert len(pred['model_scores'])==3 and len(pred['class_scores'])==14;assert abs(sum(z['score'] for z in pred['class_scores'])-1)<1e-5;print('PASS all-model independent scores and resultant category score')
# Exercise per-category held-out metrics API with a deterministic synthetic confusion matrix.
cm=[[0]*14 for _ in range(14)]
for i in range(14):cm[i][i]=2
(app_module.ROOT/'weights'/'hybrid_metrics.json').write_text(__import__('json').dumps({'classes':classes,'confusion_matrix':cm}))
m=client.get('/api/metrics').json()['models']['hybrid'];assert len(m['categories'])==14 and abs(m['resultant_score']-1)<1e-9 and abs(m['macro_average']['f1']-1)<1e-9;print('PASS per-category precision/recall/F1 and macro/resultant metrics API')
temp.cleanup()

# Partial coverage, missing models, class order, and unsupported test classes.
from recommendation import attach_damage_scores
r=attach_damage_scores({'views':{'front':{'severity':'moderate'},'back':{'severity':'intact'}},'reuse_potential':'high'},['front','back'])
assert r['damage_average']==25 and r['damage_resultant']==50 and r['assessed_views']==2
assert r['surface_scores']['top']['score'] is None and r['reuse_potential']=='conditional'
r=attach_damage_scores(conservative('plastic',['front']),['front']);assert r['damage_average'] is None and r['damage_resultant'] is None
print('PASS partial-view damage scores exclude missing and unknown surfaces')
with tempfile.TemporaryDirectory() as t:
    app_module.ROOT=pathlib.Path(t);(app_module.ROOT/'weights').mkdir()
    model=build_model('hfwc',14,width=8);torch.save({'model':'hfwc','classes':classes,'size':32,'width':8,'official':False,'state':model.state_dict()},app_module.ROOT/'weights'/'hfwc.pt')
    for n in range(1,7):
        v=list(app_module.VIEWS)[:n];response=client.post('/api/analyze',files=[('files',('test.png',b.getvalue(),'image/png')) for _ in v],data={'views':__import__('json').dumps(v),'model':'all'});assert response.status_code==200,response.text
        d=response.json();assert d['coverage']==n and len(d['missing_views'])==6-n and d['prediction']['models_used']==['hfwc'] and d['prediction']['model_status']['vmamba']=='checkpoint missing'
        assert len(d['prediction']['model_scores']['hfwc']['per_view'])==n and d['condition']['damage_average'] is None
        assert abs(sum(x['score'] for x in d['prediction']['class_scores'])-1)<1e-5
    assert len(client.get('/api/metrics').json()['available'])==0
print('PASS 1–6-view API with only one available checkpoint and no vision key')
def fake(classes, scores):return {'classes':classes,'class_scores':[{'category':c,'score':s} for c,s in zip(classes,scores)]}
r,used=app_module._combine_model_scores({'hfwc':fake(['a','b'],[.8,.2]),'vmamba':fake(['b','a'],[.4,.6]),'hybrid':fake(['a','b'],[.7,.3])});assert len(used)==3 and abs(r['confidence']-.7)<1e-9
r,used=app_module._combine_model_scores({'hfwc':fake(['a','b'],[.8,.2]),'hybrid':fake(['c','d'],[.7,.3])});assert list(used)==['hybrid'] and r['category']=='c'
m=app_module._category_metrics(['a','b'],[[2,0],[0,0]]);assert m['categories'][1]['recall'] is None and m['macro_average']['f1']==1 and m['categories_evaluated']==1
print('PASS class alignment, incompatible taxonomy exclusion, unsupported category metrics')
