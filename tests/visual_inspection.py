import io,json,os,pathlib,sys
from unittest.mock import patch
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]))
from PIL import Image
from fastapi.testclient import TestClient
import app,recommendation as rec
from visual_damage import inspect
client=TestClient(app.app)
sample={'surfaces':[{'view':'front','status':'damage visible','observation':'Upper corner is dented.','findings':[{'part':'upper corner','evidence':'Corner folded inward, rest of face looks flat.','severity':'slight','box':[25,50,300,230]}]}],'decision':'conditional reuse','reason':'Remaining panels look suitable for holding light items after inspection.','method':'Drawer divider','steps':['Inspect for contamination and loose edges.','Place upright between light stationery.'],'precaution':'Use for clean dry items only.'}
def mock(req,timeout):
    parts=json.loads(req.data)['contents'][0]['parts']
    if len(parts)>1:
        assert parts[1]['text']=='Photo view: front' and parts[2]['inlineData']['mimeType']=='image/jpeg'
        reply=sample
    else:
        context=json.loads(parts[0]['text'])
        assert context['analysis']['inspection']['surfaces'][0]['findings'][0]['part']=='upper corner'
        assert context['analysis']['inspection']['method']=='Drawer divider'
        reply={'reply':'The upper corner is dented.'}
    return io.BytesIO(json.dumps({'candidates':[{'finishReason':'STOP','content':{'parts':[{'text':json.dumps(reply)}]}}]}).encode())
im=Image.new('RGB',(80,80));buf=io.BytesIO();im.save(buf,format='PNG')
with patch.dict(os.environ,{'GEMINI_API_KEY':'example'}),patch.object(rec,'urlopen',side_effect=mock),patch.object(app,'screen',return_value={'flagged':False}),patch.object(app,'ROOT',pathlib.Path('/does-not-exist')):
    r=client.post('/api/analyze',files={'files':('f.png',buf.getvalue(),'image/png')},data={'views':'["front"]','manual_category':'cardboard','inspect_photos':'true'});r.raise_for_status()
    c=r.json()['condition'];assert c['overall']=='slight' and c['inspection']['steps']==sample['steps']
    summary={'category':'cardboard','closest':'cardboard','score':None,'condition':c['overall'],'restricted':False,'hazard_alert':False,'inspection':c['inspection']}
    r=client.post('/api/chat',json={'message':'Which part is damaged?','analysis':summary});r.raise_for_status();assert 'upper corner' in r.json()['reply']
    blocked=inspect('batteries',{'front':im},{},'')['inspection']
    assert blocked['decision']=='avoid reuse' and not blocked['steps'] and not blocked['method']
print('PASS image request, per-part report, conditional method, hazard override, and grounded follow-up (mock Gemini)')
