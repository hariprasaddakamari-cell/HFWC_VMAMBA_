"""Offline test of the text-only provider boundary and independent damage scores."""
import io, json, os, pathlib, sys, tempfile
from unittest.mock import patch
from urllib.error import HTTPError
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]))
from PIL import Image
from fastapi.testclient import TestClient
import app, recommendation as rec

sample = {'recommendations':[{'title':'Non-food planter','type':'reuse','cost':'INR 10','time':'15 minutes','difficulty':'easy','materials':['soil'],'steps':['Inspect and clean before use.'],'safety':'Avoid sharp edges and food contact.'}], 'views':{'front':{'severity':'extreme'}},'material':'battery'}

def response(req, timeout):
    body=json.loads(req.data)
    assert req.get_header('X-goog-api-key')=='test-only-not-a-real-key'
    parts=body['contents'][0]['parts']
    assert len(parts)==1 and set(parts[0])=={'text'}
    assert 'inlineData' not in body['contents'][0]['parts'][0]
    context=json.loads(parts[0]['text'])
    assert context['material_category']=='plastic'
    assert context['uploaded_views']==['front','back']
    assert context['surface_conditions']['front']['severity']=='slight'
    assert context['resultant']['confidence'] is None
    assert 'front.png' not in req.data.decode()
    return io.BytesIO(json.dumps({'candidates':[{'finishReason':'STOP','content':{'parts':[{'text':json.dumps(sample)}]}}]}).encode())

with patch.object(app,'screen',return_value={'flagged':False}), tempfile.TemporaryDirectory() as t, patch.dict(os.environ,{'GEMINI_API_KEY':'test-only-not-a-real-key','GEMINI_MODEL':rec.DEFAULT_GEMINI_MODEL}), patch.object(app,'ROOT',pathlib.Path(t)):
    client=TestClient(app.app)
    assert client.get('/api/status').json()['images_sent_to_gemini'] is False
    b=io.BytesIO();Image.new('RGB',(16,16)).save(b,format='PNG')
    files=[('files',(v+'.png',b.getvalue(),'image/png')) for v in ('front','back')]
    form={'views':'["front","back"]','manual_category':'plastic','manual_damage':'{"front":"slight","back":"moderate","top":"extreme"}'}
    with patch.object(rec,'urlopen',side_effect=response) as mock:
        r=client.post('/api/analyze',files=files,data=form);assert r.status_code==200,r.text
        d=r.json();c=d['condition'];p=d['prediction']
        assert p['confidence'] is None and not p['models_used']
        assert c['damage_average']==37.5 and c['damage_resultant']==50 and c['assessed_views']==2
        assert c['surface_scores']['top']['score'] is None and 'ai_identification' not in c
        assert c['recommendations'][0]['title']=='Non-food planter' and mock.call_count==1
        print('PASS text-only outbound request; manual scores protected from Gemini response; missing views excluded')
        for change in ({'manual_category':'battery'},{'manual_damage':'{}'},{'manual_category':'unknown'}):
            d=client.post('/api/analyze',files=files,data={**form,**change}).json()
            assert d['condition']['hazard'] and d['condition']['recommendations'][0]['type']=='disposal/recycling'
        assert mock.call_count==1
        print('PASS unknown damage and hazardous/unknown category blocked locally, no Gemini request')
    with patch.object(rec,'urlopen',side_effect=HTTPError('https://example.invalid',429,'quota',{},None)):
        d=client.post('/api/analyze',files=files,data=form).json()
        assert d['condition']['damage_average']==37.5 and any('quota' in w for w in d['warnings'])
        print('PASS quota error preserves local damage scores')
    # Explicitly exercise trained prediction text with numeric scores, no photos.
    def trained_response(req, timeout):
        context=json.loads(json.loads(req.data)['contents'][0]['parts'][0]['text'])
        assert context['resultant']['confidence']==.8 and context['independent_models']['hybrid']['confidence']==.8
        assert context['classification_source']=='local trained model'
        return io.BytesIO(json.dumps({'candidates':[{'finishReason':'STOP','content':{'parts':[{'text':json.dumps(sample)}]}}]}).encode())
    pred={'category':'plastic','confidence':.8,'per_view':[{'view':'front','category':'plastic','confidence':.8}], 'model_scores':{'hybrid':{'category':'plastic','confidence':.8}}}
    with patch.object(rec,'urlopen',side_effect=trained_response):
        report=rec.assess('plastic',['front'],'easy',[],prediction=pred,manual_damage={'front':'slight'})
        assert report['recommendations'][0]['title']=='Non-food planter'
        print('PASS trained classifier category and numeric scores passed as text')
print('No live Gemini requests were made.')
