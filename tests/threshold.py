import pathlib,sys
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]))
from predict import TABLES,final_decision
for mode,table in TABLES.items():
 for label,cut in table['scores'].items():
    used=['hfwc','vmamba','hybrid'] if mode=='combined' else [mode]
    floor=table['similarity']
    for score,support,accept in [(cut-.001,1,False),(cut,floor,True),(.99,floor-.001,False),(.99,None,False)]:
        r=final_decision(dict(category=label,confidence=score,models_used=used,similarity=support))
        assert r['category']==(label if accept else 'Others')
print('PASS score and similarity decisions across all modes and classes')
