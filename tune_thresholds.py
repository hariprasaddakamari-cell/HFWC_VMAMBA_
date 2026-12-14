import json,torch
from predict import load_model
from data import Images
from torch.utils.data import DataLoader
torch.set_num_threads(4)
s=json.load(open('weights/split.json'))
classes=s['classes']
names=['hfwc','vmamba','hybrid']
@torch.inference_mode()
def predict(part):
    rows=[(r['path'],classes.index(r['label'])) for r in s['splits'][part]]
    pairs=[load_model('weights/'+n+'.pt') for n in names]
    assert all(ck['size']==48 and ck['classes']==classes for m,ck in pairs)
    scores=torch.cat([torch.stack([m(x).softmax(-1) for m,ck in pairs],1) for x,y in DataLoader(Images(rows,48),64)])
    return scores,torch.tensor([r[1] for r in rows])
def modes(scores):
    return zip(names+['combined'],[*scores.unbind(1),scores.double().mean(1)])

if __name__=='__main__':
    from fit_match import fit
    fit()
