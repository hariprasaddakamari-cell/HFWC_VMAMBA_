import json,torch,sys
from pathlib import Path
from matcher import classify
from tune_thresholds import predict,modes
from data import Images
from torch.utils.data import DataLoader
from torch.nn.functional import normalize
torch.set_num_threads(4)
s=json.load(open('weights/split.json'))
classes=s['classes']
def features(part):
    rows=[(r['path'],0) for r in s['splits'][part]]
    model=torch.jit.load('weights/hazard_screen.ts').eval()
    with torch.no_grad():
        return torch.cat([normalize(model.features(x)) for x,_ in DataLoader(Images(rows,192),48)])
def inputs(part):
    return predict(part)
def fit():
    x=features('train')
    y=torch.tensor([classes.index(r['label']) for r in s['splits']['train']])
    torch.manual_seed(42)
    head=torch.nn.Linear(x.size(1),len(classes))
    opt=torch.optim.LBFGS(head.parameters(),max_iter=100,line_search_fn='strong_wolfe')
    def closure():
        opt.zero_grad()
        loss=torch.nn.functional.cross_entropy(head(x),y)+.00004*head.weight.square().sum()
        loss.backward()
        return loss
    opt.step(closure)
    b=dict(classes=classes,bank=x,labels=y,**head.state_dict())
    torch.save(b,'weights/matcher.pt')
    x=features('val')
    scores,_=inputs('val')
    tables={}
    for name,p in modes(scores):
        q,sup=classify(x,p.float(),b)
        v,c=q.max(1);sim=sup.gather(1,c[:,None]).flatten()
        floor=round(float(sim.quantile(.14)),4)
        limits={}
        for i,label in enumerate(classes):
            retained=(c==i)&(sim>=floor)
            # Partially pool small classes toward the global score distribution.
            group=v[retained]
            local=float(group.quantile(.21)) if len(group)>0 else .5
            global_cut=float(v[sim>=floor].quantile(.21))
            limits[label]=round(.3*local+.7*global_cut,4)
        tables[name]=dict(similarity=floor,scores=limits)
    json.dump(tables,open('thresholds.json','w'),indent=2)
    return b,tables
if __name__=='__main__':fit()
