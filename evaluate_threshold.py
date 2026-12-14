from fit_match import features,inputs,classes,modes,classify
import torch,json
b=torch.load('weights/matcher.pt',weights_only=True)
tables=json.load(open('thresholds.json'))
def evaluate(x,scores,y):
    for name,p in modes(scores):
        t=tables[name]
        q,sup=classify(x,p.float(),b)
        v,c=q.max(1);sim=sup.gather(1,c[:,None]).flatten()
        ok=(sim>=t['similarity'])&(v>=torch.tensor([t['scores'][k] for k in classes])[c])
        print(name,len(x),'accepted',int(ok.sum()),'others',int((~ok).sum()),'correct among accepted',int(((c==y)&ok).sum()))
        if name=='combined' and y.min()>=0:
            for i,k in enumerate(classes):
                print(k,'correct',int(((c==y)&ok&(y==i)).sum()),'Others',int(((~ok)&(y==i)).sum()))
if __name__=='__main__':evaluate(features('test'),*inputs('test'))
