from train_screen import *

def load(part):
    return torch.load(part+'.features',map_location='cpu',weights_only=True)
x,y=load('train')
v,t=load('val')
def stats(flag,target):
    tp=int((flag & (target==1)).sum());fp=int((flag & (target==0)).sum())
    fn=int(target.sum())-tp;tn=len(target)-tp-fp-fn
    return dict(tp=tp,fp=fp,fn=fn,tn=tn,precision=tp/max(1,tp+fp),recall=tp/(tp+fn),false_alarm_rate=fp/(tn+fp),f2=5*tp/max(1,5*tp+4*fn+fp))
best=None
for strength in [0.00001,0.0001,0.001]:
    head=nn.Linear(x.size(1),1)
    opt=torch.optim.LBFGS(head.parameters(),max_iter=100,line_search_fn='strong_wolfe')
    def closure():
        opt.zero_grad()
        loss=nn.functional.binary_cross_entropy_with_logits(head(x).flatten(),y.float(),pos_weight=torch.tensor(5.))+strength*head.weight.square().sum()
        loss.backward()
        return loss
    opt.step(closure)
    scores=head(v).detach().flatten().sigmoid()
    for cutoff in torch.arange(.01,.991,.005):
        a=stats(scores>=cutoff,t)
        if a['false_alarm_rate']<=.035 and (best is None or a['f2']>best[0]):
            best=(a['f2'],head,cutoff,a,strength)
_,head,cutoff,valid,strength=best
class Detector(nn.Module):
    def __init__(self):
        super().__init__()
        self.features=features
        self.head=head
        self.register_buffer('cutoff',cutoff)
    def forward(self,x):
        return self.head(normalize(self.features(x),p=2.0)).flatten().sigmoid()
net=Detector().eval()
torch.jit.script(net).save('weights/hazard_screen.ts')
xt,yt=load('test')
test=stats(head(xt).detach().flatten().sigmoid()>=cutoff,yt)
report=dict(threshold=float(cutoff),strength=strength,validation=valid,test=test)
print(report)
with open('weights/screen_metrics.json','w') as f:json.dump(report,f,indent=2)
