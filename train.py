import argparse,json,random
from pathlib import Path
import torch
from torch import nn
from torch.utils.data import DataLoader
from data import Images,split_data
from models.networks import build_model

def run_epoch(model,loader,device,opt=None):
    model.train(opt is not None); loss_fn=nn.CrossEntropyLoss(); total=correct=0; loss_sum=0.; pairs=[]
    with torch.set_grad_enabled(opt is not None):
        for x,y in loader:
            x,y=x.to(device),y.to(device)
            if opt:opt.zero_grad(set_to_none=True)
            logits=model(x); loss=loss_fn(logits,y)
            if opt:loss.backward();opt.step()
            pred=logits.argmax(-1);total+=len(y);correct+=int((pred==y).sum());loss_sum+=loss.item()*len(y);pairs.extend(zip(y.cpu().tolist(),pred.cpu().tolist()))
    return {'loss':loss_sum/total,'accuracy':correct/total},pairs

def main():
    p=argparse.ArgumentParser();p.add_argument('--model',choices=['hfwc','vmamba','hybrid','all'],default='all');p.add_argument('--data',default='dataset/raw');p.add_argument('--epochs',type=int,default=3);p.add_argument('--size',type=int,default=96);p.add_argument('--batch',type=int,default=8);p.add_argument('--width',type=int,default=16);p.add_argument('--seed',type=int,default=42);p.add_argument('--official-vmamba',action='store_true');p.add_argument('--warm-start',action='store_true',help='Initialize hybrid branches from matching saved individual checkpoints');p.add_argument('--output',default='weights');a=p.parse_args()
    if a.epochs<1 or a.size<32 or a.width%8 or a.width<8 or a.batch<1:p.error('epochs>=1, size>=32, batch>=1, width positive multiple of 8')
    random.seed(a.seed);torch.manual_seed(a.seed);torch.set_num_threads(min(4,torch.get_num_threads()));device=torch.device('cuda' if torch.cuda.is_available() else 'cpu'); classes,splits,skipped=split_data(a.data,a.seed);out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    (out/'split.json').write_text(json.dumps({'classes':classes,'skipped':skipped,'splits':{n:[{'path':str(p),'label':classes[y]} for p,y in s] for n,s in zip(['train','val','test'],splits)}},indent=2))
    print('Classes:',classes,'split sizes:',list(map(len,splits)),'skipped:',skipped,'device:',device,flush=True)
    for name in (['hfwc','vmamba','hybrid'] if a.model=='all' else [a.model]):
        random.seed(a.seed);torch.manual_seed(a.seed)
        loaders=[DataLoader(Images(s,a.size,i==0),batch_size=a.batch,shuffle=i==0,num_workers=0,generator=torch.Generator().manual_seed(a.seed)) for i,s in enumerate(splits)]
        model=build_model(name,len(classes),a.width,a.official_vmamba).to(device)
        if name=='hybrid' and a.warm_start:
            for branch in ['hfwc','vmamba']:
                ck=torch.load(out/f'{branch}.pt',map_location='cpu',weights_only=True)
                if ck['classes']!=classes or ck['width']!=a.width or ck['official']!=a.official_vmamba:raise ValueError('Warm start checkpoint configuration mismatch')
                sd={k:v for k,v in ck['state'].items() if not k.startswith('classifier.')};getattr(model,branch).load_state_dict(sd,strict=True)
        opt=torch.optim.AdamW(model.parameters(),lr=.0015 if name!="hybrid" else .0007);best=-1;history=[];path=out/f'{name}.pt'
        scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,a.epochs,eta_min=.00008)
        for ep in range(a.epochs):
            tr,_=run_epoch(model,loaders[0],device,opt);va,_=run_epoch(model,loaders[1],device);history.append({'epoch':ep+1,'train':tr,'val':va});print(name,history[-1],flush=True)
            scheduler.step()
            if va['accuracy']>best:
                best=va['accuracy'];torch.save({'model':name,'classes':classes,'size':a.size,'width':a.width,'official':a.official_vmamba,'state':model.state_dict()},path)
        model.load_state_dict(torch.load(path,map_location=device,weights_only=True)['state']);test,pairs=run_epoch(model,loaders[2],device);cm=[[0]*len(classes) for _ in classes]
        for y,pred in pairs:cm[y][pred]+=1
        f1=[]
        for i in range(len(classes)):
            tp=cm[i][i];den=sum(cm[i])+sum(row[i] for row in cm);f1.append(2*tp/den if den else 0.)
        test['macro_f1']=sum(f1)/len(f1);(out/f'{name}_metrics.json').write_text(json.dumps({'classes':classes,'history':history,'test':test,'confusion_matrix':cm,'split_counts':dict(zip(['train','validation','test'],map(len,splits)))},indent=2));print(name,'test',test,flush=True)
if __name__=='__main__':main()
