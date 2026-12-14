import json,sys,torch
from torch import nn
from torch.nn.functional import normalize
from torch.utils.data import DataLoader
from torchvision.models import mobilenet_v3_small,MobileNet_V3_Small_Weights
from data import Images

torch.set_num_threads(4)
torch.manual_seed(42)
base=mobilenet_v3_small(weights=None if len(sys.argv)>1 else MobileNet_V3_Small_Weights.IMAGENET1K_V1)
if len(sys.argv)>1:base.load_state_dict(torch.load(sys.argv[1],map_location='cpu',weights_only=True))
features=nn.Sequential(base.features,base.avgpool,nn.Flatten()).eval()
split=json.load(open('weights/split.json'))['splits']
@torch.no_grad()
def extract(part):
    rows=[(r['path'],int(r['label']=='hazardous')) for r in split[part]]
    xx=[];yy=[]
    for i,(x,y) in enumerate(DataLoader(Images(rows,192),batch_size=48,num_workers=0)):
        xx.append(normalize(features(x)));yy.append(y)
        if i%25==0:print(part,i,flush=True)
    return torch.cat(xx),torch.cat(yy)
if __name__=='__main__':
    for part in split:
        torch.save(extract(part),part+'.features')
