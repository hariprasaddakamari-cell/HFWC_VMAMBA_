"""Independent compact research prototypes; not author-exact implementations."""
import torch
from torch import nn
import torch.nn.functional as F

class StripeAttention(nn.Module):
    def __init__(self,d,heads=4):
        super().__init__(); self.norm=nn.LayerNorm(d)
        self.h=nn.MultiheadAttention(d//2,heads//2,batch_first=True)
        self.v=nn.MultiheadAttention(d//2,heads//2,batch_first=True)
        self.lepe=nn.Conv2d(d,d,3,padding=1,groups=d)
        self.proj=nn.Linear(d,d); self.ff=nn.Sequential(nn.LayerNorm(d),nn.Linear(d,2*d),nn.GELU(),nn.Linear(2*d,d))
    def forward(self,x):
        b,h,w,d=x.shape; a,c=self.norm(x).chunk(2,-1)
        a=a.reshape(b*h,w,d//2); a=self.h(a,a,a,need_weights=False)[0].reshape(b,h,w,d//2)
        c=c.transpose(1,2).reshape(b*w,h,d//2); c=self.v(c,c,c,need_weights=False)[0].reshape(b,w,h,d//2).transpose(1,2)
        x=x+self.proj(torch.cat([a,c],-1)+self.lepe(self.norm(x).permute(0,3,1,2)).permute(0,2,3,1)); return x+self.ff(x)

class AgentBlock(nn.Module):
    def __init__(self,d,heads=4):
        super().__init__(); self.norm=nn.LayerNorm(d); self.gather=nn.MultiheadAttention(d,heads,batch_first=True); self.scatter=nn.MultiheadAttention(d,heads,batch_first=True); self.local=nn.Conv2d(d,d,3,padding=1,groups=d); self.ff=nn.Sequential(nn.LayerNorm(d),nn.Linear(d,2*d),nn.GELU(),nn.Linear(2*d,d))
    def forward(self,x):
        b,h,w,d=x.shape; z=self.norm(x); grid=z.permute(0,3,1,2); tokens=z.reshape(b,h*w,d)
        agents=F.adaptive_avg_pool2d(grid,(min(4,h),min(4,w))).flatten(2).transpose(1,2)
        agents=self.gather(agents,tokens,tokens,need_weights=False)[0]
        out=self.scatter(tokens,agents,agents,need_weights=False)[0].reshape(b,h,w,d)
        x=x+out+self.local(grid).permute(0,2,3,1); return x+self.ff(x)

class SelectiveScan2D(nn.Module):
    """Pure PyTorch four-direction diagonal input-dependent state recurrence.
    Simplified scalar state per channel; not the official VMamba CUDA SS2D.
    """
    def __init__(self,d):
        super().__init__(); self.norm=nn.LayerNorm(d); self.in_proj=nn.Linear(d,3*d); self.local=nn.Conv2d(d,d,3,padding=1,groups=d); self.decay=nn.Parameter(torch.zeros(4,d)); self.out=nn.Linear(d,d); self.ff=nn.Sequential(nn.LayerNorm(d),nn.Linear(d,2*d),nn.GELU(),nn.Linear(2*d,d))
    @staticmethod
    def scan(u,a):
        # Parallel associative scan of s[t] = a[t]*s[t-1] + u[t].
        n=u.shape[1]; offset=1
        while offset<n:
            u=torch.cat((u[:,:offset],u[:,offset:]+a[:,offset:]*u[:,:-offset]),1)
            a=torch.cat((a[:,:offset],a[:,offset:]*a[:,:-offset]),1)
            offset*=2
        return u
    def forward(self,x):
        b,h,w,d=x.shape; u,g,dt=self.in_proj(self.norm(x)).chunk(3,-1); u=F.silu(self.local(u.permute(0,3,1,2)).permute(0,2,3,1)); results=[]
        for k in range(4):
            v=u.transpose(1,2) if k>=2 else u; t=dt.transpose(1,2) if k>=2 else dt
            v=v.reshape(b,h*w,d); t=t.reshape(b,h*w,d)
            if k%2: v=v.flip(1); t=t.flip(1)
            a=torch.exp(-F.softplus(t)*F.softplus(self.decay[k])).clamp(0,1)
            y=self.scan((1-a)*v,a)
            if k%2:y=y.flip(1)
            y=y.reshape(b,w,h,d).transpose(1,2) if k>=2 else y.reshape(b,h,w,d)
            results.append(y)
        x=x+self.out(torch.stack(results).mean(0)*F.silu(g)); return x+self.ff(x)

class Backbone(nn.Module):
    def __init__(self,kind,classes,width=16):
        super().__init__(); dims=[width,width*2,width*4,width*8]; self.feature_dim=dims[-1]
        self.embed=nn.Conv2d(3,width,7,stride=4,padding=3)
        self.stages=nn.ModuleList(); self.merge=nn.ModuleList()
        for i,d in enumerate(dims):
            self.stages.append(SelectiveScan2D(d) if kind=='vmamba' else AgentBlock(d) if i==3 else StripeAttention(d))
            if i<3:self.merge.append(nn.Conv2d(d,dims[i+1],3,stride=2,padding=1))
        self.norm=nn.LayerNorm(dims[-1]); self.classifier=nn.Linear(dims[-1],classes)
    def forward_features(self,x):
        x=self.embed(x).permute(0,2,3,1)
        for i,block in enumerate(self.stages):
            x=block(x)
            if i<3:x=self.merge[i](x.permute(0,3,1,2)).permute(0,2,3,1)
        return self.norm(x).mean((1,2))
    def forward(self,x):return self.classifier(self.forward_features(x))

class OfficialAdapter(nn.Module):
    """Wrap an installed official VSSM via a user-supplied factory module."""
    def __init__(self,classes):
        super().__init__()
        from official_vmamba_factory import build_backbone
        self.backbone,self.feature_dim=build_backbone()
        self.classifier=nn.Linear(self.feature_dim,classes)
    def forward_features(self,x):return self.backbone(x)
    def forward(self,x):return self.classifier(self.forward_features(x))

class Hybrid(nn.Module):
    def __init__(self,classes,width=16,official=False):
        super().__init__(); self.hfwc=Backbone('hfwc',classes,width); self.vmamba=OfficialAdapter(classes) if official else Backbone('vmamba',classes,width)
        self.hfwc.classifier=nn.Identity(); self.vmamba.classifier=nn.Identity()
        self.h_proj=nn.Sequential(nn.Linear(self.hfwc.feature_dim,128),nn.LayerNorm(128)); self.v_proj=nn.Sequential(nn.Linear(self.vmamba.feature_dim,128),nn.LayerNorm(128)); self.fusion=nn.Sequential(nn.Linear(256,128),nn.LayerNorm(128),nn.GELU(),nn.Dropout(.2)); self.classifier=nn.Linear(128,classes)
    def forward_features(self,x):return self.fusion(torch.cat([self.h_proj(self.hfwc.forward_features(x)),self.v_proj(self.vmamba.forward_features(x))],-1))
    def forward(self,x):return self.classifier(self.forward_features(x))

def build_model(name,classes,width=16,official=False):
    if name=='hybrid':return Hybrid(classes,width,official)
    if name=='vmamba' and official:return OfficialAdapter(classes)
    if name not in ('hfwc','vmamba'):raise ValueError(name)
    return Backbone(name,classes,width)
