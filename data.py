from pathlib import Path
from PIL import Image,ImageOps
import numpy as np
import torch
from torch.utils.data import Dataset
import hashlib,random
EXT={'.jpg','.jpeg','.png','.webp','.bmp'}
def tensor_image(im,size,augment=False):
    im=ImageOps.exif_transpose(im).convert('RGB').resize((size,size))
    if augment and random.random()<.5: im=ImageOps.mirror(im)
    x=torch.from_numpy(np.array(im,dtype=np.float32)/255).permute(2,0,1)
    return (x-torch.tensor([.485,.456,.406])[:,None,None])/torch.tensor([.229,.224,.225])[:,None,None]
class Images(Dataset):
    def __init__(self,rows,size,augment=False): self.rows=rows;self.size=size;self.augment=augment;self.cache={}
    def __len__(self):return len(self.rows)
    def __getitem__(self,i):
        path,label=self.rows[i]
        if i not in self.cache:
            with Image.open(path) as im:
                x=tensor_image(im,self.size)
            if self.size<=64 and len(self.cache)<8000:
                self.cache[i]=x
        else:
            x=self.cache[i]
        if self.augment and random.random()<.5:
            x=x.flip(-1)
        return x,label

def split_data(root,seed=42):
    root=Path(root); classes=sorted(p.name for p in root.iterdir() if p.is_dir() and not p.name.startswith('.'))
    if len(classes)<2:raise ValueError('Add at least two class folders under dataset/raw.')
    rng=random.Random(seed); splits=[[],[],[]]; hashes={}; skipped=0
    for label,cls in enumerate(classes):
        paths=[]
        for p in sorted((root/cls).rglob('*')):
            if p.suffix.lower() not in EXT or not p.is_file():continue
            try:
                with Image.open(p) as im:im.verify()
                digest=hashlib.sha256(p.read_bytes()).hexdigest()
            except (OSError,ValueError):skipped+=1;continue
            if digest in hashes:
                if hashes[digest]!=label:raise ValueError(f'Identical image in two classes: {p}')
                skipped+=1;continue
            hashes[digest]=label;paths.append(p)
        if len(paths)<3:raise ValueError(f'{cls}: at least 3 unique valid images required')
        rng.shuffle(paths); v=max(1,int(len(paths)*.15)); t=max(1,int(len(paths)*.15)); n=len(paths)-v-t
        for s,group in zip(splits,[paths[:n],paths[n:n+v],paths[n+v:]]):s.extend((p,label) for p in group)
    return classes,splits,skipped
