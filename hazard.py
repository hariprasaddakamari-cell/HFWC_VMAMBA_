"""Independent screening for paint and pesticide imagery."""
from pathlib import Path
from functools import lru_cache
import torch
from torch.nn.functional import normalize
from data import tensor_image

@lru_cache(maxsize=2)
def load_screen(path,stamp):
    bundle=torch.jit.load(str(path),map_location='cpu')
    return bundle.eval()

@torch.inference_mode()
def screen(path,images):
    net=load_screen(path,path.stat().st_mtime_ns)
    scores=net(torch.stack([tensor_image(im,192) for im in images.values()])).tolist()
    per_view=dict(zip(images,scores))
    peak=max(per_view,key=per_view.get)
    cutoff=net.cutoff.item()
    return dict(scores=per_view,view=peak,score=per_view[peak],threshold=cutoff,flagged=per_view[peak]>=cutoff)
