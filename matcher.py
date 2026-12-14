"""Match against training examples, then evaluate the leading class."""
import torch,json
from functools import lru_cache
from torch.nn.functional import normalize,linear
from hazard import load_screen,tensor_image

@lru_cache(maxsize=2)
def bundle(path,stamp):
    return torch.load(path,map_location='cpu',weights_only=True)

@torch.inference_mode()
def classify(x,raw,b):
    embeddings=linear(x,b['weight'],b['bias']).softmax(1)
    scores=.75*embeddings+.25*raw
    sims=x@b['bank'].T
    support=torch.stack([sims[:,b['labels']==i].topk(3,dim=1).values.mean(1) for i in range(scores.shape[1])],1)
    return scores,support

@torch.inference_mode()
def match(pred,images,root):
    path=root/'weights/matcher.pt'
    b=bundle(path,path.stat().st_mtime_ns)
    classes=b['classes']
    lookup={r['category']:r['score'] for r in pred['class_scores']}
    if set(lookup)!=set(classes):return pred
    raw=torch.tensor([[lookup[c] for c in classes]])
    path=root/'weights/hazard_screen.ts'
    net=load_screen(path,path.stat().st_mtime_ns)
    x=normalize(net.features(torch.stack([tensor_image(im,192) for im in images.values()])))
    scores,support=classify(x,raw,b)
    score=scores.mean(0)
    i=int(score.argmax())
    out=dict(pred,original_candidate=pred['category'],category=classes[i],confidence=float(score[i]),
        average_score=float(score[i]),similarity=float(support[:,i].max()),source='Visual matching (75%) and selected classifier scores (25%)')
    out['class_scores']=[dict(category=classes[j],score=float(score[j])) for j in score.argsort(descending=True).tolist()]
    return out
