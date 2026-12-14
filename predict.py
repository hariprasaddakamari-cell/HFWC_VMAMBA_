import torch
from data import tensor_image
from models.networks import build_model


def load_model(path):
    ck = torch.load(path, map_location='cpu', weights_only=True)
    model = build_model(ck['model'], len(ck['classes']), ck['width'], ck['official'])
    model.load_state_dict(ck['state'])
    return model.eval(), ck


@torch.inference_mode()
def predict_views(model, ck, images, view_names=None):
    """Return per-view and view-averaged class probabilities.

    Scores are softmax probabilities, not calibrated probabilities or accuracy.
    """
    if view_names is None:
        view_names = [f'view_{i + 1}' for i in range(len(images))]
    if len(view_names) != len(images):
        raise ValueError('view_names and images must have the same length')

    x = torch.stack([tensor_image(im, ck['size']) for im in images])
    probs = model(x).softmax(-1)
    avg = probs.mean(0)
    classes = ck['classes']
    j = int(avg.argmax())

    class_scores = [
        {'category': name, 'score': float(avg[i])}
        for i, name in enumerate(classes)
    ]
    class_scores.sort(key=lambda row: row['score'], reverse=True)

    per_view = []
    for view_name, p in zip(view_names, probs):
        top = int(p.argmax())
        view_scores = [
            {'category': name, 'score': float(p[i])}
            for i, name in enumerate(classes)
        ]
        view_scores.sort(key=lambda row: row['score'], reverse=True)
        per_view.append({
            'view': view_name,
            'category': classes[top],
            'confidence': float(p[top]),
            'class_scores': view_scores,
        })

    return {
        'category': classes[j],
        'confidence': float(avg[j]),
        'average_score': float(avg[j]),
        'class_scores': class_scores,
        'per_view': per_view,
    }

import json
from pathlib import Path
MIN_CONFIDENCE = 0.80
TABLES = json.loads(Path(__file__).with_name('thresholds.json').read_text())


def final_decision(raw):
    """Apply once after all view and model averaging. Keep raw scores intact."""
    used = raw.get('models_used', [])
    mode = used[0] if len(used)==1 else 'combined' if set(used)=={'hfwc','vmamba','hybrid'} else 'fallback'
    result = dict(raw, top_candidate=raw['category'], threshold_mode=mode)
    if raw['confidence'] is None:
        return dict(result, minimum_confidence=None, below_threshold=False)
    table = TABLES.get(mode,TABLES['combined'])
    cutoff = table['scores'].get(raw['category'],MIN_CONFIDENCE)
    reason = None
    if raw.get('similarity') is None:
        reason = 'Visual matching unavailable'
    elif raw['similarity'] < table['similarity']:
        reason = 'Weak visual similarity to training examples'
    elif round(raw['confidence'],7) < cutoff:
        reason = 'Uncertain category score'
    if reason:
        result['category']='Others'
    return dict(result, minimum_confidence=cutoff, minimum_similarity=table['similarity'],
                below_threshold=bool(reason), rejection_reason=reason)
