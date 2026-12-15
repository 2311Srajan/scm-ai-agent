"""Optional fine-tuned DistilBERT router (see finetune/train_router.py).
Used by the supervisor when SCM_ROUTER_MODEL points to a saved model folder."""
import os
from functools import lru_cache

LABELS = ["inventory", "orders", "analytics", "policy"]


@lru_cache(maxsize=1)
def _load(path):
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    return AutoTokenizer.from_pretrained(path), AutoModelForSequenceClassification.from_pretrained(path).eval()


def model_path():
    path = os.environ.get("SCM_ROUTER_MODEL")
    return path if path and os.path.isdir(path) else None


def route(question):
    import torch
    tok, model = _load(model_path())
    with torch.no_grad():
        probs = torch.sigmoid(model(**tok([question], return_tensors="pt", truncation=True, max_length=64)).logits)[0]
    routes = [LABELS[i] for i, p in enumerate(probs) if p >= 0.5]
    return routes or [LABELS[int(probs.argmax())]]
