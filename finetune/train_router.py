"""Fine-tune DistilBERT (Hugging Face) as a multi-label router: inventory / orders / analytics / policy.

Run on your own machine (downloads distilbert-base-uncased, ~260 MB; uses Apple MPS or CUDA if present):
    pip install -r finetune/requirements.txt
    python finetune/make_router_data.py
    python finetune/train_router.py                 # trains, saves models/router, writes reports/router_finetune.json
    SCM_ROUTER_MODEL=models/router python scripts/eval.py --set 2   # end-to-end with the fine-tuned router

Evaluation is on questions the model never saw: eval set 1, eval set 2 and both Text2SQL sets
(the Text2SQL questions all belong to "analytics"). The keyword router is scored on the same questions.
"""
import json
import random
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from scm_agent.graph import extract_entities, keyword_route  # noqa: E402
from scm_agent.tracking import log_run  # noqa: E402

LABELS = ["inventory", "orders", "analytics", "policy"]
BASE = "distilbert-base-uncased"
OUT = ROOT / "models" / "router"
torch.manual_seed(0)
random.seed(0)


def eval_sets():
    sets = {}
    for name in ("questions", "questions_set2"):
        sets[name] = [(r["question"], r["routes"]) for r in map(json.loads, open(ROOT / "eval" / f"{name}.jsonl"))]
    for name in ("text2sql_dev", "text2sql_heldout"):
        sets[name] = [(r["question"], ["analytics"]) for r in map(json.loads, open(ROOT / "eval" / f"{name}.jsonl"))]
    return sets


def encode_labels(labels):
    return [1.0 if l in labels else 0.0 for l in LABELS]


def predict(model, tok, texts, device):
    model.eval()
    with torch.no_grad():
        batch = tok(texts, padding=True, truncation=True, max_length=64, return_tensors="pt").to(device)
        probs = torch.sigmoid(model(**batch).logits).cpu()
    out = []
    for p in probs:
        routes = [LABELS[i] for i, v in enumerate(p) if v >= 0.5]
        out.append(routes or [LABELS[int(p.argmax())]])
    return out


def main(epochs=6, lr=5e-5, batch_size=16):
    device = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
    train = [json.loads(l) for l in open(ROOT / "finetune" / "router_train.jsonl", encoding="utf-8")]
    tok = AutoTokenizer.from_pretrained(BASE)
    model = AutoModelForSequenceClassification.from_pretrained(
        BASE, num_labels=len(LABELS), problem_type="multi_label_classification",
        id2label=dict(enumerate(LABELS)), label2id={l: i for i, l in enumerate(LABELS)}).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)

    start = time.time()
    for epoch in range(epochs):
        model.train()
        random.shuffle(train)
        total = 0.0
        for i in range(0, len(train), batch_size):
            chunk = train[i:i + batch_size]
            batch = tok([r["text"] for r in chunk], padding=True, truncation=True, max_length=64,
                        return_tensors="pt").to(device)
            labels = torch.tensor([encode_labels(r["labels"]) for r in chunk]).to(device)
            loss = model(**batch, labels=labels).loss
            loss.backward()
            opt.step()
            opt.zero_grad()
            total += loss.item() * len(chunk)
        print(f"epoch {epoch + 1}: loss {total / len(train):.4f}")

    report = {"base_model": BASE, "train_questions": len(train), "epochs": epochs, "device": device,
              "train_seconds": round(time.time() - start, 1), "routing_exact_match": {}}
    for name, items in eval_sets().items():
        texts = [q for q, _ in items]
        fine = predict(model, tok, texts, device)
        kw = [keyword_route(q, extract_entities(q)) for q in texts]
        gold = [sorted(r) for _, r in items]
        report["routing_exact_match"][name] = {
            "fine_tuned": f"{sum(sorted(p) == g for p, g in zip(fine, gold))}/{len(items)}",
            "keyword_router": f"{sum(sorted(p) == g for p, g in zip(kw, gold))}/{len(items)}"}
    OUT.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(OUT)
    tok.save_pretrained(OUT)
    (ROOT / "reports" / "router_finetune.json").write_text(json.dumps(report, indent=1))
    metrics = {}
    for name, r in report["routing_exact_match"].items():
        for kind in ("fine_tuned", "keyword_router"):
            a, b = r[kind].split("/")
            metrics[f"{name}_{kind}"] = int(a) / int(b)
    log_run("router-finetune", f"distilbert-{epochs}ep", {"base_model": BASE, "epochs": epochs, "lr": lr,
            "batch_size": batch_size, "train_questions": len(train), "device": device}, metrics,
            [ROOT / "reports" / "router_finetune.json"])
    print(json.dumps(report["routing_exact_match"], indent=1))


if __name__ == "__main__":
    main()
