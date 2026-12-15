"""Text normalisation shared by routing, entity extraction and retrieval.
Maps common Hinglish and shorthand to supply-chain terms."""
import re

SYNONYMS = {
    "maal": "stock", "saman": "stock", "samaan": "stock", "kitna": "how much", "khatam": "stockout",
    "der": "delay", "late": "delayed", "lates": "delayed", "dely": "delay", "delayd": "delayed",
    "stok": "stock", "inventry": "inventory", "invntory": "inventory", "reordr": "reorder",
    "suplier": "supplier", "supplir": "supplier", "vendor": "supplier", "vendors": "suppliers",
    "kab": "when", "aayega": "arrive", "ayega": "arrive", "pahunchega": "arrive",
    "niyam": "policy", "process": "procedure", "sop": "procedure", "rule": "policy", "rules": "policy",
    "godown": "warehouse", "wh": "warehouse", "kitne": "how many",
}


def normalise(text):
    words = re.findall(r"[a-z0-9]+(?:-[0-9]+)?", text.lower())
    return " ".join(SYNONYMS.get(w, w) for w in words)
