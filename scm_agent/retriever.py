"""SOP retrieval: section chunks -> LSA embeddings -> FAISS vector store.

LSA (TF-IDF reduced with truncated SVD) runs fully offline and gives the same vectors on every run.
Any LangChain Embeddings class can be swapped in through build_store(embeddings=...).
"""
import os
import re
import threading
from functools import lru_cache

import numpy as np
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.tools import tool
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

from .text import normalise
from .tools import ROOT

SOP_DIR = ROOT / "docs" / "sop"
_LOCK = threading.RLock()  # build the index once, even when the first requests arrive together


def load_chunks():
    """One chunk per '## ' section, prefixed with the document title so each chunk stands alone."""
    chunks = []
    for path in sorted(SOP_DIR.glob("*.md")):
        text = path.read_text(encoding="utf-8")
        title = re.search(r"^# (.+)$", text, re.M).group(1).replace("(SYNTHETIC)", "").strip()
        for part in re.split(r"^## ", text, flags=re.M)[1:]:
            heading, _, body = part.partition("\n")
            chunks.append(Document(page_content=f"{title}. {heading.strip()}. {body.strip()}",
                                   metadata={"doc": path.name, "title": title, "section": heading.strip()}))
    return chunks


class LSAEmbeddings(Embeddings):
    """TF-IDF + truncated SVD, L2-normalised. Fit once on the SOP chunks."""

    def __init__(self, corpus, dims=48):
        self.tfidf = TfidfVectorizer(preprocessor=normalise, ngram_range=(1, 2), sublinear_tf=True, min_df=1)
        matrix = self.tfidf.fit_transform(corpus)
        self.svd = TruncatedSVD(n_components=min(dims, matrix.shape[0] - 1), random_state=0).fit(matrix)

    def _embed(self, texts):
        v = self.svd.transform(self.tfidf.transform(texts))
        v /= np.linalg.norm(v, axis=1, keepdims=True) + 1e-12
        return v.tolist()

    def embed_documents(self, texts):
        return self._embed(texts)

    def embed_query(self, text):
        return self._embed([text])[0]


def build_store(embeddings=None):
    with _LOCK:
        return _build_store(embeddings)


@lru_cache(maxsize=1)
def _build_store(embeddings=None):
    chunks = load_chunks()
    embeddings = embeddings or LSAEmbeddings([c.page_content for c in chunks])
    return FAISS.from_documents(chunks, embeddings)


def search(query, k=3):
    if os.getenv("SCM_RETRIEVER") == "llamaindex":  # opt-in, see llamaindex_retriever.py
        from .llamaindex_retriever import search as li_search
        return li_search(query, k)
    store = build_store()
    with _LOCK:  # the LSA query embedding uses BLAS; keep it single-threaded across requests
        hits = store.similarity_search_with_score(query, k=k)
    return [{"doc": d.metadata["doc"], "section": d.metadata["section"], "text": d.page_content,
             "distance": round(float(s), 3)} for d, s in hits]


@tool
def search_sop(query: str) -> list:
    """Search the supply-chain SOPs (reorder, safety stock, delay escalation, SLA, expediting, transfers)."""
    return search(query)
