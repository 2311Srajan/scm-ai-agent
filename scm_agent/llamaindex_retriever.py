"""The same SOP search built with LlamaIndex, to compare with the LangChain version in retriever.py.

Chunks and LSA embeddings are shared, so "vector" mode isolates the framework and "hybrid" mode
(FAISS + BM25 with reciprocal rank fusion) isolates the retrieval method. Runs offline: no LLM is called.

Optional: pip install -r requirements-llamaindex.txt, then set SCM_RETRIEVER=llamaindex to use it in the agent.
"""
import threading
from functools import lru_cache

import faiss
from llama_index.core import StorageContext, VectorStoreIndex
from llama_index.core.base.embeddings.base import BaseEmbedding
from llama_index.core.llms import MockLLM
from llama_index.core.retrievers import QueryFusionRetriever
from llama_index.core.schema import TextNode
from llama_index.retrievers.bm25 import BM25Retriever
from llama_index.vector_stores.faiss import FaissVectorStore
from pydantic import PrivateAttr

from .retriever import LSAEmbeddings, load_chunks
from .text import normalise

MODES = ("vector", "bm25", "hybrid")
_LOCK = threading.RLock()


class LSAEmbedding(BaseEmbedding):
    """Adapter: the project's LSA embeddings behind LlamaIndex's embedding interface."""
    _lsa: LSAEmbeddings = PrivateAttr()

    def __init__(self, lsa, **kwargs):
        super().__init__(model_name="lsa", **kwargs)
        self._lsa = lsa

    def _get_text_embedding(self, text):
        return self._lsa.embed_query(text)

    def _get_query_embedding(self, query):
        return self._lsa.embed_query(query)

    async def _aget_query_embedding(self, query):
        return self._get_query_embedding(query)


@lru_cache(maxsize=None)
def _build(mode, k):
    chunks = load_chunks()
    # Nodes hold normalised text (Hinglish and shorthand mapped to SOP terms); the original stays in metadata.
    nodes = [TextNode(id_=str(i), text=normalise(c.page_content), metadata={**c.metadata, "original": c.page_content},
                      excluded_embed_metadata_keys=["doc", "title", "section", "original"],
                      excluded_llm_metadata_keys=["doc", "title", "section", "original"])
             for i, c in enumerate(chunks)]
    depth = k if mode != "hybrid" else max(10, k)  # fusion needs more candidates than it returns
    if mode != "bm25":
        lsa = LSAEmbeddings([c.page_content for c in chunks])
        # Inner product, not L2: rank fusion sorts scores high to low, and an L2 distance is better when low.
        # The vectors are L2-normalised, so this is cosine similarity and the vector ranking is unchanged.
        store = FaissVectorStore(faiss_index=faiss.IndexFlatIP(lsa.svd.n_components))
        index = VectorStoreIndex(nodes, embed_model=LSAEmbedding(lsa),
                                 storage_context=StorageContext.from_defaults(vector_store=store))
        vector = index.as_retriever(similarity_top_k=depth)
        if mode == "vector":
            return vector
    bm25 = BM25Retriever.from_defaults(nodes=nodes, similarity_top_k=depth)
    if mode == "bm25":
        return bm25
    return QueryFusionRetriever([vector, bm25], llm=MockLLM(), num_queries=1, similarity_top_k=k,
                                mode="reciprocal_rerank", use_async=False)


def search(query, k=3, mode="hybrid"):
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    with _LOCK:
        hits = _build(mode, k).retrieve(normalise(query))
    return [{"doc": h.node.metadata["doc"], "section": h.node.metadata["section"],
             "text": h.node.metadata["original"], "score": round(float(h.score), 4)} for h in hits]
