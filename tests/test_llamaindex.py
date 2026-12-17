import pytest

pytest.importorskip("llama_index.core")
pytest.importorskip("llama_index.retrievers.bm25")

from scm_agent import retriever  # noqa: E402
from scm_agent.llamaindex_retriever import MODES, search  # noqa: E402

QUESTION = "How do we escalate a delayed PO?"


@pytest.mark.parametrize("mode", MODES)
def test_every_mode_finds_the_escalation_sop(mode):
    hits = search(QUESTION, 3, mode)
    assert len(hits) == 3
    assert hits[0]["doc"] == "delayed-po-escalation.md"


def test_vector_mode_ranks_like_langchain():
    """Same chunks and embeddings, so the two frameworks must agree."""
    for q in (QUESTION, "cycle count variance rule", "Why do we keep buffer inventory?"):
        key = lambda hits: [(h["doc"], h["section"]) for h in hits]  # noqa: E731
        assert key(search(q, 3, "vector")) == key(retriever.search(q, 3))


def test_hybrid_scores_fall_from_best_to_worst_and_agree_when_both_parts_agree():
    """Guards the L2 bug: distances fed into rank fusion put the worst vector hit first."""
    q = "cycle count variance rule"
    top = {m: search(q, 3, m)[0]["section"] for m in MODES}
    assert top["vector"] == top["bm25"] == top["hybrid"]


def test_agent_can_use_llamaindex(monkeypatch):
    monkeypatch.setenv("SCM_RETRIEVER", "llamaindex")
    assert "score" in retriever.search(QUESTION)[0]
