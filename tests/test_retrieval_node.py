"""retrieval 节点单元测试：FakeS2 / FakeEmbedder / InMemoryRepository，覆盖过滤、向量补齐、引用边与年份降级。"""

from __future__ import annotations

from typing import Any

import pytest

from tests.fakes import FakeEmbedder, FakeS2, bag_of_words_vec, make_paper
from topic_agent.graph.nodes.retrieval import build_retrieval_node
from topic_agent.repository import InMemoryRepository
from topic_agent.schemas import IntentCard, Paper, UserInput

SID = "s1"
QUERY = "LLM hallucination detection unsupervised"


def make_card(time_window: tuple[int, int] = (2021, 2026)) -> IntentCard:
    return IntentCard(
        core_question="How to detect LLM hallucinations without labels?",
        key_concepts=["hallucination", "detection", "LLM"],
        search_query=QUERY,
        time_window=time_window,
    )


def make_state(card: IntentCard | None = None) -> dict:
    return {"session_id": SID, "intent_card": card or make_card(), "warnings": [], "llm_calls": []}


def mk(paper_id: str, **overrides: Any) -> Paper:
    # make_paper 用 `abstract or 默认` 填摘要，空摘要只能靠 model_copy 覆盖
    return make_paper(paper_id).model_copy(update=overrides)


def bulk(prefix: str, n: int, **overrides: Any) -> list[Paper]:
    return [mk(f"{prefix}{i}", **overrides) for i in range(n)]


def text_of(paper: Paper) -> str:
    return f"{paper.title}\n{paper.abstract}"


def ids_of(papers: list[Paper]) -> list[str]:
    return [paper.paper_id for paper in papers]


@pytest.fixture
def fake_deps() -> tuple[Any, InMemoryRepository, FakeS2, FakeEmbedder]:
    repo = InMemoryRepository()
    repo.create_session(SID, UserInput(research_idea="x", field="y"))
    s2 = FakeS2()
    embedder = FakeEmbedder()
    return build_retrieval_node(s2, embedder, repo), repo, s2, embedder


def test_retrieval_filters_null_year_and_empty_abstract(fake_deps) -> None:
    node, repo, s2, embedder = fake_deps
    papers = bulk("p", 150)
    papers[0] = mk("p0", abstract="")
    papers[1] = mk("p1", abstract="   \n ")
    papers[2] = mk("p2", year=2019)
    papers[3] = mk("p3", year=2030)
    papers[4] = mk("p4", year=None)
    papers[149] = mk("p149", year=None)
    kept = [p for p in papers if p.paper_id not in {"p0", "p1", "p2", "p3", "p4", "p149"}]
    s2.default = papers

    updates = node(make_state())

    assert set(updates) == {"retrieved_paper_ids", "warnings"}
    assert updates["warnings"] == []
    assert updates["retrieved_paper_ids"] == ids_of(kept)
    assert repo.get_session_paper_ids(SID) == ids_of(kept)
    assert s2.queries == [(QUERY, 150)]
    assert len(embedder.calls) == 1
    assert embedder.calls[0] == [text_of(p) for p in kept]
    assert [paper_id for paper_id, _ in repo.get_embeddings(SID)] == ids_of(kept)


def test_retrieval_reembeds_stale_rows(fake_deps) -> None:
    node, repo, s2, embedder = fake_deps
    stale = bulk("old", 3)
    fresh = bulk("new", 10)
    s2.default = stale + fresh
    repo.save_papers(SID, stale, {p.paper_id: i for i, p in enumerate(stale)}, "glm")
    repo.save_embeddings({p.paper_id: bag_of_words_vec("stale glm vector") for p in stale}, "glm")

    node(make_state())

    assert len(embedder.calls) == 1
    assert set(embedder.calls[0]) == {text_of(p) for p in stale + fresh}
    vectors = dict(repo.get_embeddings(SID))
    assert len(vectors) == len(stale) + len(fresh)
    for paper in stale:
        assert vectors[paper.paper_id] == bag_of_words_vec(text_of(paper))

    node(make_state())
    assert len(embedder.calls) == 1, "向量已是当前模型，第二次不再 embed"


def test_retrieval_citations_only_within_set(fake_deps) -> None:
    node, repo, s2, embedder = fake_deps
    papers = bulk("p", 12)
    dropped = mk("dropped", year=None)
    s2.default = papers[:5] + [dropped] + papers[5:]
    s2.refs = {"p0": ["p1", "dropped", "outsider"], "p2": ["p0"], "outsider": ["p3"]}

    node(make_state())

    assert set(repo.get_citations(SID)) == {("p0", "p1"), ("p2", "p0")}
    assert s2.reference_calls == [ids_of(papers)]


def test_retrieval_references_top80_by_citations(fake_deps) -> None:
    node, repo, s2, embedder = fake_deps
    papers = [mk(f"p{i:03d}", citations=i) for i in range(100)]
    s2.default = papers
    s2.refs = {p.paper_id: [] for p in papers}

    updates = node(make_state())

    (requested,) = s2.reference_calls
    assert len(requested) == 80
    assert requested[0] == "p099"
    assert requested[-1] == "p020"
    assert len(updates["retrieved_paper_ids"]) == 100


def test_retrieval_relaxes_year_when_too_few(fake_deps) -> None:
    node, repo, s2, embedder = fake_deps
    in_window = bulk("in", 5)
    out_of_window = bulk("out", 20, year=2015)
    s2.default = in_window + out_of_window

    updates = node(make_state())

    assert s2.queries == [(QUERY, 150), (QUERY, 150)]
    assert updates["warnings"] == []
    assert len(updates["retrieved_paper_ids"]) == 25
    assert set(updates["retrieved_paper_ids"]) == set(ids_of(in_window + out_of_window))
    assert updates["retrieved_paper_ids"][:5] == ids_of(in_window), "窗口内的 rank 更靠前"
    assert len(repo.get_embeddings(SID)) == 25


def test_retrieval_relaxed_pass_only_requires_abstract(fake_deps) -> None:
    node, repo, s2, embedder = fake_deps
    s2.default = bulk("in", 5) + [mk("noyear", year=None), mk("noabs", abstract="  ")]

    updates = node(make_state())

    assert set(updates["retrieved_paper_ids"]) == set(ids_of(bulk("in", 5))) | {"noyear"}


def test_retrieval_warns_when_still_too_few(fake_deps) -> None:
    node, repo, s2, embedder = fake_deps
    s2.default = bulk("p", 3)
    state = make_state()

    updates = node(state)

    assert updates["warnings"] == ["文献覆盖不足：检索后仅 3 篇"]
    assert len(updates["retrieved_paper_ids"]) == 3
    assert len(s2.queries) == 2
    assert state["warnings"] == [], "不得就地修改 state（warnings 走 operator.add 合并）"


def test_retrieval_s2_empty_result(fake_deps) -> None:
    node, repo, s2, embedder = fake_deps
    s2.default = []

    updates = node(make_state())

    assert updates == {"retrieved_paper_ids": [], "warnings": ["文献覆盖不足：检索后仅 0 篇"]}


def test_retrieval_skips_references_when_no_papers(fake_deps) -> None:
    node, repo, s2, embedder = fake_deps
    s2.default = []
    s2.refs = {"x": ["y"]}

    node(make_state())

    assert s2.reference_calls == []
    assert embedder.calls == []
    assert repo.get_session_paper_ids(SID) == []
    assert repo.get_citations(SID) == []
