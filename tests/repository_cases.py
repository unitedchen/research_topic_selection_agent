"""Repository 两个实现（InMemory / Postgres）共用的断言函数。

不依赖 pytest fixture：各测试文件自行构造 repo 并调用同一组函数，保证两实现语义一致。
``peek`` 用于观察协议没有读取方法的列（cluster_id / is_landmark）与 papers 行数，
由各测试文件按自己的存储形态提供。
"""

from __future__ import annotations

from typing import Protocol

import pytest

from topic_agent.schemas import EvidenceItem, Paper, UserInput

DIM = 1024
SID = "0193f1a2-7c4d-4e8b-9a1f-2b3c4d5e6f70"
OTHER_SID = "0193f1a2-7c4d-4e8b-9a1f-2b3c4d5e6f71"
MISSING_SID = "00000000-0000-0000-0000-000000000000"
USER_INPUT = UserInput(
    research_idea="幻觉检测",
    field="NLP",
    timeframe="2020-2025",
    resource_constraints=["单卡"],
)


class RepoPeek(Protocol):
    def count_papers(self) -> int: ...

    def clusters(self, session_id: str) -> dict[str, tuple[int | None, bool]]: ...


def make_paper(paper_id: str, **overrides) -> Paper:
    fields: dict = dict(
        paper_id=paper_id,
        title=f"Title {paper_id}",
        abstract=f"Abstract of {paper_id}",
        authors=["张三", "Li Si"],
        venue="ACL",
        year=2024,
        doi="10.1000/x",
        citations=7,
        tldr="TLDR",
        source_tier="B",
    )
    fields.update(overrides)
    return Paper(**fields)


def make_vec(*leading: float) -> list[float]:
    """前几维承载方向、其余补零的 1024 维向量，便于手算余弦相似度。"""
    vec = [0.0] * DIM
    vec[: len(leading)] = [float(x) for x in leading]
    return vec


def check_sessions_roundtrip(repo) -> None:
    repo.create_session(SID, USER_INPUT)
    info = repo.get_session(SID)
    assert info is not None
    assert info.session_id == SID
    assert info.status == "running"
    assert info.user_input == USER_INPUT
    assert info.report_path is None
    assert info.created_at

    repo.set_session_status(SID, "awaiting_intent")
    repo.create_session(SID, USER_INPUT)
    info = repo.get_session(SID)
    assert info is not None and info.status == "awaiting_intent", "重复 create_session 不得重置 status"

    repo.set_session_status(SID, "completed", report_path="reports/x.md")
    repo.set_session_status(SID, "failed")
    info = repo.get_session(SID)
    assert info is not None
    assert info.status == "failed"
    assert info.report_path == "reports/x.md", "report_path=None 不得清空该列"

    repo.set_session_status(MISSING_SID, "completed")
    assert repo.get_session(MISSING_SID) is None

    repo.create_session(OTHER_SID, USER_INPUT)
    ids = [s.session_id for s in repo.list_sessions()]
    assert set(ids) == {SID, OTHER_SID}
    assert ids.index(OTHER_SID) < ids.index(SID), "list_sessions 按 created_at 降序"


def check_save_papers_roundtrip(repo, sid: str) -> None:
    repo.create_session(sid, USER_INPUT)
    papers = [
        make_paper("paper-a"),
        make_paper("paper-b", year=None, venue=None, tldr=None, doi=None, arxiv_id="2401.00001", source_tier="D"),
        make_paper("paper-c"),
    ]
    ranks = {"paper-b": 0, "paper-a": 1, "paper-c": 2}

    assert repo.save_papers(sid, papers, ranks, "glm") == ["paper-a", "paper-b", "paper-c"]
    repo.save_embeddings({"paper-a": make_vec(1, 0), "paper-b": make_vec(0, 1), "paper-c": make_vec(1, 1)}, "glm")
    assert repo.save_papers(sid, papers, ranks, "glm") == []

    got = repo.get_papers(["paper-c", "nope", "paper-a", "paper-b"])
    assert [p.paper_id for p in got] == ["paper-c", "paper-a", "paper-b"], "保持输入顺序、缺失的跳过"
    assert got[0] == papers[2]
    assert got[1] == papers[0]
    assert got[2] == papers[1]
    assert repo.get_papers([]) == []

    assert repo.get_session_paper_ids(sid) == ["paper-b", "paper-a", "paper-c"], "按 rank 升序"

    embeddings = repo.get_embeddings(sid)
    assert [paper_id for paper_id, _ in embeddings] == ["paper-b", "paper-a", "paper-c"]
    for (_, vec), expected in zip(embeddings, [make_vec(0, 1), make_vec(1, 0), make_vec(1, 1)], strict=True):
        assert vec == pytest.approx(expected, abs=1e-6)

    updated = [make_paper("paper-a", title="New title", citations=99), papers[1], papers[2]]
    assert repo.save_papers(sid, updated, {"paper-a": 2, "paper-b": 1, "paper-c": 0}, "glm") == []
    assert repo.get_papers(["paper-a"])[0].title == "New title"
    assert repo.get_papers(["paper-a"])[0].citations == 99
    assert repo.get_session_paper_ids(sid) == ["paper-c", "paper-b", "paper-a"], "再次 save 只更新 rank"
    assert len(repo.get_embeddings(sid)) == 3, "upsert 非向量列不得清掉向量"


def check_save_papers_returns_stale_embedding_ids(repo, sid: str) -> None:
    repo.create_session(sid, USER_INPUT)
    papers = [make_paper("s1"), make_paper("s2"), make_paper("s3")]
    ranks = {"s1": 0, "s2": 1, "s3": 2}

    assert repo.save_papers(sid, papers, ranks, "glm") == ["s1", "s2", "s3"], "新行全部缺向量"
    repo.save_embeddings({"s1": make_vec(1), "s2": make_vec(0, 1), "s3": make_vec(0, 0, 1)}, "glm")
    assert repo.save_papers(sid, papers, ranks, "glm") == []

    assert repo.save_papers(sid, papers, ranks, "siliconflow") == ["s1", "s2", "s3"], "切换 provider 后旧向量全部失效"
    repo.save_embeddings({"s2": make_vec(0, 1)}, "siliconflow")
    assert repo.save_papers(sid, papers, ranks, "siliconflow") == ["s1", "s3"], "只返回仍缺当前模型向量的行"
    repo.save_embeddings({"s1": make_vec(1), "s3": make_vec(0, 0, 1)}, "siliconflow")
    assert repo.save_papers(sid, papers, ranks, "siliconflow") == []
    assert repo.save_papers(sid, papers, ranks, "glm") == ["s1", "s2", "s3"], "切回旧模型同样要重算"


def check_nearest_papers_orders_by_cosine(repo, sid: str, other_sid: str) -> None:
    repo.create_session(sid, USER_INPUT)
    repo.create_session(other_sid, USER_INPUT)
    papers = [make_paper("n1"), make_paper("n2"), make_paper("n3"), make_paper("n4")]
    repo.save_papers(sid, papers, {p.paper_id: i for i, p in enumerate(papers)}, "glm")
    repo.save_papers(other_sid, [make_paper("n5")], {"n5": 0}, "glm")
    repo.save_embeddings(
        {"n1": make_vec(1, 0), "n2": make_vec(0.8, 0.6), "n3": make_vec(0, 1), "n5": make_vec(1, 0)},
        "glm",
    )

    results = repo.nearest_papers(sid, make_vec(1, 0), k=5)
    assert [paper_id for paper_id, _, _ in results] == ["n1", "n2", "n3"], "n4 无向量、n5 不在本会话"
    assert [sim for _, sim, _ in results] == pytest.approx([1.0, 0.8, 0.0], abs=1e-5)
    assert [title for _, _, title in results] == ["Title n1", "Title n2", "Title n3"]

    assert [paper_id for paper_id, _, _ in repo.nearest_papers(sid, make_vec(0.9, 0.1), k=2)] == ["n1", "n2"]
    assert [paper_id for paper_id, _, _ in repo.nearest_papers(other_sid, make_vec(0, 1), k=5)] == ["n5"]
    assert repo.nearest_papers(MISSING_SID, make_vec(1), k=5) == []


def check_papers_upsert_dedupes_across_sessions(repo, peek: RepoPeek, sid: str, other_sid: str) -> None:
    repo.create_session(sid, USER_INPUT)
    repo.create_session(other_sid, USER_INPUT)
    repo.save_papers(sid, [make_paper("shared")], {"shared": 0}, "glm")
    repo.save_papers(other_sid, [make_paper("other")], {"other": 0}, "glm")
    repo.save_embeddings({"shared": make_vec(1)}, "glm")

    assert repo.save_papers(other_sid, [make_paper("shared", citations=10)], {"shared": 0}, "glm") == []
    assert peek.count_papers() == 2, "同一篇 paper 跨会话只有一行"
    assert repo.get_papers(["shared"])[0].citations == 10
    assert [paper_id for paper_id, _ in repo.get_embeddings(sid)] == ["shared"]

    repo.set_clusters(sid, {"shared": 3}, ["shared"])
    repo.save_papers(sid, [make_paper("shared", citations=20)], {"shared": 0}, "glm")
    assert peek.clusters(sid) == {"shared": (3, True)}, "再次 save 不得覆盖 cluster_id / is_landmark"
    assert repo.get_papers(["shared"])[0].citations == 20


def check_citations_only_within_session(repo, sid: str, other_sid: str) -> None:
    repo.create_session(sid, USER_INPUT)
    repo.create_session(other_sid, USER_INPUT)
    repo.save_papers(sid, [make_paper(p) for p in ("A", "B", "C")], {"A": 0, "B": 1, "C": 2}, "glm")
    repo.save_papers(other_sid, [make_paper(p) for p in ("C", "D")], {"C": 0, "D": 1}, "glm")

    edges = [("A", "B"), ("B", "C"), ("C", "D"), ("X", "A")]
    repo.save_citations(edges)
    repo.save_citations(edges)
    repo.save_citations([])

    assert set(repo.get_citations(sid)) == {("A", "B"), ("B", "C")}, "只返回两端都在会话内的边"
    assert len(repo.get_citations(sid)) == 2
    assert set(repo.get_citations(other_sid)) == {("C", "D")}
    assert repo.get_citations(MISSING_SID) == []


def check_clusters_and_evidence(repo, peek: RepoPeek, sid: str, other_sid: str) -> None:
    repo.create_session(sid, USER_INPUT)
    repo.create_session(other_sid, USER_INPUT)
    repo.save_papers(sid, [make_paper(p) for p in ("P", "Q", "R")], {"P": 0, "Q": 1, "R": 2}, "glm")

    repo.set_clusters(sid, {"P": 1, "Q": 2}, ["Q"])
    assert peek.clusters(sid) == {"P": (1, False), "Q": (2, True), "R": (None, False)}
    repo.set_clusters(sid, {"P": 3, "Q": 3, "R": 3}, ["P"])
    assert peek.clusters(sid) == {"P": (3, True), "Q": (3, False), "R": (3, False)}, "is_landmark 对全部行重算"
    assert repo.get_session_paper_ids(sid) == ["P", "Q", "R"], "set_clusters 不动 rank"

    items = [
        EvidenceItem(
            stage="path_gen",
            claim="c1 [P]",
            paper_id="P",
            quote="q1",
            source_tier="B",
            confidence=0.9,
            verification_status="verified",
        ),
        EvidenceItem(stage="compare", claim="c2 [Q]", paper_id="Q", verification_status="unverified"),
        EvidenceItem(
            stage="path_gen",
            claim="c3 [R]",
            paper_id="R",
            quote="q3",
            source_tier="D",
            confidence=0.5,
            verification_status="verified",
        ),
    ]
    repo.save_evidence(sid, items)
    repo.save_evidence(sid, [])
    assert repo.get_evidence(sid) == [items[1], items[0], items[2]], "按 stage, id 升序：同 stage 内保持插入顺序"
    assert repo.get_evidence(other_sid) == []
    assert repo.get_evidence(MISSING_SID) == []
