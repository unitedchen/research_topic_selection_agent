"""path_gen 节点单元测试（spec §4.5 Stage 4）：先验证再裁剪、程序化新颖度、近似去重、补齐与数量收敛。"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from itertools import count
from math import sqrt
from typing import Any

import pytest
from pydantic import BaseModel

from tests.fakes import DIM, FakeChat, FakeEmbedder, bag_of_words_vec, make_paper
from topic_agent.graph.nodes.path_gen import PathBatch, build_path_gen_node
from topic_agent.repository import InMemoryRepository
from topic_agent.schemas import (
    CandidatePath,
    EvidenceItem,
    IntentCard,
    LandscapeView,
    ScoredDimension,
    TopicCluster,
    UserInput,
)
from topic_agent.verify import QUOTE_MAX_CHARS, extract_citations

SID = "s1"
PAPER_IDS = [f"paper{k}" for k in range(6)]
EMBED_MODEL = "fake"
USER_INPUT = UserInput(
    research_idea="想做大模型的幻觉检测，但不想做需要标注数据的方法",
    field="NLP",
    timeframe="最近 3 年",
    resource_constraints=["4xA100", "1 semester"],
)
INTENT = IntentCard(
    core_question="如何无监督地检测大模型幻觉？",
    key_concepts=["hallucination", "detection", "unsupervised"],
    search_query="LLM hallucination detection unsupervised",
    time_window=(2023, 2026),
    ambiguity_notes=["“幻觉”限定为事实性幻觉"],
)
LANDSCAPE = LandscapeView(
    clusters=[
        TopicCluster(
            cluster_id=0,
            name="无监督检测",
            description="不需要标注数据的检测方法",
            paper_ids=list(PAPER_IDS),
            representative_ids=list(PAPER_IDS),
        )
    ],
    landmarks=[],
    timeline={},
    saturation_level="medium",
)


@dataclass
class FakeDeps:
    """预置 6 篇论文（词袋向量互不重叠）的内存 repo + 默认 embedder；chat 由各测试自备。"""

    repo: InMemoryRepository
    embedder: FakeEmbedder
    paper_vecs: dict[str, list[float]]


@pytest.fixture
def fake_deps() -> FakeDeps:
    repo = InMemoryRepository()
    repo.create_session(SID, USER_INPUT)
    papers = [make_paper(pid, title=f"topic{k}", abstract=f"abstract{k} body{k}") for k, pid in enumerate(PAPER_IDS)]
    repo.save_papers(SID, papers, {pid: k for k, pid in enumerate(PAPER_IDS)}, EMBED_MODEL)
    paper_vecs = {paper.paper_id: bag_of_words_vec(f"{paper.title} {paper.abstract}") for paper in papers}
    repo.save_embeddings(paper_vecs, EMBED_MODEL)
    return FakeDeps(repo=repo, embedder=FakeEmbedder(), paper_vecs=paper_vecs)


def make_path(
    n: int,
    *,
    novelty_cite: str | None = None,
    feasibility_cite: str | None = None,
    question_cite: str | None = None,
    **overrides: Any,
) -> CandidatePath:
    """第 n 条路径：标题 / 问题 / 技术路线只用本条独有的词（route3 / question3 / plan3），词袋向量下两两余弦为 0，
    不会被近似去重误删；引用放在 reasoning 里。"""

    def cite(paper_id: str | None) -> str:
        return f" [{paper_id}]" if paper_id else ""

    fields: dict[str, Any] = {
        "path_id": f"P{n}",
        "title": f"route{n}",
        "research_question": f"question{n}{cite(question_cite)}",
        "approach": f"plan{n}",
        "novelty": ScoredDimension(score=5.0, reasoning=f"novelty{n} differs{cite(novelty_cite)}"),
        "feasibility": ScoredDimension(score=4.0, reasoning=f"feasibility{n} fits budget{cite(feasibility_cite)}"),
    }
    fields.update(overrides)
    return CandidatePath(**fields)


def distinct_paths(n: int) -> list[CandidatePath]:
    return [make_path(k + 1, novelty_cite=f"paper{k % 6}", feasibility_cite=f"paper{(k + 1) % 6}") for k in range(n)]


def chat_returning(*batches: list[CandidatePath]) -> FakeChat:
    """按调用顺序返回各批路径（用尽后重复最后一批）。"""
    calls = count()

    def handler(cls: type[BaseModel], messages: list[dict]) -> BaseModel:
        index = min(next(calls), len(batches) - 1)
        return cls.model_validate({"paths": batches[index]})

    return FakeChat(handler=handler)


def axis_vec(index: int) -> list[float]:
    """第 index 维为 1 的单位向量，用于精确控制余弦。"""
    vec = [0.0] * DIM
    vec[index] = 1.0
    return vec


def tilted_vec(similarity: float) -> list[float]:
    """单位向量：与第 0 维单位向量的余弦恰为 similarity（第 10 维分量不与任何论文重合）。"""
    vec = [0.0] * DIM
    vec[0] = similarity
    vec[10] = sqrt(1.0 - similarity**2)
    return vec


def make_state() -> dict:
    return {
        "session_id": SID,
        "user_input": USER_INPUT,
        "intent_card": INTENT,
        "landscape": LANDSCAPE,
        "warnings": [],
        "llm_calls": [],
    }


def run_node(deps: FakeDeps, chat: FakeChat, embedder: FakeEmbedder | None = None) -> dict:
    return build_path_gen_node(deps.repo, chat, embedder or deps.embedder)(make_state())


def claims_of(path: CandidatePath) -> list[str]:
    return [path.novelty.reasoning, path.feasibility.reasoning, path.research_question]


def evidence_rows(deps: FakeDeps) -> list[EvidenceItem]:
    return [row for row in deps.repo.get_evidence(SID) if row.stage == "path_gen"]


def expected_pairs(paths: list[CandidatePath]) -> Counter[tuple[str, str]]:
    return Counter((claim, pid) for path in paths for claim in claims_of(path) for pid in extract_citations(claim))


def test_path_gen_writes_evidence_for_all_paths(fake_deps: FakeDeps) -> None:
    paths = [
        make_path(k + 1, novelty_cite=f"paper{k}", feasibility_cite=f"paper{k + 1}", question_cite=f"paper{k + 2}")
        for k in range(4)
    ]
    chat = chat_returning(paths)

    updates = run_node(fake_deps, chat)

    rows = evidence_rows(fake_deps)
    expected = expected_pairs(paths)
    assert len(expected) == 12
    assert Counter((row.claim, row.paper_id) for row in rows) == expected
    assert all(row.verification_status == "verified" for row in rows)
    assert [path.path_id for path in updates["paths"]] == ["P1", "P2", "P3", "P4"]
    (record,) = updates["llm_calls"]
    assert (record.node, record.tier, record.provider) == ("path_gen", "reasoning", "fake")
    assert updates["warnings"] == []


def test_path_gen_marks_unverified_citation(fake_deps: FakeDeps) -> None:
    paths = distinct_paths(4)
    paths[1] = make_path(2, novelty_cite="ghost999", feasibility_cite="paper0")
    chat = chat_returning(paths)

    run_node(fake_deps, chat)

    rows = evidence_rows(fake_deps)
    (bad,) = [row for row in rows if row.paper_id == "ghost999"]
    assert bad.claim == paths[1].novelty.reasoning
    assert bad.verification_status == "unverified"
    assert bad.quote is None
    assert bad.source_tier is None
    (good,) = [row for row in rows if row.paper_id == "paper0" and row.claim == paths[1].feasibility.reasoning]
    assert good.verification_status == "verified"
    assert good.quote == fake_deps.repo.get_papers(["paper0"])[0].abstract[:QUOTE_MAX_CHARS]


def test_path_gen_novelty_overridden_by_program(fake_deps: FakeDeps) -> None:
    paths = distinct_paths(4)
    target = f"{paths[0].title} {paths[0].research_question}"
    embedder = FakeEmbedder(overrides={target: fake_deps.paper_vecs["paper0"]})
    chat = chat_returning(paths)

    updates = run_node(fake_deps, chat, embedder)

    scores = [path.novelty.score for path in updates["paths"]]
    assert target in embedder.all_texts
    assert scores[0] == pytest.approx(1.0)
    assert scores[0] < min(scores[1:])
    assert all(1.0 <= score <= 5.0 for score in scores)
    assert [path.novelty.reasoning for path in updates["paths"]] == [path.novelty.reasoning for path in paths]


def test_path_gen_drops_near_duplicate_paths(fake_deps: FakeDeps) -> None:
    original = make_path(1, novelty_cite="paper0")
    duplicate = make_path(
        2,
        novelty_cite="paper3",
        title=original.title,
        research_question=original.research_question,
        approach=original.approach,
    )
    paths = [original, duplicate, *distinct_paths(4)[2:]]
    chat = chat_returning(paths)

    updates = run_node(fake_deps, chat)

    assert [path.path_id for path in updates["paths"]] == ["P1", "P3", "P4"]
    assert updates["warnings"] == []
    assert len(chat.requests_for(PathBatch)) == 1
    # 被丢弃的路径同样留下已验证的证据行
    assert any(
        row.claim == duplicate.novelty.reasoning and row.paper_id == "paper3" and row.verification_status == "verified"
        for row in evidence_rows(fake_deps)
    )


def test_path_gen_top5_by_novelty(fake_deps: FakeDeps) -> None:
    fake_deps.repo.save_embeddings({pid: axis_vec(k) for k, pid in enumerate(PAPER_IDS)}, EMBED_MODEL)
    paths = distinct_paths(6)
    # 与 paper0 的余弦 s 对应分数 1 + 4(1 - s)：[4.0, 2.0, 5.0, 3.0, 1.0, 3.5]，LLM 给的分全是 5.0
    similarities = [0.25, 0.75, 0.0, 0.5, 1.0, 0.375]
    overrides = {
        f"{path.title} {path.research_question}": tilted_vec(similarity)
        for path, similarity in zip(paths, similarities, strict=True)
    }
    embedder = FakeEmbedder(overrides=overrides)
    chat = chat_returning(paths)

    updates = run_node(fake_deps, chat, embedder)

    assert [path.path_id for path in updates["paths"]] == ["P3", "P1", "P6", "P4", "P2"]
    assert [path.novelty.score for path in updates["paths"]] == pytest.approx([5.0, 4.0, 3.5, 3.0, 2.0])
    assert updates["warnings"] == []
    assert len(chat.requests_for(PathBatch)) == 1
    # 被截断的 P5 的 claim 也已写入证据
    assert Counter((row.claim, row.paper_id) for row in evidence_rows(fake_deps)) == expected_pairs(paths)


def test_path_gen_refills_when_under_three(fake_deps: FakeDeps) -> None:
    first, second = distinct_paths(2), distinct_paths(4)[2:]
    chat = chat_returning(first, second)

    updates = run_node(fake_deps, chat)

    requests = chat.requests_for(PathBatch)
    assert len(requests) == 2
    refill_user = requests[1][1]["content"]
    assert "不同的新路径" in refill_user
    assert all(path.title in refill_user for path in first)
    assert [path.path_id for path in updates["paths"]] == ["P1", "P2", "P3", "P4"]
    assert updates["warnings"] == []
    assert len(updates["llm_calls"]) == 2
    assert Counter((row.claim, row.paper_id) for row in evidence_rows(fake_deps)) == expected_pairs(first + second)


def test_path_gen_warns_when_still_under_three(fake_deps: FakeDeps) -> None:
    same_two = distinct_paths(2)
    chat = chat_returning(same_two, same_two)

    updates = run_node(fake_deps, chat)

    assert [path.path_id for path in updates["paths"]] == ["P1", "P2"]
    assert updates["warnings"] == ["路径数量不足：2 条"]
    assert len(chat.requests_for(PathBatch)) == 2
    assert len(updates["llm_calls"]) == 2
    assert len(evidence_rows(fake_deps)) == 2 * 4


def test_path_gen_renumbers_duplicate_path_ids(fake_deps: FakeDeps) -> None:
    first = distinct_paths(2)
    second = [make_path(7, novelty_cite="paper4", path_id="P1"), make_path(8, novelty_cite="paper5", path_id="P2")]
    chat = chat_returning(first, second)

    updates = run_node(fake_deps, chat)

    ids = [path.path_id for path in updates["paths"]]
    assert ids == ["P1", "P2", "P3", "P4"]
    assert len(set(ids)) == 4


def test_path_gen_handles_empty_batches(fake_deps: FakeDeps) -> None:
    chat = chat_returning([], [])

    updates = run_node(fake_deps, chat)

    assert updates["paths"] == []
    assert updates["warnings"] == ["路径数量不足：0 条"]
    assert len(updates["llm_calls"]) == 2
    assert evidence_rows(fake_deps) == []
    assert fake_deps.embedder.all_texts == []


def test_path_gen_prompt_includes_context(fake_deps: FakeDeps) -> None:
    long_abstract = "longabstract " + "xyz " * 100
    fake_deps.repo.save_papers(
        SID, [make_paper("paper0", title="topic0", abstract=long_abstract)], {"paper0": 0}, EMBED_MODEL
    )
    chat = chat_returning(distinct_paths(4))

    run_node(fake_deps, chat)

    system, user = (message["content"] for message in chat.requests_for(PathBatch)[0])
    assert "彼此不同" in system
    assert "[paper_id]" in system
    assert "资源约束" in system
    assert USER_INPUT.research_idea in user
    assert "4xA100" in user
    assert "1 semester" in user
    assert INTENT.core_question in user
    assert "无监督检测" in user
    assert "[paper0] topic0 (2024)" in user
    assert long_abstract[:200] in user
    assert long_abstract[:201] not in user
    for paper_id in PAPER_IDS[:5]:
        assert f"[{paper_id}]" in user
    assert "[paper5]" not in user  # 每簇最多展示 5 篇代表文献（spec §4.5）
