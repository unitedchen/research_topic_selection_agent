"""compare 节点单元测试（spec §4.5 Stage 5）：加权公式、降序排列、冲突置信度衰减、冲突引用验证、漏评路径补默认值。"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
from pydantic import BaseModel

from tests.fakes import FakeChat, default_handler, make_paper
from topic_agent.graph.nodes.compare import (
    CompareBatch,
    ConflictBatch,
    WEIGHTS,
    build_compare_node,
)
from topic_agent.repository import InMemoryRepository
from topic_agent.schemas import CandidatePath, Conflict, IntentCard, PathComparison, ScoredDimension, UserInput

SESSION_ID = "s1"
VALID_ID = "abc123def456"
OTHER_ID = "bbb222ccc333"
INVALID_ID = "zzz999"
DEFAULT_REASONING = "LLM 未返回评分，取默认值"


def make_path(index: int, novelty: float = 3.0, feasibility: float = 3.0) -> CandidatePath:
    return CandidatePath(
        path_id=f"P{index}",
        title=f"Path {index}: approach variant {index}",
        research_question=f"Does approach {index} reduce error? [{VALID_ID}]",
        approach=f"Use method {index} on public benchmarks",
        novelty=ScoredDimension(score=novelty, reasoning=f"Novel because of angle {index} [{VALID_ID}]"),
        feasibility=ScoredDimension(score=feasibility, reasoning=f"Feasible with 4xA100 [{OTHER_ID}]"),
    )


def make_handler(scores: dict[str, dict[str, Any]] | None = None, conflicts: list[Conflict] | None = None):
    """``scores`` 给定时 CompareBatch 按其逐路径生成（每项可覆盖 impact / risk / confidence），ConflictBatch 返回 ``conflicts``。

    其余情况走 ``default_handler``（CompareBatch 会给提示里出现的每条路径打 4.0 / 2.0 分）。
    """

    def handler(cls: type[BaseModel], messages: list[dict]) -> BaseModel:
        if cls is CompareBatch and scores is not None:
            items = [
                {
                    "path_id": path_id,
                    "impact": {"score": 4.0, "reasoning": "high impact"},
                    "risk": {"score": 2.0, "reasoning": "low risk"},
                    "confidence": {"impact": 0.9, "risk": 0.8},
                    **overrides,
                }
                for path_id, overrides in scores.items()
            ]
            return cls.model_validate({"scores": items})
        if cls is ConflictBatch:
            return cls.model_validate({"conflicts": conflicts or []})
        return default_handler(cls, messages)

    return handler


def by_id(matrix) -> dict[str, PathComparison]:
    return {path.path_id: path for path in matrix.paths}


@pytest.fixture
def fake_deps() -> SimpleNamespace:
    """InMemoryRepository 预置 3 篇论文到会话；state 含 3 条 novelty 递增的路径。"""
    repo = InMemoryRepository()
    user_input = UserInput(
        research_idea="想做大模型的幻觉检测，但不想做需要标注数据的方法",
        field="NLP",
        timeframe="最近 3 年",
        resource_constraints=["4xA100"],
    )
    repo.create_session(SESSION_ID, user_input)
    papers = [make_paper(paper_id) for paper_id in (VALID_ID, OTHER_ID, "ccc333")]
    repo.save_papers(SESSION_ID, papers, {p.paper_id: i for i, p in enumerate(papers)}, "fake")
    paths = [make_path(i, novelty=2.0 + 0.5 * i) for i in (1, 2, 3)]
    state = {
        "session_id": SESSION_ID,
        "user_input": user_input,
        "intent_card": IntentCard(
            core_question="如何在不依赖标注数据的条件下检测大模型幻觉？",
            key_concepts=["hallucination", "detection", "unsupervised"],
            search_query="LLM hallucination detection unsupervised",
            time_window=(2023, 2026),
        ),
        "paths": paths,
        "warnings": [],
        "llm_calls": [],
    }
    return SimpleNamespace(repo=repo, state=state, paths=paths)


def test_compare_weighted_formula_exact(fake_deps):
    fake_deps.state["paths"] = [make_path(1, novelty=4.2, feasibility=3.8)]
    chat = FakeChat(
        make_handler(
            scores={
                "P1": {
                    "impact": {"score": 4.0, "reasoning": "wide applicability"},
                    "risk": {"score": 2.1, "reasoning": "moderate risk"},
                }
            }
        )
    )

    updates = build_compare_node(fake_deps.repo, chat)(fake_deps.state)

    (p1,) = updates["matrix"].paths
    assert p1.path_id == "P1"
    assert p1.weighted_score == pytest.approx(0.25 * 4.2 + 0.30 * 3.8 + 0.25 * 4.0 + 0.20 * (6 - 2.1))
    assert p1.impact.score == 4.0
    assert p1.impact.reasoning == "wide applicability"
    assert p1.risk.score == 2.1
    assert p1.risk.reasoning == "moderate risk"
    assert p1.dimension_confidence == {"novelty": 1.0, "feasibility": 1.0, "impact": 0.9, "risk": 0.8}


def test_compare_sorted_desc(fake_deps):
    chat = FakeChat(make_handler())  # 显式无冲突：默认 handler 会给前两条路径制造一处冲突

    matrix = build_compare_node(fake_deps.repo, chat)(fake_deps.state)["matrix"]

    scores = [path.weighted_score for path in matrix.paths]
    assert [path.path_id for path in matrix.paths] == ["P3", "P2", "P1"]
    assert scores == sorted(scores, reverse=True)
    assert matrix.weights == WEIGHTS == {"novelty": 0.25, "feasibility": 0.30, "impact": 0.25, "risk": 0.20}
    assert matrix.conflicts == []
    assert fake_deps.repo.get_evidence(SESSION_ID) == []


def test_compare_conflict_penalty(fake_deps):
    conflict = Conflict(path_a="P1", path_b="P2", description="两条路径对同一文献的解读相反")
    chat = FakeChat(make_handler(conflicts=[conflict]))

    matrix = build_compare_node(fake_deps.repo, chat)(fake_deps.state)["matrix"]

    paths = by_id(matrix)
    for path_id in ("P1", "P2"):
        assert paths[path_id].dimension_confidence == {
            "novelty": pytest.approx(1.0 * 0.7),
            "feasibility": pytest.approx(1.0 * 0.7),
            "impact": pytest.approx(0.9 * 0.7),
            "risk": pytest.approx(0.8 * 0.7),
        }
    assert paths["P3"].dimension_confidence == {"novelty": 1.0, "feasibility": 1.0, "impact": 0.9, "risk": 0.8}
    assert matrix.conflicts == [conflict]


def test_compare_conflict_citations_verified(fake_deps):
    description = f"对 [{VALID_ID}] 的结论与 [{INVALID_ID}] 相反"
    chat = FakeChat(make_handler(conflicts=[Conflict(path_a="P1", path_b="P2", description=description)]))

    build_compare_node(fake_deps.repo, chat)(fake_deps.state)

    rows = fake_deps.repo.get_evidence(SESSION_ID)
    assert len(rows) == 2
    assert all(row.stage == "compare" and row.claim == description for row in rows)
    assert {row.paper_id: row.verification_status for row in rows} == {
        VALID_ID: "verified",
        INVALID_ID: "unverified",
    }
    verified = next(row for row in rows if row.paper_id == VALID_ID)
    assert verified.quote and verified.source_tier == "B"
    unverified = next(row for row in rows if row.paper_id == INVALID_ID)
    assert unverified.quote is None and unverified.source_tier is None


def test_compare_missing_path_gets_defaults(fake_deps):
    chat = FakeChat(make_handler(scores={"P1": {}, "P3": {}}))

    matrix = build_compare_node(fake_deps.repo, chat)(fake_deps.state)["matrix"]

    paths = by_id(matrix)
    assert set(paths) == {"P1", "P2", "P3"}
    p2 = paths["P2"]
    assert p2.impact.score == 3.0
    assert p2.risk.score == 3.0
    assert p2.impact.reasoning == DEFAULT_REASONING
    assert p2.risk.reasoning == DEFAULT_REASONING
    assert p2.dimension_confidence == {"novelty": 1.0, "feasibility": 1.0, "impact": 0.3, "risk": 0.3}
    path2 = fake_deps.paths[1]
    assert p2.weighted_score == pytest.approx(
        0.25 * path2.novelty.score + 0.30 * path2.feasibility.score + 0.25 * 3.0 + 0.20 * (6 - 3.0)
    )
    assert paths["P1"].impact.reasoning == "high impact"


def test_compare_only_accepts_known_path_ids(fake_deps):
    """LLM 多返回的 P9 评分被忽略；path_a / path_b 任一端不存在的冲突被丢弃，也不会触发置信度衰减。"""
    kept = Conflict(path_a="P1", path_b="P2", description="矛盾一")
    chat = FakeChat(
        make_handler(
            scores={"P1": {}, "P2": {}, "P3": {}, "P9": {}},
            conflicts=[kept, Conflict(path_a="P3", path_b="P9", description="矛盾二")],
        )
    )

    matrix = build_compare_node(fake_deps.repo, chat)(fake_deps.state)["matrix"]

    assert set(by_id(matrix)) == {"P1", "P2", "P3"}
    assert matrix.conflicts == [kept]
    assert by_id(matrix)["P3"].dimension_confidence == {"novelty": 1.0, "feasibility": 1.0, "impact": 0.9, "risk": 0.8}
    assert by_id(matrix)["P1"].dimension_confidence["impact"] == pytest.approx(0.9 * 0.7)


def test_compare_returns_matrix_and_two_llm_records(fake_deps):
    chat = FakeChat()

    updates = build_compare_node(fake_deps.repo, chat)(fake_deps.state)

    assert set(updates) == {"matrix", "llm_calls"}
    assert [record.node for record in updates["llm_calls"]] == ["compare", "compare_conflicts"]
    assert all(record.tier == "reasoning" and record.provider == "fake" for record in updates["llm_calls"])

    (compare_messages,) = chat.requests_for(CompareBatch)
    system, user = compare_messages
    assert all(word in system["content"] for word in ("impact", "risk", "confidence"))
    assert fake_deps.state["user_input"].research_idea in user["content"]
    assert "4xA100" in user["content"]
    assert all(
        path.path_id in user["content"] and path.novelty.reasoning in user["content"] for path in fake_deps.paths
    )

    (conflict_messages,) = chat.requests_for(ConflictBatch)
    _, user = conflict_messages
    assert all(path.feasibility.reasoning in user["content"] for path in fake_deps.paths)
