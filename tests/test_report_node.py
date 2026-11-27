"""report 节点单元测试（spec §4.5 Stage 6）：FakeChat 按 user 文本里的 path_id 返回 DeepAnalysis，InMemoryRepository 预置会话与论文。"""

from __future__ import annotations

import re
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from pydantic import BaseModel

from tests.fakes import FakeChat, make_paper
from topic_agent.graph.nodes.report import build_report_node
from topic_agent.repository import InMemoryRepository
from topic_agent.schemas import (
    CandidatePath,
    ComparisonMatrix,
    DeepAnalysis,
    EvidenceItem,
    IntentCard,
    LandscapeView,
    PathComparison,
    ScoredDimension,
    UserInput,
)

SESSION_ID = "11111111-1111-1111-1111-111111111111"
INVALID_ID = "zzz999"
WEIGHTS = {"novelty": 0.25, "feasibility": 0.30, "impact": 0.25, "risk": 0.20}
PAPERS = {"p1": "Paper p1", "p2": "Paper p2", "p3": "Paper p3"}


def make_path(index: int, cite: str) -> CandidatePath:
    return CandidatePath(
        path_id=f"P{index}",
        title=f"Path {index}: approach variant {index}",
        research_question=f"Does variant {index} reduce error? [{cite}]",
        approach=f"Train a detector with strategy {index} [{cite}]",
        novelty=ScoredDimension(score=3.0 + 0.5 * index, reasoning=f"Novel because of angle {index} [{cite}]"),
        feasibility=ScoredDimension(score=4.0, reasoning="Feasible with 4xA100"),
    )


def analysis_handler(cite_prefix: str = "p") -> Any:
    """按 user 文本里出现的第一个 ``P\\d+`` 回填 path_id；三个字段各引用 ``<cite_prefix><n>``。"""

    def handler(cls: type[BaseModel], messages: list[dict]) -> BaseModel:
        user = "\n".join(str(m["content"]) for m in messages if m.get("role") == "user")
        path_id = re.search(r"\bP\d+\b", user).group(0)
        return DeepAnalysis(
            path_id=path_id,
            recommended_approach=f"{path_id}：先复现基线再搭建自检流程 [{cite_prefix}1]",
            timeline_estimate=f"{path_id}：约 1 个学期 [{cite_prefix}2]",
            potential_risks=[f"{path_id}：基线覆盖不足 [{cite_prefix}3]", f"{path_id}：算力不足"],
        )

    return handler


@pytest.fixture
def fake_deps() -> SimpleNamespace:
    repo = InMemoryRepository()
    user_input = UserInput(research_idea="做大模型幻觉检测，不想依赖标注", field="NLP", timeframe="1 semester", resource_constraints=["4xA100"])
    repo.create_session(SESSION_ID, user_input)
    papers = [make_paper(paper_id) for paper_id in PAPERS]
    repo.save_papers(SESSION_ID, papers, {paper_id: rank for rank, paper_id in enumerate(PAPERS)}, "fake")
    repo.save_evidence(
        SESSION_ID,
        [
            EvidenceItem(stage="path_gen", claim="Novel because [p1]", paper_id="p1", verification_status="verified"),
            EvidenceItem(stage="path_gen", claim="Feasible [p2]", paper_id="p2", verification_status="verified"),
        ],
    )
    paths = [make_path(1, "p1"), make_path(2, "p2"), make_path(3, "p3")]
    matrix = ComparisonMatrix(
        paths=[
            PathComparison(path_id="P1", impact=ScoredDimension(score=4.0, reasoning="high"), risk=ScoredDimension(score=2.0, reasoning="low"), weighted_score=4.2, dimension_confidence={"impact": 0.9, "risk": 0.8}),
            PathComparison(path_id="P2", impact=ScoredDimension(score=3.5, reasoning="mid"), risk=ScoredDimension(score=2.5, reasoning="mid"), weighted_score=3.8, dimension_confidence={"impact": 0.8, "risk": 0.8}),
            PathComparison(path_id="P3", impact=ScoredDimension(score=3.0, reasoning="mid"), risk=ScoredDimension(score=3.0, reasoning="mid"), weighted_score=3.5, dimension_confidence={"impact": 0.8, "risk": 0.7}),
        ],
        weights=WEIGHTS,
    )
    state = {
        "session_id": SESSION_ID,
        "user_input": user_input,
        "intent_card": IntentCard(core_question="How to detect hallucinations?", key_concepts=["hallucination"], search_query="hallucination detection", time_window=(2021, 2026)),
        "landscape": LandscapeView(clusters=[], landmarks=["p1"], timeline={2024: 3}, saturation_level="low"),
        "matrix": matrix,
        "paths": paths,
        "selected_path_ids": ["P3", "P1"],
        "warnings": ["文献覆盖不足"],
    }
    return SimpleNamespace(repo=repo, state=state, papers={paper.paper_id: paper for paper in papers})


def report_evidence(repo: InMemoryRepository) -> list[EvidenceItem]:
    return [item for item in repo.get_evidence(SESSION_ID) if item.stage == "report"]


def matrix_row(markdown: str, path_id: str) -> str:
    return next(line for line in markdown.splitlines() if re.match(rf"\|\s*\d+\s*\|\s*{path_id}\s*\|", line))


def test_report_node_full_flow(fake_deps: SimpleNamespace, tmp_path: Path):
    chat = FakeChat(handler=analysis_handler())

    updates = build_report_node(fake_deps.repo, chat, out_dir=tmp_path)(fake_deps.state)

    assert set(updates) == {"analyses", "report_path", "llm_calls"}
    assert [analysis.path_id for analysis in updates["analyses"]] == ["P3", "P1"]
    assert {item.stage for item in fake_deps.repo.get_evidence(SESSION_ID)} == {"path_gen", "report"}
    rows = report_evidence(fake_deps.repo)
    assert [(item.stage, item.paper_id, item.verification_status) for item in rows] == [
        ("report", "p1", "verified"),
        ("report", "p2", "verified"),
        ("report", "p3", "verified"),
    ] * 2
    assert all(item.quote and item.source_tier == "B" for item in rows)
    session = fake_deps.repo.get_session(SESSION_ID)
    assert session.status == "completed"
    assert session.report_path == updates["report_path"]
    assert Path(updates["report_path"]) == tmp_path / f"{SESSION_ID}.md"
    markdown = Path(updates["report_path"]).read_text(encoding="utf-8")
    assert markdown.count("## 选中路径深度分析") == 1
    assert "已选中" in matrix_row(markdown, "P3") and "已选中" in matrix_row(markdown, "P1")
    assert "Path 2: approach variant 2" in matrix_row(markdown, "P2") and "已选中" not in matrix_row(markdown, "P2")
    assert [record.node for record in updates["llm_calls"]] == ["report", "report"]


def test_report_node_prompt_carries_path_papers_and_constraints(fake_deps: SimpleNamespace, tmp_path: Path):
    chat = FakeChat(handler=analysis_handler())
    fake_deps.state["selected_path_ids"] = ["P1"]

    build_report_node(fake_deps.repo, chat, out_dir=tmp_path)(fake_deps.state)

    (messages,) = chat.requests_for(DeepAnalysis)
    system, user = messages[0]["content"], messages[1]["content"]
    assert "path_id" in system and "[paper_id]" in system
    assert user.startswith("路径 P1：")
    assert fake_deps.state["paths"][0].research_question in user
    assert "1 semester" in user and "4xA100" in user
    assert f"[p1] {PAPERS['p1']}" in user
    assert fake_deps.papers["p1"].abstract[:300] in user
    assert fake_deps.papers["p1"].abstract not in user
    assert "Paper p2" not in user and "Paper p3" not in user


def test_report_node_marks_unverified_analysis_citation(fake_deps: SimpleNamespace, tmp_path: Path):
    def handler(cls: type[BaseModel], messages: list[dict]) -> BaseModel:
        return DeepAnalysis(
            path_id="P1",
            recommended_approach=f"Build on a paper that does not exist [{INVALID_ID}]",
            timeline_estimate="1 semester [p1]",
            potential_risks=[f"Weak baseline [p2] and a ghost [{INVALID_ID}]"],
        )

    fake_deps.state["selected_path_ids"] = ["P1"]
    updates = build_report_node(fake_deps.repo, FakeChat(handler=handler), out_dir=tmp_path)(fake_deps.state)

    rows = report_evidence(fake_deps.repo)
    assert [(item.paper_id, item.verification_status) for item in rows] == [
        (INVALID_ID, "unverified"),
        ("p1", "verified"),
        ("p2", "verified"),
        (INVALID_ID, "unverified"),
    ]
    ghost = rows[0]
    assert ghost.claim.startswith("Build on a paper that does not exist")
    assert ghost.quote is None and ghost.source_tier is None
    assert "⚠️ unverified" in Path(updates["report_path"]).read_text(encoding="utf-8")


def test_report_node_defaults_to_top_path_when_none_selected(fake_deps: SimpleNamespace, tmp_path: Path):
    fake_deps.state["selected_path_ids"] = []
    chat = FakeChat(handler=analysis_handler())

    updates = build_report_node(fake_deps.repo, chat, out_dir=tmp_path)(fake_deps.state)

    assert [analysis.path_id for analysis in updates["analyses"]] == ["P1"]
    assert len(chat.requests_for(DeepAnalysis)) == 1


def test_report_node_keeps_requested_path_id(fake_deps: SimpleNamespace, tmp_path: Path):
    fake_deps.state["selected_path_ids"] = ["P2"]

    updates = build_report_node(fake_deps.repo, FakeChat(), out_dir=tmp_path)(fake_deps.state)

    assert [analysis.path_id for analysis in updates["analyses"]] == ["P2"]
