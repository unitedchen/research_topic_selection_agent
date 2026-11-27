"""``schemas.py`` 的单元测试：字段约束、JSON 输入的类型强制转换、嵌套模型与 JSON 往返。"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from topic_agent.schemas import (
    CandidatePath,
    ComparisonMatrix,
    EvidenceItem,
    IntentCard,
    LandscapeView,
    LlmCallRecord,
    Paper,
    ScoredDimension,
    SessionInfo,
    TopicReport,
    UserInput,
)


def test_scored_dimension_bounds():
    with pytest.raises(ValidationError):
        ScoredDimension(score=0, reasoning="x")
    with pytest.raises(ValidationError):
        ScoredDimension(score=5.5, reasoning="x")
    assert ScoredDimension(score=1, reasoning="x").score == 1


def test_paper_minimal():
    paper = Paper(paper_id="abc123", title="t", abstract="a", source_tier="B")
    assert paper.authors == []
    assert paper.venue is None
    assert paper.year is None
    assert paper.doi is None
    assert paper.arxiv_id is None
    assert paper.citations == 0
    assert paper.tldr is None
    assert paper.source_tier == "B"


def test_paper_source_tier_defaults_to_c():
    assert Paper(paper_id="abc123", title="t", abstract="a").source_tier == "C"


def test_time_window_accepts_json_list():
    card = IntentCard(core_question="q", key_concepts=["a"], search_query="s", time_window=[2021, 2026])
    assert card.time_window == (2021, 2026)
    assert isinstance(card.time_window, tuple)
    with pytest.raises(ValidationError):
        IntentCard(core_question="q", key_concepts=["a"], search_query="s", time_window=[2021])


def test_evidence_status_literal():
    with pytest.raises(ValidationError):
        EvidenceItem(stage="path_gen", claim="c", paper_id="p", verification_status="maybe")
    ok = EvidenceItem(stage="path_gen", claim="c", paper_id="p", verification_status="verified")
    assert ok.verification_status == "verified"
    assert ok.quote is None
    assert ok.source_tier is None
    assert ok.confidence is None


def test_timeline_coerces_int_keys():
    view = LandscapeView(clusters=[], landmarks=[], timeline={"2024": 10}, saturation_level="low")
    assert list(view.timeline.keys()) == [2024]
    assert isinstance(next(iter(view.timeline)), int)
    assert view.warnings == []


def test_saturation_level_literal():
    with pytest.raises(ValidationError):
        LandscapeView(clusters=[], landmarks=[], timeline={}, saturation_level="extreme")


def test_llm_call_record_defaults():
    record = LlmCallRecord(node="intent", tier="default", provider="glm", model="glm-4-plus", attempts=1, latency_ms=120)
    assert record.schema_valid_first_try is True
    assert record.prompt_tokens is None
    assert record.completion_tokens is None


def test_candidate_path_nested_dimension():
    path = CandidatePath(
        path_id="p1",
        title="t",
        research_question="q",
        approach="a",
        novelty={"score": 4, "reasoning": "n"},
        feasibility={"score": 3, "reasoning": "f"},
    )
    assert isinstance(path.novelty, ScoredDimension)
    assert isinstance(path.feasibility, ScoredDimension)
    assert path.novelty.score == 4.0
    assert path.feasibility.reasoning == "f"


def test_comparison_matrix_nested_models():
    matrix = ComparisonMatrix(
        paths=[
            {
                "path_id": "p1",
                "impact": {"score": 4, "reasoning": "i"},
                "risk": {"score": 2, "reasoning": "r"},
                "weighted_score": 3.9,
                "dimension_confidence": {"novelty": 0.8},
            }
        ],
        conflicts=[{"path_a": "p1", "path_b": "p2", "description": "d"}],
        weights={"novelty": 0.25},
    )
    assert matrix.paths[0].impact.score == 4.0
    assert isinstance(matrix.paths[0].risk, ScoredDimension)
    assert matrix.conflicts[0].path_b == "p2"
    assert matrix.weights == {"novelty": 0.25}


def test_user_input_defaults():
    ui = UserInput(research_idea="r", field="NLP")
    assert ui.timeframe is None
    assert ui.resource_constraints == []
    ui.resource_constraints.append("1 semester")
    # 默认 list 不能在实例间共享，否则一个会话的约束会泄漏到另一个会话
    assert UserInput(research_idea="r", field="NLP").resource_constraints == []


def test_session_info_nested_user_input():
    info = SessionInfo(
        session_id="s1",
        status="completed",
        user_input={"research_idea": "r", "field": "NLP"},
        report_path=None,
        created_at="2026-11-27T00:00:00",
    )
    assert isinstance(info.user_input, UserInput)
    assert info.report_path is None
    none_input = SessionInfo(session_id="s2", status="created", user_input=None, report_path=None, created_at="x")
    assert none_input.user_input is None


def test_topic_report_json_roundtrip():
    report = TopicReport(
        session_id="s1",
        user_input={"research_idea": "r", "field": "NLP", "timeframe": "1 semester"},
        intent_card={
            "core_question": "q",
            "key_concepts": ["a"],
            "search_query": "s",
            "time_window": [2021, 2026],
        },
        landscape={
            "clusters": [
                {
                    "cluster_id": 0,
                    "name": "c",
                    "description": "d",
                    "paper_ids": ["p1"],
                    "representative_ids": ["p1"],
                }
            ],
            "landmarks": ["p1"],
            "timeline": {"2024": 10},
            "saturation_level": "medium",
        },
        matrix={
            "paths": [
                {
                    "path_id": "p1",
                    "impact": {"score": 4, "reasoning": "i"},
                    "risk": {"score": 2, "reasoning": "r"},
                    "weighted_score": 3.9,
                    "dimension_confidence": {"impact": 0.9},
                }
            ],
            "weights": {"novelty": 0.25},
        },
        paths=[
            {
                "path_id": "p1",
                "title": "t",
                "research_question": "q",
                "approach": "a",
                "novelty": {"score": 4, "reasoning": "n"},
                "feasibility": {"score": 3, "reasoning": "f"},
            }
        ],
        analyses=[{"path_id": "p1", "recommended_approach": "x", "timeline_estimate": "3 months", "potential_risks": ["r"]}],
        evidence=[{"stage": "path_gen", "claim": "c", "paper_id": "p1", "verification_status": "verified"}],
    )
    restored = TopicReport.model_validate_json(report.model_dump_json())
    assert restored == report
    assert restored.intent_card.time_window == (2021, 2026)
    assert list(restored.landscape.timeline.keys()) == [2024]
    assert restored.evidence[0].verification_status == "verified"
    assert restored.warnings == []
