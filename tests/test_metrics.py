"""评估指标单元测试（spec §4.8）：手工构造 state / evidence / golden，断言精确值；不依赖 PG / 网络 / cli。"""

from __future__ import annotations

import math
from typing import Any

import pytest
from pydantic import ValidationError

from tests.fakes import pad_vec
from topic_agent.eval.metrics import (
    METRIC_COLUMNS,
    Expected,
    GoldenCase,
    collect_claims,
    compute_metrics,
    load_golden_cases,
)
from topic_agent.schemas import (
    CandidatePath,
    ComparisonMatrix,
    Conflict,
    DeepAnalysis,
    EvidenceItem,
    IntentCard,
    LandscapeView,
    LlmCallRecord,
    PathComparison,
    ScoredDimension,
    UserInput,
)


# ---------- 工厂 ----------


def _dimension(reasoning: str, score: float = 3.5) -> ScoredDimension:
    return ScoredDimension(score=score, reasoning=reasoning)


def _path(n: int, novelty: str, feasibility: str, question: str) -> CandidatePath:
    return CandidatePath(
        path_id=f"P{n}",
        title=f"路径 {n}",
        research_question=question,
        approach=f"技术路线 {n}",
        novelty=_dimension(novelty),
        feasibility=_dimension(feasibility, 4.0),
    )


def _comparison(path_id: str) -> PathComparison:
    return PathComparison(
        path_id=path_id,
        impact=_dimension("影响大", 4.0),
        risk=_dimension("风险低", 2.0),
        weighted_score=4.0,
        dimension_confidence={"impact": 0.9, "risk": 0.8},
    )


def _analysis(path_id: str, approach: str, timeline: str, risks: list[str]) -> DeepAnalysis:
    return DeepAnalysis(
        path_id=path_id, recommended_approach=approach, timeline_estimate=timeline, potential_risks=risks
    )


def _record(first_try: bool) -> LlmCallRecord:
    return LlmCallRecord(
        node="intent",
        tier="default",
        provider="fake",
        model="fake-model",
        attempts=1 if first_try else 2,
        latency_ms=1,
        schema_valid_first_try=first_try,
    )


def _evidence(n: int, status: str = "verified", stage: str = "path_gen") -> EvidenceItem:
    return EvidenceItem(stage=stage, claim=f"claim {n}", paper_id=f"p{n}", verification_status=status)


def _golden(key_concepts: list[str] | None = None, must_find: list[str] | None = None) -> GoldenCase:
    return GoldenCase(
        case_id="case_x",
        query=UserInput(research_idea="x", field="NLP"),
        expected=Expected(
            key_concepts=key_concepts or [], must_find_title_keywords=must_find or [], min_papers=1
        ),
        difficulty="medium",
    )


def _complete_state(**overrides: Any) -> dict:
    """6 个 Stage 产出齐全的终态：3 条路径、1 处冲突、1 条含 2 个风险的分析。"""
    paths = [_path(i + 1, f"新颖 [p{i}]", f"可行 [p{i}]", f"问题 [p{i}]") for i in range(3)]
    state: dict = {
        "session_id": "s1",
        "user_input": UserInput(research_idea="x", field="NLP"),
        "intent_card": IntentCard(
            core_question="How to detect hallucinations?",
            key_concepts=["hallucination", "detection"],
            search_query="LLM hallucination detection",
            time_window=(2021, 2026),
        ),
        "retrieved_paper_ids": ["p0", "p1", "p2"],
        "landscape": LandscapeView(clusters=[], landmarks=["p0"], timeline={}, saturation_level="low"),
        "paths": paths,
        "matrix": ComparisonMatrix(
            paths=[_comparison(path.path_id) for path in paths],
            conflicts=[Conflict(path_a="P1", path_b="P2", description="两条路径对同一文献的解读相反 [p1]")],
            weights={"novelty": 0.25},
        ),
        "selected_path_ids": ["P1"],
        "analyses": [_analysis("P1", "推荐做法 [p1]", "1 semester", ["风险一 [p2]", "风险二"])],
        "report_path": "reports/s1.md",
        "warnings": [],
        "llm_calls": [_record(True)],
    }
    state.update(overrides)
    return state


# ---------- 指标 ----------


def test_citation_verify_rate_and_hallucination():
    # state 共 10 条 claim（2 条路径 × 3 + 2 处冲突 + 1 条分析 × 2），只有时间估计不带 [paper_id]
    paths = [
        _path(1, "新颖：无先例 [p1]", "可行：4xA100 足够 [p2]", "问题：如何无监督检测？ [p3]"),
        _path(2, "新颖：角度不同 [p1]", "可行：算力充足 [p2]", "问题：能否泛化？ [p4]"),
    ]
    matrix = ComparisonMatrix(
        paths=[_comparison("P1"), _comparison("P2")],
        conflicts=[
            Conflict(path_a="P1", path_b="P2", description="对同一文献的解读相反 [p1]"),
            Conflict(path_a="P1", path_b="P2", description="资源假设冲突 [p5]"),
        ],
        weights={"novelty": 0.25},
    )
    analyses = [_analysis("P1", "推荐做法 [p1]", "1 semester", [])]
    state = _complete_state(paths=paths, matrix=matrix, analyses=analyses)
    # evidence 独立构造：10 条不同 claim 各 1 个引用对，最后 2 条 unverified
    evidence = [_evidence(i, "verified" if i <= 8 else "unverified") for i in range(1, 11)]

    metrics = compute_metrics(state, evidence, _golden(), {})

    assert metrics["citation_verify_rate"] == 0.80
    assert metrics["hallucination_rate"] == 0.20
    assert metrics["claim_support_rate"] == 0.9


def test_json_schema_validity_from_llm_calls():
    calls = [_record(True), _record(True), _record(False), _record(True)]

    metrics = compute_metrics(_complete_state(llm_calls=calls), [], _golden(), {})

    assert metrics["json_schema_validity"] == 0.75
    assert metrics["llm_call_count"] == 4
    assert metrics["provider"] == "fake"
    assert metrics["model"] == "fake-model"

    empty = compute_metrics(_complete_state(llm_calls=[]), [], _golden(), {})
    assert empty["json_schema_validity"] == 1.0
    assert empty["llm_call_count"] == 0
    assert empty["provider"] == ""
    assert empty["model"] == ""


def test_concept_coverage_and_must_find_recall():
    golden = _golden(
        key_concepts=["hallucination", "DETECTION", "chain-of-verification"],
        must_find=["selfcheckgrep", "POPE", "chain-of-verification"],
    )
    titles = {
        "p1": "SelfCheckGrep: Leveraging LLM Reasoning for Hallucination Detection",
        "p2": "Chain-of-Verification Reduces Hallucination in Large Language Models",
    }

    metrics = compute_metrics(_complete_state(), [], golden, titles)

    # "hallucination" 命中 key_concepts、"detection" 命中检索式（大小写不敏感），第三个未出现 → 2/3
    assert metrics["concept_coverage"] == pytest.approx(2 / 3)
    # "selfcheckgrep"、"chain-of-verification" 命中标题（大小写不敏感），"POPE" 未命中 → 2/3
    assert metrics["must_find_recall"] == pytest.approx(2 / 3)

    assert compute_metrics(_complete_state(intent_card=None), [], golden, titles)["concept_coverage"] == 0.0
    assert compute_metrics(_complete_state(), [], golden, {})["must_find_recall"] == 0.0
    # 期望为空视为全部覆盖
    assert compute_metrics({}, [], _golden(), {})["concept_coverage"] == 1.0
    assert compute_metrics({}, [], _golden(), {})["must_find_recall"] == 1.0


def test_path_count_and_distinctness():
    state = _complete_state()
    assert compute_metrics(state, [], _golden(), {})["path_count"] == 3
    # 未给向量 / 不足 2 条 → 1.0
    assert compute_metrics(state, [], _golden(), {})["path_distinctness"] == 1.0
    assert compute_metrics(state, [], _golden(), {}, [pad_vec(1, 0)])["path_distinctness"] == 1.0

    # 两两余弦距离为 1.0、1-1/√2、1-1/√2，最小值 1-1/√2
    vectors = [pad_vec(1, 0), pad_vec(0, 1), pad_vec(1, 1)]
    metrics = compute_metrics(state, [], _golden(), {}, vectors)
    assert metrics["path_distinctness"] == pytest.approx(1 - 1 / math.sqrt(2))
    # 两条完全相同的路径 → 0.0
    assert compute_metrics(state, [], _golden(), {}, [pad_vec(1, 0), pad_vec(1, 0)])["path_distinctness"] == 0.0


def test_task_completion_detects_missing_stage():
    assert compute_metrics(_complete_state(), [], _golden(), {})["task_completion"] == 1.0

    two_paths = [_path(1, "a [p1]", "b [p1]", "c [p1]"), _path(2, "d [p2]", "e [p2]", "f [p2]")]
    broken = {
        "缺 matrix": {"matrix": None},
        "只有 2 条路径": {"paths": two_paths},
        "缺报告": {"report_path": None},
        "无深度分析": {"analyses": []},
        "检索集为空": {"retrieved_paper_ids": []},
        "缺意图卡": {"intent_card": None},
        "缺全景": {"landscape": None},
    }
    for label, override in broken.items():
        assert compute_metrics(_complete_state(**override), [], _golden(), {})["task_completion"] == 0.0, label
    assert compute_metrics({}, [], _golden(), {})["task_completion"] == 0.0


def test_collect_claims_covers_three_stages():
    assert collect_claims(_complete_state()) == [
        ("path_gen", "新颖 [p0]"),
        ("path_gen", "可行 [p0]"),
        ("path_gen", "问题 [p0]"),
        ("path_gen", "新颖 [p1]"),
        ("path_gen", "可行 [p1]"),
        ("path_gen", "问题 [p1]"),
        ("path_gen", "新颖 [p2]"),
        ("path_gen", "可行 [p2]"),
        ("path_gen", "问题 [p2]"),
        ("compare", "两条路径对同一文献的解读相反 [p1]"),
        ("report", "推荐做法 [p1]"),
        ("report", "1 semester"),
        ("report", "风险一 [p2]"),
        ("report", "风险二"),
    ]
    assert collect_claims({}) == []
    # dict 形态的 state（如从 JSON 读回）同样可用
    dumped = _path(1, "a [p1]", "b [p1]", "c [p1]").model_dump()
    assert collect_claims({"paths": [dumped]}) == [("path_gen", "a [p1]"), ("path_gen", "b [p1]"), ("path_gen", "c [p1]")]


def test_compute_metrics_handles_empty_inputs():
    metrics = compute_metrics({}, [], _golden(), {})

    assert set(metrics) == set(METRIC_COLUMNS)
    assert metrics == {
        "task_completion": 0.0,
        "json_schema_validity": 1.0,
        "citation_verify_rate": 1.0,
        "hallucination_rate": 0.0,
        "claim_support_rate": 0.0,
        "path_count": 0,
        "path_distinctness": 1.0,
        "concept_coverage": 1.0,
        "must_find_recall": 1.0,
        "retrieved_paper_count": 0,
        "latency_total_s": 0.0,
        "llm_call_count": 0,
        "provider": "",
        "model": "",
    }
    assert compute_metrics(_complete_state(), [], _golden(), {})["retrieved_paper_count"] == 3


# ---------- golden cases ----------


def test_load_golden_cases_sorted_and_valid():
    cases = load_golden_cases()

    assert [case.case_id for case in cases] == ["case_001", "case_002", "case_003"]
    assert [(case.query.field, case.difficulty) for case in cases] == [("NLP", "medium"), ("LLM", "easy"), ("CV/NLP", "hard")]
    assert all(isinstance(case.query, UserInput) and case.query.research_idea for case in cases)
    assert all(case.query.timeframe == "1 semester" for case in cases)
    assert all(case.expected.min_papers >= 1 for case in cases)
    assert cases[0].expected.key_concepts == ["hallucination", "detection"]
    assert cases[0].expected.must_find_title_keywords == ["SelfCheckGrep", "Chain-of-Verification"]
    assert cases[1].expected.key_concepts == ["parameter-efficient", "fine-tuning"]
    assert cases[2].expected.key_concepts == ["multimodal", "hallucination"]


def test_golden_case_rejects_unknown_fields():
    # spec §4.8 旧格式把 timeframe 放在 constraints 下；UserInput 默认忽略未知字段，这里要求显式报错而不是静默丢失
    payload = _golden().model_dump()
    payload["constraints"] = {"timeframe": "1 semester"}

    with pytest.raises(ValidationError):
        GoldenCase.model_validate(payload)
