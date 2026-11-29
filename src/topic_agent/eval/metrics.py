"""评估指标（spec §4.8）：全部程序化计算，输入是终态 state、evidence 行与 golden case，纯函数无 IO。

分母为空时的约定："越高越好"的比例取 1.0（json_schema_validity / citation_verify_rate / concept_coverage /
must_find_recall），"越低越好"的取 0.0（hallucination_rate）；claim_support_rate 在没有 claim 时取 0.0——
没有 claim 就谈不上有支撑。task_completion 只看 6 个 Stage 的产出是否齐全。
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict

from topic_agent.schemas import EvidenceItem, UserInput
from topic_agent.verify import CITATION_RE

GOLDEN_DIR = Path(__file__).parent / "golden"

MIN_PATHS = 3
MAX_PATHS = 5

Metrics = dict[str, float | str | int]

METRIC_COLUMNS: tuple[str, ...] = (
    "task_completion",
    "json_schema_validity",
    "citation_verify_rate",
    "hallucination_rate",
    "claim_support_rate",
    "path_count",
    "path_distinctness",
    "concept_coverage",
    "must_find_recall",
    "retrieved_paper_count",
    "latency_total_s",
    "llm_call_count",
    "provider",
    "model",
)

__all__ = [
    "GOLDEN_DIR",
    "METRIC_COLUMNS",
    "MAX_PATHS",
    "MIN_PATHS",
    "Expected",
    "GoldenCase",
    "Metrics",
    "collect_claims",
    "compute_metrics",
    "format_table",
    "load_golden_cases",
]


class Expected(BaseModel):
    """golden case 的期望：意图卡应覆盖的关键概念、检索集必须出现的标题关键词、检索集最少篇数。"""

    model_config = ConfigDict(extra="forbid")

    key_concepts: list[str]
    must_find_title_keywords: list[str]
    min_papers: int


class GoldenCase(BaseModel):
    """一个评估用例；``query`` 即 Stage 1 的 ``UserInput``。未知字段直接报错，避免手改 JSON 时静默丢字段。"""

    model_config = ConfigDict(extra="forbid")

    case_id: str
    query: UserInput
    expected: Expected
    difficulty: str


def load_golden_cases() -> list[GoldenCase]:
    """读取包内 ``golden/*.json``，按 case_id 排序。"""
    cases = [GoldenCase.model_validate_json(path.read_text(encoding="utf-8")) for path in GOLDEN_DIR.glob("*.json")]
    return sorted(cases, key=lambda case: case.case_id)


def _field(obj: Any, name: str) -> Any:
    """Pydantic 模型取属性，dict 取键（state 从 JSON 读回时是 dict）。"""
    if isinstance(obj, BaseModel):
        return getattr(obj, name)
    return obj[name]


def _ratio(hit: int, total: int, when_empty: float) -> float:
    return hit / total if total else when_empty


def collect_claims(state: dict) -> list[tuple[str, str]]:
    """(stage, claim) 全集，与各节点写入 evidence 的 claim 口径一致（spec §4.6）。

    顺序：path_gen 每条路径的 novelty.reasoning / feasibility.reasoning / research_question →
    compare 每处冲突说明 → report 每条分析的 recommended_approach / timeline_estimate / 每条潜在风险。
    """
    claims: list[tuple[str, str]] = []
    for path in state.get("paths") or []:
        claims.append(("path_gen", _field(_field(path, "novelty"), "reasoning")))
        claims.append(("path_gen", _field(_field(path, "feasibility"), "reasoning")))
        claims.append(("path_gen", _field(path, "research_question")))
    matrix = state.get("matrix")
    for conflict in (_field(matrix, "conflicts") if matrix else []) or []:
        claims.append(("compare", _field(conflict, "description")))
    for analysis in state.get("analyses") or []:
        claims.append(("report", _field(analysis, "recommended_approach")))
        claims.append(("report", _field(analysis, "timeline_estimate")))
        claims.extend(("report", risk) for risk in _field(analysis, "potential_risks"))
    return claims


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    norm = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    return dot / norm if norm else 0.0


def _min_cosine_distance(vectors: list[list[float]]) -> float:
    """两两余弦距离（1 - 余弦相似度）的最小值；不足 2 条时没有"路径间"可言，取 1.0。"""
    if len(vectors) < 2:
        return 1.0
    distances = (1.0 - _cosine(a, b) for i, a in enumerate(vectors) for b in vectors[i + 1 :])
    return max(0.0, min(distances))


def compute_metrics(
    state: dict,
    evidence: list[EvidenceItem],
    golden: GoldenCase,
    papers_titles: dict[str, str],
    path_vectors: list[list[float]] | None = None,
) -> Metrics:
    """按 spec §4.8 计算全部指标。

    ``path_vectors`` 为 None 时 path_distinctness 取 1.0；``latency_total_s`` 恒为 0.0，由 run_eval 回填实际耗时。
    """
    llm_calls = state.get("llm_calls") or []
    claims = collect_claims(state)

    verified = sum(item.verification_status == "verified" for item in evidence)
    distinct_claims = {(item.stage, item.claim) for item in evidence}
    tainted_claims = {
        (item.stage, item.claim) for item in evidence if item.verification_status == "unverified"
    }
    supported = sum(CITATION_RE.search(claim) is not None for _, claim in claims)

    card = state.get("intent_card")
    card_text = (
        " ".join([*_field(card, "key_concepts"), _field(card, "search_query"), _field(card, "core_question")]).lower()
        if card
        else ""
    )
    concepts = golden.expected.key_concepts
    titles = [title.lower() for title in papers_titles.values()]
    keywords = golden.expected.must_find_title_keywords

    paths = state.get("paths") or []
    complete = (
        bool(card)
        and bool(state.get("retrieved_paper_ids"))
        and bool(state.get("landscape"))
        and MIN_PATHS <= len(paths) <= MAX_PATHS
        and bool(state.get("matrix"))
        and bool(state.get("analyses"))
        and bool(state.get("report_path"))
    )
    first = llm_calls[0] if llm_calls else None

    return {
        "task_completion": 1.0 if complete else 0.0,
        "json_schema_validity": _ratio(
            sum(bool(_field(call, "schema_valid_first_try")) for call in llm_calls), len(llm_calls), 1.0
        ),
        "citation_verify_rate": _ratio(verified, len(evidence), 1.0),
        "hallucination_rate": _ratio(len(tainted_claims), len(distinct_claims), 0.0),
        "claim_support_rate": _ratio(supported, len(claims), 0.0),
        "path_count": len(paths),
        "path_distinctness": _min_cosine_distance(path_vectors) if path_vectors else 1.0,
        "concept_coverage": _ratio(sum(concept.lower() in card_text for concept in concepts), len(concepts), 1.0),
        "must_find_recall": _ratio(
            sum(any(keyword.lower() in title for title in titles) for keyword in keywords), len(keywords), 1.0
        ),
        "retrieved_paper_count": len(state.get("retrieved_paper_ids") or []),
        "latency_total_s": 0.0,
        "llm_call_count": len(llm_calls),
        "provider": str(_field(first, "provider") or "") if first else "",
        "model": str(_field(first, "model") or "") if first else "",
    }


def _cell(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        return repr(round(value, 4))
    if isinstance(value, dict | list):
        value = json.dumps(value, ensure_ascii=False, default=str)
    return str(value).replace("|", "\\|").replace("\n", " ")


def format_table(rows: list[dict]) -> str:
    """Markdown 表格：首列 case_id，其余按 METRIC_COLUMNS 排列，行内多出的键（如 error）排在最后；缺失留空。"""
    columns = ["case_id", *METRIC_COLUMNS]
    columns.extend(key for row in rows for key in row if key not in columns)
    lines = ["| " + " | ".join(columns) + " |", "|" + "|".join("---" for _ in columns) + "|"]
    lines.extend("| " + " | ".join(_cell(row.get(column)) for column in columns) + " |" for row in rows)
    return "\n".join(lines)
