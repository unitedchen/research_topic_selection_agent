"""Stage 5 比较收敛节点：LLM 补打 impact / risk、检测路径间冲突、按权重合成对比矩阵（spec §4.5 Stage 5）。

novelty / feasibility 沿用 Stage 4 的评分；本阶段只让 LLM 评 impact 与 risk 并自评置信度，
冲突说明里的 ``[paper_id]`` 经 verify.py 验证后写入 evidence（stage = "compare"）。
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel

from topic_agent.graph.nodes import NodeFn
from topic_agent.llm import structured
from topic_agent.logging_setup import logged_node
from topic_agent.repository import Repository
from topic_agent.schemas import (
    CandidatePath,
    ComparisonMatrix,
    Conflict,
    IntentCard,
    PathComparison,
    ScoredDimension,
    UserInput,
)
from topic_agent.verify import build_evidence

WEIGHTS = {"novelty": 0.25, "feasibility": 0.30, "impact": 0.25, "risk": 0.20}
CONFLICT_PENALTY = 0.7
DEFAULT_SCORE = 3.0
DEFAULT_CONFIDENCE = 0.3
DEFAULT_REASONING = "LLM 未返回评分，取默认值"

COMPARE_SYSTEM_PROMPT = """你是科研选题助手，负责对候选研究路径做比较收敛。
对输入的每一条路径打两个维度的分，并为每个维度给出自评置信度：
- impact：该路径若成功，对领域的影响有多大。1-5 分，越高影响越大。
- risk：该路径失败、做不出来或价值被高估的可能性。1-5 分，越高越危险。
- confidence：对 impact 与 risk 两个评分各给一个 0-1 的置信度，键分别为 "impact" 与 "risk"。
评分理由（reasoning）中如需引用文献，用方括号包裹 paper_id，如 [abc123]，且只能引用输入中出现的 paper_id。
必须对输入中的每一条路径都返回一条 PathScores，path_id 原样照抄；不要遗漏，也不要输出输入中不存在的路径。"""

CONFLICT_SYSTEM_PROMPT = """你是科研选题助手，负责检查候选研究路径之间是否存在矛盾。
阅读全部路径的评分理由，找出两两矛盾的路径对：例如对同一文献做出相反解读、对同一方法的可行性判断相反、
研究问题互斥或资源假设冲突。"只是不同"不算矛盾。
对每一对矛盾输出 path_a、path_b（原样照抄输入中的 path_id）与 description（一句话说明矛盾所在，可带 [paper_id] 引用）。
没有矛盾则 conflicts 返回空列表；不要输出输入中不存在的 path_id。"""


class PathScores(BaseModel):
    """LLM 对一条路径的 impact / risk 评分及各维自评置信度。"""

    path_id: str
    impact: ScoredDimension
    risk: ScoredDimension
    confidence: dict[str, float] = {}


class CompareBatch(BaseModel):
    scores: list[PathScores]


class ConflictBatch(BaseModel):
    conflicts: list[Conflict]


def _format_constraints(user_input: UserInput, intent_card: IntentCard) -> str:
    constraints = "、".join(user_input.resource_constraints)
    return "\n".join(
        [
            f"研究想法：{user_input.research_idea}",
            f"领域：{user_input.field}",
            f"核心问题：{intent_card.core_question}",
            f"时间约束：{user_input.timeframe or '未给出'}",
            f"资源约束：{constraints or '无'}",
        ]
    )


def _format_paths(paths: list[CandidatePath]) -> str:
    lines: list[str] = []
    for path in paths:
        lines.extend(
            [
                f"- {path.path_id}：{path.title}",
                f"  研究问题：{path.research_question}",
                f"  方法：{path.approach}",
                f"  新颖性理由：{path.novelty.reasoning}",
                f"  可行性理由：{path.feasibility.reasoning}",
            ]
        )
    return "\n".join(lines)


def _weighted_score(path: CandidatePath, impact: float, risk: float) -> float:
    return (
        WEIGHTS["novelty"] * path.novelty.score
        + WEIGHTS["feasibility"] * path.feasibility.score
        + WEIGHTS["impact"] * impact
        + WEIGHTS["risk"] * (6 - risk)
    )


def _compare_path(path: CandidatePath, scores: PathScores | None, in_conflict: bool) -> PathComparison:
    if scores is None:
        impact = risk = ScoredDimension(score=DEFAULT_SCORE, reasoning=DEFAULT_REASONING)
        confidence = {"impact": DEFAULT_CONFIDENCE, "risk": DEFAULT_CONFIDENCE}
    else:
        impact, risk = scores.impact, scores.risk
        confidence = {
            "impact": scores.confidence.get("impact", DEFAULT_CONFIDENCE),
            "risk": scores.confidence.get("risk", DEFAULT_CONFIDENCE),
        }
    dimension_confidence = {"novelty": 1.0, "feasibility": 1.0, **confidence}
    if in_conflict:
        dimension_confidence = {key: value * CONFLICT_PENALTY for key, value in dimension_confidence.items()}
    return PathComparison(
        path_id=path.path_id,
        impact=impact,
        risk=risk,
        weighted_score=_weighted_score(path, impact.score, risk.score),
        dimension_confidence=dimension_confidence,
    )


def build_compare_node(repo: Repository, chat: Any) -> NodeFn:
    @logged_node
    def compare_node(state: dict) -> dict:
        paths: list[CandidatePath] = state["paths"]
        path_ids = {path.path_id for path in paths}
        constraints = _format_constraints(state["user_input"], state["intent_card"])
        path_text = _format_paths(paths)

        batch, record = structured(
            chat,
            CompareBatch,
            COMPARE_SYSTEM_PROMPT,
            f"用户约束：\n{constraints}\n\n候选路径：\n{path_text}\n\n请对每条路径打分。",
            node="compare",
            tier="reasoning",
        )
        conflict_batch, conflict_record = structured(
            chat,
            ConflictBatch,
            CONFLICT_SYSTEM_PROMPT,
            f"候选路径：\n{path_text}\n\n请找出互相矛盾的路径对。",
            node="compare_conflicts",
            tier="reasoning",
        )

        conflicts = [c for c in conflict_batch.conflicts if c.path_a in path_ids and c.path_b in path_ids]
        conflict_ids = {c.path_a for c in conflicts} | {c.path_b for c in conflicts}

        paper_ids = repo.get_session_paper_ids(state["session_id"])
        papers = {paper.paper_id: paper for paper in repo.get_papers(paper_ids)}
        evidence = build_evidence("compare", [c.description for c in conflicts], set(paper_ids), papers)
        repo.save_evidence(state["session_id"], evidence)

        scores_by_id = {scores.path_id: scores for scores in batch.scores if scores.path_id in path_ids}
        comparisons = [_compare_path(path, scores_by_id.get(path.path_id), path.path_id in conflict_ids) for path in paths]
        comparisons.sort(key=lambda item: item.weighted_score, reverse=True)

        matrix = ComparisonMatrix(paths=comparisons, conflicts=conflicts, weights=dict(WEIGHTS))
        return {"matrix": matrix, "llm_calls": [record, conflict_record]}

    return compare_node


__all__ = [
    "COMPARE_SYSTEM_PROMPT",
    "CONFLICT_SYSTEM_PROMPT",
    "WEIGHTS",
    "CompareBatch",
    "ConflictBatch",
    "PathScores",
    "build_compare_node",
]
