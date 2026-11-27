"""全部 Pydantic 模型：Workflow state、各 Stage 产出、证据链与审计记录的共享词汇表（纯声明，无逻辑）。

类名、字段名与顺序是后续 repository / 节点 / 报告 / 评估任务的共同契约，不要随意改动。
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

__all__ = [
    "UserInput",
    "IntentCard",
    "Paper",
    "ScoredDimension",
    "TopicCluster",
    "LandscapeView",
    "CandidatePath",
    "Conflict",
    "PathComparison",
    "ComparisonMatrix",
    "DeepAnalysis",
    "EvidenceItem",
    "TopicReport",
    "LlmCallRecord",
    "SessionInfo",
]


class UserInput(BaseModel):
    """用户原始输入：研究想法、领域、时间与资源约束（Stage 1 的输入）。"""

    research_idea: str
    field: str
    timeframe: str | None = None
    resource_constraints: list[str] = []


class IntentCard(BaseModel):
    """Stage 1 产出：LLM 把用户输入结构化成的意图卡；time_window 为 (起始年, 结束年)。"""

    core_question: str
    key_concepts: list[str]
    search_query: str
    time_window: tuple[int, int]
    ambiguity_notes: list[str] = []


class Paper(BaseModel):
    """一篇文献的元数据（MVP 仅存摘要）；source_tier 为来源分级 A-D，由 Stage 2 的 tier 规则决定。"""

    paper_id: str
    title: str
    abstract: str
    authors: list[str] = []
    venue: str | None = None
    year: int | None = None
    doi: str | None = None
    arxiv_id: str | None = None
    citations: int = 0
    tldr: str | None = None
    # tier 规则的兜底值（有 DOI 无 arXiv → B，有 arXiv → D，其余 C）
    source_tier: str = "C"


class ScoredDimension(BaseModel):
    """一个评分维度：1-5 分 + 推理理由（理由中应带 `[paper_id]` 引用）。"""

    score: float = Field(ge=1, le=5)
    reasoning: str


class TopicCluster(BaseModel):
    """全景中的一个主题簇：名称、描述与成员文献。"""

    cluster_id: int
    name: str
    description: str
    paper_ids: list[str]
    representative_ids: list[str]


class LandscapeView(BaseModel):
    """Stage 3 产出：方向全景（主题簇、地标文献、年份时间线、饱和度）。"""

    clusters: list[TopicCluster]
    landmarks: list[str]
    timeline: dict[int, int]
    saturation_level: Literal["low", "medium", "high"]
    warnings: list[str] = []


class CandidatePath(BaseModel):
    """Stage 4 产出的一条候选研究路径。"""

    path_id: str
    title: str
    research_question: str
    approach: str
    novelty: ScoredDimension
    feasibility: ScoredDimension


class Conflict(BaseModel):
    """两条候选路径之间的一处矛盾 / 张力。"""

    path_a: str
    path_b: str
    description: str


class PathComparison(BaseModel):
    """Stage 5 对一条路径的多维评分与加权分。"""

    path_id: str
    impact: ScoredDimension
    risk: ScoredDimension
    weighted_score: float
    dimension_confidence: dict[str, float]


class ComparisonMatrix(BaseModel):
    """Stage 5 产出：全部路径的对比矩阵、路径间冲突与维度权重。"""

    paths: list[PathComparison]
    conflicts: list[Conflict] = []
    weights: dict[str, float]


class DeepAnalysis(BaseModel):
    """Stage 6 对选中路径的深度分析：推荐做法、时间估计与潜在风险。"""

    path_id: str
    recommended_approach: str
    timeline_estimate: str
    potential_risks: list[str]


class EvidenceItem(BaseModel):
    """一条 (claim, paper_id) 证据；verification_status 由程序（verify.py）而非 LLM 决定。"""

    stage: str
    claim: str
    paper_id: str
    quote: str | None = None
    source_tier: str | None = None
    confidence: float | None = None
    verification_status: Literal["verified", "unverified"]


class TopicReport(BaseModel):
    """Stage 6 最终报告的完整数据，是 JSONB 持久化与 Markdown 渲染的共同来源。"""

    session_id: str
    user_input: UserInput
    intent_card: IntentCard
    landscape: LandscapeView
    matrix: ComparisonMatrix
    paths: list[CandidatePath]
    analyses: list[DeepAnalysis]
    evidence: list[EvidenceItem]
    warnings: list[str] = []


class LlmCallRecord(BaseModel):
    """一次 LLM 调用的审计记录（节点、模型档位、重试次数、延迟、token），供评估统计。"""

    node: str
    tier: str
    provider: str
    model: str
    attempts: int
    latency_ms: int
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    schema_valid_first_try: bool = True


class SessionInfo(BaseModel):
    """会话列表 / 详情用的摘要信息；user_input 与 report_path 在对应阶段完成前为 None。"""

    session_id: str
    status: str
    user_input: UserInput | None
    report_path: str | None
    created_at: str
