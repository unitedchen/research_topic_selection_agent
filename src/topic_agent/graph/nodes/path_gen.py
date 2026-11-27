"""Stage 4 路径生成节点（spec §4.5 Stage 4）。

顺序固定为"先验证再裁剪"：LLM 产出的每一批路径，其 claim 先经验证写入 evidence，之后才做程序化新颖度、
近似去重与数量收敛——被去重或截断丢弃的路径同样留下证据行，报告里不会出现未标注的无效引用（反目标 1）。
"""

from __future__ import annotations

import math
import re
from typing import Any

from pydantic import BaseModel

from topic_agent.embedding import EmbeddingClient
from topic_agent.graph.nodes import NodeFn
from topic_agent.llm import structured
from topic_agent.logging_setup import log_event, logged_node
from topic_agent.repository import Repository
from topic_agent.schemas import CandidatePath, IntentCard, LandscapeView, LlmCallRecord, Paper, TopicCluster, UserInput
from topic_agent.verify import build_evidence

STAGE = "path_gen"
TARGET_PATHS = 4
MIN_PATHS = 3
MAX_PATHS = 5
NEAREST_K = 5
REPRESENTATIVES_PER_CLUSTER = 5
ABSTRACT_CHARS = 200
_SCORE_MIN = 1.0
_SCORE_MAX = 5.0

PATH_GEN_SYSTEM_PROMPT = """你是科研选题助手，负责从给定的方向全景中提出 {target} 条彼此不同的候选研究路径，输出 PathBatch。

每条路径（CandidatePath）的字段：
- path_id：唯一编号，形如 P1、P2……
- title：一句话的路径名称。
- research_question：这条路径要回答的研究问题。
- approach：建议的技术路线，一到两句话。
- novelty：score 为 1-5 的新颖度估计（程序稍后会用检索集最近邻重新计算并覆盖），reasoning 说明它与已有工作的差异。
- feasibility：score 为 1-5，reasoning 必须结合用户的资源约束（算力、时间、数据等）说明可行性。

引用规则：
- research_question、novelty.reasoning、feasibility.reasoning 三处中至少一处要用 [paper_id] 引用给定文献来支撑。
- 只能使用下方给出的 paper_id，原样复制到方括号里；不要编造文献，也不要引用未给出的 id。

{target} 条路径之间必须在研究问题或技术路线上有实质区别，不能只是同一方向换个说法。只输出 PathBatch。"""


class PathBatch(BaseModel):
    """Stage 4 LLM 的结构化输出：一批候选研究路径。"""

    paths: list[CandidatePath]


def novelty_score(max_similarity: float) -> float:
    """路径描述与检索集最近邻的余弦相似度线性映射到 1-5 分（相似度 1 → 1 分，0 → 5 分），钳制在 [1, 5]。"""
    score = _SCORE_MIN + (_SCORE_MAX - _SCORE_MIN) * (1.0 - max_similarity)
    return max(_SCORE_MIN, min(_SCORE_MAX, score))


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(x * x for x in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def _claims(paths: list[CandidatePath]) -> list[str]:
    """spec §4.6：一条路径的 novelty.reasoning / feasibility.reasoning / research_question 各是一条 claim。"""
    return [
        claim
        for path in paths
        for claim in (path.novelty.reasoning, path.feasibility.reasoning, path.research_question)
    ]


def _novelty_text(path: CandidatePath) -> str:
    return f"{path.title} {path.research_question}"


def _description_text(path: CandidatePath) -> str:
    return f"{path.title} {path.research_question} {path.approach}"


def _override_novelty(
    paths: list[CandidatePath], repo: Repository, embedder: EmbeddingClient, session_id: str
) -> list[CandidatePath]:
    """用程序计算值覆盖 LLM 给的 novelty.score；reasoning 原样保留（它已是 evidence 里的 claim）。"""
    if not paths:
        return []
    vectors = embedder.embed([_novelty_text(path) for path in paths])
    scored: list[CandidatePath] = []
    for path, vector in zip(paths, vectors, strict=True):
        nearest = repo.nearest_papers(session_id, vector, k=NEAREST_K)
        max_similarity = nearest[0][1] if nearest else 0.0
        novelty = path.novelty.model_copy(update={"score": novelty_score(max_similarity)})
        scored.append(path.model_copy(update={"novelty": novelty}))
    return scored


def _drop_near_duplicates(
    paths: list[CandidatePath], embedder: EmbeddingClient, min_distance: float
) -> list[CandidatePath]:
    """两两比较路径描述的 embedding 余弦距离，小于 min_distance 时丢弃后出现的那条。"""
    if not paths:
        return []
    vectors = embedder.embed([_description_text(path) for path in paths])
    kept: list[CandidatePath] = []
    kept_vectors: list[list[float]] = []
    for path, vector in zip(paths, vectors, strict=True):
        if any(1.0 - _cosine(vector, other) < min_distance for other in kept_vectors):
            continue
        kept.append(path)
        kept_vectors.append(vector)
    return kept


def _renumber_duplicate_ids(paths: list[CandidatePath]) -> list[CandidatePath]:
    """path_id 重复时保留首次出现的那条，后来的重新编号为 P{n}（n 从列表中已有最大编号 + 1 起递增）。"""
    seen: set[str] = set()
    numbers = [int(match.group(1)) for path in paths if (match := re.fullmatch(r"P(\d+)", path.path_id))]
    next_number = max(numbers, default=0) + 1
    result: list[CandidatePath] = []
    for path in paths:
        if path.path_id in seen:
            path = path.model_copy(update={"path_id": f"P{next_number}"})
            next_number += 1
        seen.add(path.path_id)
        result.append(path)
    return result


def _format_cluster(cluster: TopicCluster, papers: dict[str, Paper]) -> str | None:
    lines = [f"簇 {cluster.cluster_id}：{cluster.name}", f"描述：{cluster.description}", "代表文献："]
    shown = 0
    for paper_id in (cluster.representative_ids or cluster.paper_ids)[:REPRESENTATIVES_PER_CLUSTER]:
        paper = papers.get(paper_id)
        if paper is None:
            continue
        year = f" ({paper.year})" if paper.year is not None else ""
        lines.append(f"- [{paper_id}] {paper.title}{year}")
        lines.append(f"  摘要：{paper.abstract[:ABSTRACT_CHARS] or '（无摘要）'}")
        shown += 1
    return "\n".join(lines) if shown else None


def _format_user_prompt(
    user_input: UserInput, intent: IntentCard, landscape: LandscapeView, papers: dict[str, Paper]
) -> str:
    start_year, end_year = intent.time_window
    lines = [
        "【用户输入】",
        f"研究想法：{user_input.research_idea}",
        f"领域：{user_input.field}",
        f"时间约束：{user_input.timeframe or '未给出'}",
        f"资源约束：{'、'.join(user_input.resource_constraints) or '无'}",
        "",
        "【意图卡】",
        f"核心问题：{intent.core_question}",
        f"关键概念：{'、'.join(intent.key_concepts)}",
        f"检索式：{intent.search_query}",
        f"文献时间窗口：{start_year}-{end_year}",
        f"含糊之处：{'；'.join(intent.ambiguity_notes) or '无'}",
        "",
        f"【方向全景】共 {len(landscape.clusters)} 个主题簇",
    ]
    for cluster in landscape.clusters:
        block = _format_cluster(cluster, papers)
        if block:
            lines.extend(["", block])
    return "\n".join(lines)


def _refill_hint(existing: list[CandidatePath]) -> str:
    if not existing:
        return "上一批没有生成任何候选路径，请重新提出新的候选路径。"
    listed = "\n".join(f"- {path.title}：{path.research_question}" for path in existing)
    return f"已有多条路径，请提出与之不同的新路径：\n{listed}"


def _process_batch(
    paths: list[CandidatePath],
    repo: Repository,
    embedder: EmbeddingClient,
    session_id: str,
    valid_ids: set[str],
    papers: dict[str, Paper],
    min_distance: float,
) -> list[CandidatePath]:
    """一批路径的固定处理顺序：验证并写证据 → 覆盖新颖度 → 批内近似去重。"""
    repo.save_evidence(session_id, build_evidence(STAGE, _claims(paths), valid_ids, papers))
    scored = _override_novelty(paths, repo, embedder, session_id)
    return _drop_near_duplicates(scored, embedder, min_distance)


def build_path_gen_node(
    repo: Repository, chat: Any, embedder: EmbeddingClient, path_min_distance: float = 0.3
) -> NodeFn:
    """Stage 4 节点：读 state 的 session_id / user_input / intent_card / landscape，返回 paths、llm_calls、warnings。

    路径数不足 MIN_PATHS 时向 LLM 补要一批；合并去重后仍不足则带 warning 继续，超过 MAX_PATHS 按 novelty.score 取前 5。
    """

    @logged_node
    def path_gen_node(state: dict) -> dict:
        session_id = state["session_id"]
        valid_ids = set(repo.get_session_paper_ids(session_id))
        papers = {paper.paper_id: paper for paper in repo.get_papers(list(valid_ids))}
        system = PATH_GEN_SYSTEM_PROMPT.format(target=TARGET_PATHS)
        user = _format_user_prompt(state["user_input"], state["intent_card"], state["landscape"], papers)

        def process(paths: list[CandidatePath]) -> list[CandidatePath]:
            return _process_batch(paths, repo, embedder, session_id, valid_ids, papers, path_min_distance)

        batch, record = structured(chat, PathBatch, system, user, node=STAGE, tier="reasoning")
        records: list[LlmCallRecord] = [record]
        generated = len(batch.paths)
        kept = process(batch.paths)

        if len(kept) < MIN_PATHS:
            refill_user = f"{user}\n\n{_refill_hint(kept)}"
            refill, refill_record = structured(
                chat, PathBatch, system, refill_user, node=STAGE, tier="reasoning"
            )
            records.append(refill_record)
            generated += len(refill.paths)
            kept = _drop_near_duplicates(kept + process(refill.paths), embedder, path_min_distance)

        paths = _renumber_duplicate_ids(kept)
        warnings: list[str] = []
        if len(paths) < MIN_PATHS:
            warnings.append(f"路径数量不足：{len(paths)} 条")
        elif len(paths) > MAX_PATHS:
            paths = sorted(paths, key=lambda path: path.novelty.score, reverse=True)[:MAX_PATHS]
        log_event("path_gen_summary", n_generated=generated, n_after_dedup=len(kept), n_final=len(paths), warnings=warnings)
        return {"paths": paths, "llm_calls": records, "warnings": warnings}

    return path_gen_node


__all__ = ["PATH_GEN_SYSTEM_PROMPT", "PathBatch", "build_path_gen_node", "novelty_score"]
