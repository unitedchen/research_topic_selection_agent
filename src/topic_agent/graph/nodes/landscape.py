"""Stage 3 全景梳理节点：KMeans 聚类 + LLM 簇命名、引用子图 PageRank 选地标、年份时间线与饱和度（spec §4.5 Stage 3）。

只依赖 Repository 协议取向量 / 正文 / 引用边；聚类与 PageRank 是 analytics 里的纯函数，本节点负责编排与持久化回写。
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel

from topic_agent.analytics.cluster import kmeans_labels, representative_indices
from topic_agent.analytics.pagerank import pagerank_scores, top_landmarks
from topic_agent.graph.nodes import NodeFn
from topic_agent.llm import structured
from topic_agent.logging_setup import logged_node
from topic_agent.repository import Repository
from topic_agent.schemas import LandscapeView, LlmCallRecord, Paper, TopicCluster

REPRESENTATIVES_PER_CLUSTER = 5
LANDMARK_COUNT = 10
ABSTRACT_PREVIEW_CHARS = 300
HIGH_SATURATION_RATIO = 0.5
HIGH_SATURATION_MIN_TOTAL = 100
LOW_SATURATION_RATIO = 0.25
EMPTY_LANDSCAPE_WARNING = "无文献，全景为空"


class ClusterNaming(BaseModel):
    """LLM 对一个主题簇的输出：中文簇名与一句话描述。"""

    name: str
    description: str


LANDSCAPE_SYSTEM_PROMPT = """你是科研选题助手，负责为文献全景中的一个研究主题簇命名。

下面给出该簇中最具代表性的几篇文献的标题、年份和摘要。请根据下面文献的标题和摘要，用中文给这个研究主题簇起名并写一句描述：
- name：简短的中文主题名（2-10 个字），概括该簇的研究对象或方法，不要出现"主题簇"这类占位词。
- description：一句中文描述（不超过 60 字），说明该簇关注什么问题、常用什么方法。

只依据给出的文献作答，不要编造文献里没有的内容。"""


def _format_representatives(papers: list[Paper]) -> str:
    return "\n\n".join(
        f"[{paper.paper_id}] {paper.title} ({paper.year if paper.year is not None else '年份未知'})\n"
        f"摘要：{(paper.abstract or '')[:ABSTRACT_PREVIEW_CHARS]}"
        for paper in papers
    )


def _timeline(papers: list[Paper]) -> dict[int, int]:
    """按年计数、年份升序；year 为 None 的不计。"""
    counts: dict[int, int] = {}
    for paper in papers:
        if paper.year is not None:
            counts[paper.year] = counts.get(paper.year, 0) + 1
    return dict(sorted(counts.items()))


def _saturation_level(papers: list[Paper], current_year: int) -> str:
    """近 2 年（>= current_year - 1）占比 > 50% 且有年份的论文 > 100 篇 → high；< 25% 或无年份 → low；其余 medium。"""
    years = [paper.year for paper in papers if paper.year is not None]
    total = len(years)
    if total == 0:
        return "low"
    ratio = sum(1 for year in years if year >= current_year - 1) / total
    if ratio > HIGH_SATURATION_RATIO and total > HIGH_SATURATION_MIN_TOTAL:
        return "high"
    if ratio < LOW_SATURATION_RATIO:
        return "low"
    return "medium"


def build_landscape_node(repo: Repository, chat: Any, now_year: int | None = None) -> NodeFn:
    """``now_year`` 是饱和度计算用的"当前年"，仅测试注入；为 None 时取运行时年份。"""

    @logged_node
    def landscape_node(state: dict) -> dict:
        session_id = state["session_id"]
        items = repo.get_embeddings(session_id)
        if not items:
            view = LandscapeView(
                clusters=[], landmarks=[], timeline={}, saturation_level="low", warnings=[EMPTY_LANDSCAPE_WARNING]
            )
            return {"landscape": view, "llm_calls": []}

        ids = [paper_id for paper_id, _ in items]
        vectors = [vector for _, vector in items]
        labels = kmeans_labels(vectors)
        representatives = representative_indices(vectors, labels, REPRESENTATIVES_PER_CLUSTER)
        papers_by_id = {paper.paper_id: paper for paper in repo.get_papers(ids)}

        clusters: list[TopicCluster] = []
        records: list[LlmCallRecord] = []
        for cluster_id in sorted(set(labels)):
            member_ids = [paper_id for paper_id, label in zip(ids, labels) if label == cluster_id]
            representative_ids = [ids[index] for index in representatives[cluster_id]]
            rep_papers = [papers_by_id[paper_id] for paper_id in representative_ids if paper_id in papers_by_id]
            naming, record = structured(
                chat, ClusterNaming, LANDSCAPE_SYSTEM_PROMPT, _format_representatives(rep_papers), node="landscape"
            )
            records.append(record)
            clusters.append(
                TopicCluster(
                    cluster_id=cluster_id,
                    name=naming.name,
                    description=naming.description,
                    paper_ids=member_ids,
                    representative_ids=representative_ids,
                )
            )

        landmarks = top_landmarks(pagerank_scores(repo.get_citations(session_id)), k=LANDMARK_COUNT)
        papers = list(papers_by_id.values())
        view = LandscapeView(
            clusters=clusters,
            landmarks=landmarks,
            timeline=_timeline(papers),
            saturation_level=_saturation_level(papers, now_year or datetime.now().year),
        )
        repo.set_clusters(session_id, dict(zip(ids, labels, strict=True)), landmarks)
        return {"landscape": view, "llm_calls": records}

    return landscape_node


__all__ = ["ClusterNaming", "LANDSCAPE_SYSTEM_PROMPT", "build_landscape_node"]
