"""Stage 2 检索节点（spec §4.5 Stage 2）：S2 检索 → 过滤 → 落库并补齐向量 → 引用边；不足 10 篇时放宽年份降级。"""

from __future__ import annotations

from topic_agent.embedding import EmbeddingClient
from topic_agent.graph.nodes import NodeFn
from topic_agent.logging_setup import logged_node
from topic_agent.repository import Repository
from topic_agent.schemas import Paper
from topic_agent.sources import PaperSource

SEARCH_LIMIT = 150
REFERENCE_TOP_N = 80
MIN_PAPERS = 10


def _has_abstract(paper: Paper) -> bool:
    return bool(paper.abstract.strip())


def _in_window(paper: Paper, start: int, end: int) -> bool:
    # S2 的 year 常为 None，无法判断新旧，一律视为窗口外
    return _has_abstract(paper) and paper.year is not None and start <= paper.year <= end


def _merge_by_id(*groups: list[Paper]) -> list[Paper]:
    """按组顺序拼接并按 paper_id 去重：窗口内的先出现，rank 也更靠前。"""
    merged: list[Paper] = []
    seen: set[str] = set()
    for group in groups:
        for paper in group:
            if paper.paper_id not in seen:
                seen.add(paper.paper_id)
                merged.append(paper)
    return merged


def build_retrieval_node(source: PaperSource, embedder: EmbeddingClient, repo: Repository) -> NodeFn:
    def _embed_missing(papers: list[Paper], missing: list[str]) -> None:
        if not missing:
            return
        by_id = {paper.paper_id: paper for paper in papers}
        texts = [f"{by_id[paper_id].title}\n{by_id[paper_id].abstract}" for paper_id in missing]
        repo.save_embeddings(dict(zip(missing, embedder.embed(texts), strict=True)), embedder.name)

    def _save_citations(session_id: str, papers: list[Paper]) -> None:
        if not papers:
            return
        top = sorted(papers, key=lambda paper: paper.citations, reverse=True)[:REFERENCE_TOP_N]
        references = source.references([paper.paper_id for paper in top])
        in_session = set(repo.get_session_paper_ids(session_id))
        edges = [
            (citing, cited)
            for citing, cited_ids in references.items()
            for cited in cited_ids
            if citing in in_session and cited in in_session
        ]
        repo.save_citations(edges)

    @logged_node
    def retrieval_node(state: dict) -> dict:
        session_id = state["session_id"]
        card = state["intent_card"]
        start, end = card.time_window
        papers = [p for p in source.search(card.search_query, limit=SEARCH_LIMIT) if _in_window(p, start, end)]
        if len(papers) < MIN_PAPERS:
            # 放宽年份再搜一次：有些方向在窗口内文献本来就少，年份缺失的也放进来
            relaxed = [p for p in source.search(card.search_query, limit=SEARCH_LIMIT) if _has_abstract(p)]
            papers = _merge_by_id(papers, relaxed)
        warnings = [] if len(papers) >= MIN_PAPERS else [f"文献覆盖不足：检索后仅 {len(papers)} 篇"]
        if getattr(source, "switched", False):
            warnings.append(f"{getattr(source, 'primary_name', '主源')} 不可用，已切换到 {getattr(source, 'fallback_name', '备份源')} 备份源")
        if papers:
            ranks = {paper.paper_id: i for i, paper in enumerate(papers)}
            _embed_missing(papers, repo.save_papers(session_id, papers, ranks, embedder.name))
            _save_citations(session_id, papers)
        return {"retrieved_paper_ids": list(repo.get_session_paper_ids(session_id)), "warnings": warnings}

    return retrieval_node


__all__ = ["MIN_PAPERS", "REFERENCE_TOP_N", "SEARCH_LIMIT", "build_retrieval_node"]
