"""引用子图上的 PageRank（spec §4.5 Stage 3 第 3 步）：纯函数，边方向为 citing -> cited。

被引用越多的节点分数越高，Top-k 即"地标文献"（landmark）。
"""

from __future__ import annotations

import networkx as nx

__all__ = ["pagerank_scores", "top_landmarks"]


def pagerank_scores(edges: list[tuple[str, str]]) -> dict[str, float]:
    """对 citing -> cited 边构成的 DiGraph 跑 PageRank，返回 {paper_id: 分数}；无边时返回空字典。"""
    if not edges:
        return {}
    graph = nx.DiGraph()
    graph.add_edges_from(edges)
    return nx.pagerank(graph)


def top_landmarks(scores: dict[str, float], k: int = 10) -> list[str]:
    """按分数降序取前 k 个 paper_id；并列时按 id 字典序，保证同一输入结果稳定。"""
    ordered = sorted(scores, key=lambda paper_id: (-scores[paper_id], paper_id))
    return ordered[: max(k, 0)]
