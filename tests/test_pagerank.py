"""``analytics/pagerank.py`` 的单元测试：边方向、hub 排名、空图、地标的排序 / 截断 / 并列稳定性。"""

from __future__ import annotations

import pytest

from topic_agent.analytics.pagerank import pagerank_scores, top_landmarks

# 链式 a -> b -> c -> hub，再加 d、e 直接引用 hub：hub 被引用最多，其余节点各只有一条入边
HUB_EDGES = [("a", "b"), ("b", "c"), ("c", "hub"), ("d", "hub"), ("e", "hub")]


def test_pagerank_hub_ranks_first():
    scores = pagerank_scores(HUB_EDGES)
    assert set(scores) == {"a", "b", "c", "d", "e", "hub"}
    assert max(scores, key=scores.get) == "hub"


def test_pagerank_empty_edges():
    assert pagerank_scores([]) == {}


def test_pagerank_direction_matters():
    citing_to_cited = pagerank_scores([("a", "hub"), ("b", "hub"), ("c", "hub")])
    reversed_edges = pagerank_scores([("hub", "a"), ("hub", "b"), ("hub", "c")])
    assert citing_to_cited["hub"] == max(citing_to_cited.values())
    assert reversed_edges["hub"] == min(reversed_edges.values())
    assert citing_to_cited != reversed_edges


def test_pagerank_scores_sum_to_one():
    assert sum(pagerank_scores(HUB_EDGES).values()) == pytest.approx(1.0)


def test_top_landmarks_orders_and_caps():
    scores = {"p_d": 0.1, "p_b": 0.3, "p_a": 0.3, "p_c": 0.2}
    assert top_landmarks(scores, k=2) == ["p_a", "p_b"]
    assert top_landmarks(scores, k=10) == ["p_a", "p_b", "p_c", "p_d"]
    assert top_landmarks(scores, k=0) == []
    assert top_landmarks({}, k=5) == []


def test_top_landmarks_default_k_is_ten():
    scores = {f"p{i:02d}": i / 100 for i in range(15)}
    assert top_landmarks(scores) == [f"p{i:02d}" for i in range(14, 4, -1)]
