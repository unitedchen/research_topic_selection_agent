"""``analytics/cluster.py`` 的单元测试：k 的选择（小样本公式 / 轮廓系数）、确定性、退化输入与簇代表选取。"""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.exceptions import ConvergenceWarning

from topic_agent.analytics.cluster import RANDOM_STATE, kmeans_labels, representative_indices


def _far_blobs(dim: int, groups: int, per_group: int, gap: float = 100.0, noise: float = 0.5) -> list[list[float]]:
    """``groups`` 组彼此远离的向量：第 i 组每个坐标以 ``i * gap`` 为中心，叠加小幅高斯噪声。"""
    rng = np.random.default_rng(0)
    vectors = []
    for group in range(groups):
        center = np.full(dim, group * gap)
        vectors.extend((center + rng.normal(scale=noise, size=(per_group, dim))).tolist())
    return vectors


def _random_vectors(n: int, dim: int) -> list[list[float]]:
    return np.random.default_rng(0).normal(size=(n, dim)).tolist()


def _assert_groups_recovered(labels: list[int], per_group: int) -> None:
    for start in range(0, len(labels), per_group):
        assert len(set(labels[start : start + per_group])) == 1
    assert len(set(labels)) == len(labels) // per_group


def test_kmeans_three_blobs_get_three_labels():
    labels = kmeans_labels(_far_blobs(dim=1024, groups=3, per_group=10))
    _assert_groups_recovered(labels, per_group=10)


def test_kmeans_labels_tiny_inputs():
    assert kmeans_labels([]) == []
    assert kmeans_labels([[1.0, 0.0]]) == [0]
    labels = kmeans_labels([[0.0, 0.0], [1.0, 1.0]])
    assert len(labels) == 2
    assert set(labels) == {0, 1}


def test_kmeans_n_under_50_formula():
    labels = kmeans_labels(_random_vectors(n=24, dim=8))
    assert len(labels) == 24
    assert set(labels) == {0, 1, 2}


def test_kmeans_formula_grows_with_n():
    assert len(set(kmeans_labels(_random_vectors(n=40, dim=8)))) == 5
    assert len(set(kmeans_labels(_random_vectors(n=48, dim=8)))) == 6


def test_kmeans_n_over_50_picks_silhouette_k():
    labels = kmeans_labels(_far_blobs(dim=64, groups=6, per_group=10))
    _assert_groups_recovered(labels, per_group=10)


def test_kmeans_n_over_50_never_picks_outside_range():
    rng = np.random.default_rng(1)
    labels = kmeans_labels(rng.normal(size=(60, 16)).tolist())
    assert 5 <= len(set(labels)) <= 12


def test_kmeans_deterministic():
    vectors = _far_blobs(dim=32, groups=6, per_group=12)
    assert kmeans_labels(vectors) == kmeans_labels(vectors)


def test_kmeans_duplicate_vectors_do_not_raise():
    # 重复向量只让 sklearn 发 ConvergenceWarning（簇数不足），不应抛异常
    with pytest.warns(ConvergenceWarning):
        labels = kmeans_labels([[1.0, 0.0]] * 60)
    assert len(labels) == 60


def test_kmeans_uses_fixed_random_state():
    assert RANDOM_STATE == 42


# 两簇手工数据：簇 0 质心 (1.67, 1.0)，离质心由近到远为 idx 1, 0, 3, 5, 4, 2；簇 1 质心 (103.67, 100)，顺序 7, 6, 8
TWO_CLUSTER_VECTORS = [
    [0.0, 0.0],
    [1.0, 0.0],
    [10.0, 0.0],
    [0.0, 3.0],
    [-5.0, 0.0],
    [4.0, 3.0],
    [100.0, 100.0],
    [101.0, 100.0],
    [110.0, 100.0],
]
TWO_CLUSTER_LABELS = [0, 0, 0, 0, 0, 0, 1, 1, 1]


def test_representative_indices_picks_nearest():
    result = representative_indices(TWO_CLUSTER_VECTORS, TWO_CLUSTER_LABELS, per_cluster=3)
    assert result == {0: [1, 0, 3], 1: [7, 6, 8]}


def test_representative_indices_default_per_cluster_is_five():
    result = representative_indices(TWO_CLUSTER_VECTORS, TWO_CLUSTER_LABELS)
    assert result == {0: [1, 0, 3, 5, 4], 1: [7, 6, 8]}


def test_representative_indices_small_cluster():
    result = representative_indices([[0.0, 0.0], [1.0, 1.0], [100.0, 100.0]], [0, 0, 1], per_cluster=5)
    assert result == {0: [0, 1], 1: [2]}
    assert representative_indices([], []) == {}
