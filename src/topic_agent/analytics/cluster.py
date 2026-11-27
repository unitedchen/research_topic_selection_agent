"""文献向量的 KMeans 聚类与簇代表选取（spec §4.5 Stage 3 第 1、2 步）：纯函数，不依赖数据库 / LLM。

k 的选择：样本数 < 50 时用 ``max(3, n // 8)``；否则在 5..12 中按轮廓系数选最优。k 始终钳制到样本数。
"""

from __future__ import annotations

import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

RANDOM_STATE = 42
N_INIT = 10
SMALL_SAMPLE_THRESHOLD = 50
SMALL_SAMPLE_K_FLOOR = 3
SILHOUETTE_K_RANGE = range(5, 13)

__all__ = ["RANDOM_STATE", "kmeans_labels", "representative_indices"]


def _fit(matrix: np.ndarray, k: int) -> np.ndarray:
    return KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=N_INIT).fit_predict(matrix)


def _silhouette(matrix: np.ndarray, labels: np.ndarray) -> float:
    # 重复向量可能让全部样本落入同一簇，此时轮廓系数无定义，按最低分处理而不是抛异常
    if len(set(labels.tolist())) < 2:
        return float("-inf")
    return float(silhouette_score(matrix, labels, metric="euclidean"))


def _fit_best_k(matrix: np.ndarray) -> np.ndarray:
    best_labels: np.ndarray | None = None
    best_score = float("-inf")
    for k in SILHOUETTE_K_RANGE:
        labels = _fit(matrix, k)
        score = _silhouette(matrix, labels)
        if score > best_score:
            best_labels, best_score = labels, score
    if best_labels is None:
        best_labels = _fit(matrix, SILHOUETTE_K_RANGE[0])
    return best_labels


def kmeans_labels(vectors: list[list[float]]) -> list[int]:
    """返回与输入等长的簇编号列表；n == 0 返回 []，k 钳到 1 时直接全部归 0。"""
    n = len(vectors)
    if n == 0:
        return []
    matrix = np.asarray(vectors, dtype=float)
    if n < SMALL_SAMPLE_THRESHOLD:
        k = min(max(SMALL_SAMPLE_K_FLOOR, n // 8), n)
        labels = [0] * n if k == 1 else _fit(matrix, k)
    else:
        labels = _fit_best_k(matrix)
    return [int(label) for label in labels]


def representative_indices(
    vectors: list[list[float]], labels: list[int], per_cluster: int = 5
) -> dict[int, list[int]]:
    """每个簇返回离质心（成员均值）欧氏距离最近的 per_cluster 个样本下标（按距离升序）。

    只包含 labels 中实际出现的簇；成员不足 per_cluster 时返回全部。
    """
    matrix = np.asarray(vectors, dtype=float)
    label_array = np.asarray(labels)
    result: dict[int, list[int]] = {}
    for cluster_id in sorted({int(label) for label in labels}):
        members = np.flatnonzero(label_array == cluster_id)
        centroid = matrix[members].mean(axis=0)
        distances = np.linalg.norm(matrix[members] - centroid, axis=1)
        ordered = members[np.argsort(distances, kind="stable")]
        result[cluster_id] = [int(idx) for idx in ordered[: max(per_cluster, 0)]]
    return result
