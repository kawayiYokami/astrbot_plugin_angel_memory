"""睡眠淘汰审查的分批规划。

把强度归零的候选按向量相似度聚成簇，再把簇装箱成每批不超过上限的批次：
同一条内容尽量落在同一批里（只有单簇超过批上限时才会切开），各批的提示词
体积也压到单次调用能跑完的量。没有向量的候选按孤点处理，一条一簇，随装箱
填进各批。
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

# 聚类阈值：与种子向量的余弦相似度不低于它才进同一簇（量化后的余弦相似度）
CLUSTER_THRESHOLD = 0.75


def plan_review_batches(
    candidates: Sequence[Any],
    vectors: Mapping[str, Sequence[float]],
    *,
    batch_size: int = 40,
    threshold: float = CLUSTER_THRESHOLD,
) -> list[list[Any]]:
    """把候选切成批：先按向量聚类，再把簇装箱，每批不超过 batch_size 条。

    candidates 的元素只要有 `id` 属性即可；vectors 以 `str(id)` 为键。
    缺向量、维度不一致或全零的候选按孤点处理。
    """
    if not candidates:
        return []
    size = max(1, int(batch_size))
    rows: list[np.ndarray] = []
    index_of: list[int] = []
    missing: list[int] = []
    dimension: int | None = None
    for index, memory in enumerate(candidates):
        raw = vectors.get(str(getattr(memory, "id", "") or ""))
        if raw is None:
            missing.append(index)
            continue
        try:
            vec = np.asarray(raw, dtype=np.float32).reshape(-1)
        except (TypeError, ValueError):
            missing.append(index)
            continue
        if vec.size == 0 or not np.all(np.isfinite(vec)) or not vec.any():
            missing.append(index)
            continue
        if dimension is None:
            dimension = vec.size
        elif vec.size != dimension:
            missing.append(index)
            continue
        rows.append(vec)
        index_of.append(index)

    clusters: list[list[int]] = []
    if rows:
        matrix = np.stack(rows)
        matrix = matrix / np.maximum(np.linalg.norm(matrix, axis=1, keepdims=True), 1e-9)
        similarity = matrix @ matrix.T
        for local in _cluster(similarity, threshold, size):
            clusters.append([index_of[i] for i in local])
    clusters.extend([index] for index in missing)
    return [[candidates[i] for i in batch] for batch in _pack(clusters, size)]


def _cluster(similarity: np.ndarray, threshold: float, max_cluster: int) -> list[list[int]]:
    """贪心聚类：按相似度总和降序挑种子，把未分配的邻居按相似度降序拉进簇。"""
    count = similarity.shape[0]
    order = sorted(range(count), key=lambda i: (-float(similarity[i].sum()), i))
    assigned = np.zeros(count, dtype=bool)
    clusters: list[list[int]] = []
    for seed in order:
        if assigned[seed]:
            continue
        members = [seed]
        assigned[seed] = True
        neighbors = [
            (float(similarity[seed, j]), j)
            for j in range(count)
            if not assigned[j] and similarity[seed, j] >= threshold
        ]
        neighbors.sort(key=lambda item: (-item[0], item[1]))
        for _, j in neighbors[: max_cluster - 1]:
            members.append(j)
            assigned[j] = True
        clusters.append(members)
    return clusters


def _pack(clusters: list[list[int]], batch_size: int) -> list[list[int]]:
    """簇装箱：大簇优先、首次适配；单簇超过上限时先切开。"""
    pieces: list[list[int]] = []
    for cluster in clusters:
        if len(cluster) <= batch_size:
            pieces.append(list(cluster))
        else:
            for start in range(0, len(cluster), batch_size):
                pieces.append(list(cluster[start : start + batch_size]))
    pieces.sort(key=lambda piece: (-len(piece), piece[0]))
    batches: list[list[int]] = []
    for piece in pieces:
        for batch in batches:
            if len(batch) + len(piece) <= batch_size:
                batch.extend(piece)
                break
        else:
            batches.append(list(piece))
    return batches
