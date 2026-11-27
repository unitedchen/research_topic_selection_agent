"""landscape 节点单元测试：30 篇分 3 组远离向量 + 链式引用与 hub，验证聚类命名、PageRank 地标、时间线 / 饱和度与空数据降级。"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import datetime

import pytest

from tests.fakes import FakeChat, make_paper, pad_vec
from topic_agent.db import make_serde
from topic_agent.graph.nodes.landscape import ClusterNaming, build_landscape_node
from topic_agent.repository import InMemoryRepository
from topic_agent.schemas import LandscapeView, Paper, UserInput

SESSION_ID = "s1"
NOW_YEAR = 2026
HUB = "p10"
PER_GROUP = 10
GROUP_BASES = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))


def paper_id(index: int) -> str:
    return f"p{index:02d}"


def group_vector(group: int, index: int) -> list[float]:
    """三组彼此远离的向量；第 index 个样本在远离前三维的位置加微小扰动，避免组内向量完全相同。"""
    vec = pad_vec(*GROUP_BASES[group])
    vec[10 + index] = 0.01
    return vec


def build_corpus(n: int, years: list[int | None] | None = None) -> tuple[list[Paper], dict[str, list[float]]]:
    years = years if years is not None else [2024] * n
    papers = [make_paper(paper_id(i), year=years[i]) for i in range(n)]
    vectors = {paper_id(i): group_vector(i % 3, i) for i in range(n)}
    return papers, vectors


def default_edges() -> list[tuple[str, str]]:
    """链式引用 p00→p01→…→p04，再加 5 条边指向同一 hub p10（链再长会把 rank 汇聚到链尾，压过 hub）。"""
    return [(paper_id(i), paper_id(i + 1)) for i in range(4)] + [(paper_id(i), HUB) for i in range(20, 25)]


class RecordingInMemoryRepository(InMemoryRepository):
    """记录 set_clusters 收到的参数；landmark_flags 供断言 is_landmark 写回。"""

    def __init__(self) -> None:
        super().__init__()
        self.cluster_calls: list[tuple[str, dict[str, int], list[str]]] = []

    def set_clusters(self, session_id: str, cluster_ids: dict[str, int], landmarks: list[str]) -> None:
        self.cluster_calls.append((session_id, dict(cluster_ids), list(landmarks)))
        super().set_clusters(session_id, cluster_ids, landmarks)

    def landmark_flags(self, session_id: str) -> dict[str, bool]:
        return {paper_id: row.is_landmark for paper_id, row in self._session_papers.get(session_id, {}).items()}


@dataclass
class LandscapeDeps:
    repo: RecordingInMemoryRepository
    chat: FakeChat
    state: dict


def seed_repo(
    papers: list[Paper], vectors: dict[str, list[float]], edges: list[tuple[str, str]], embed: bool = True
) -> RecordingInMemoryRepository:
    repo = RecordingInMemoryRepository()
    repo.create_session(SESSION_ID, UserInput(research_idea="大模型幻觉检测", field="NLP"))
    repo.save_papers(SESSION_ID, papers, {paper.paper_id: rank for rank, paper in enumerate(papers)}, "fake")
    if embed:
        repo.save_embeddings(vectors, "fake")
    repo.save_citations(edges)
    return repo


def make_state(paper_ids: Iterable[str]) -> dict:
    return {"session_id": SESSION_ID, "retrieved_paper_ids": list(paper_ids), "warnings": [], "llm_calls": []}


@pytest.fixture
def fake_deps() -> Callable[..., LandscapeDeps]:
    """工厂：默认 30 篇分 3 组 + 链式引用与 hub；可改论文数、年份分布、引用边，或去掉向量。"""

    def make(
        n: int = 30,
        years: list[int | None] | None = None,
        edges: list[tuple[str, str]] | None = None,
        embed: bool = True,
    ) -> LandscapeDeps:
        papers, vectors = build_corpus(n, years)
        repo = seed_repo(papers, vectors, default_edges() if edges is None else edges, embed=embed)
        return LandscapeDeps(repo, FakeChat(), make_state(paper.paper_id for paper in papers))

    return make


def run(deps: LandscapeDeps) -> dict:
    return build_landscape_node(deps.repo, deps.chat, now_year=NOW_YEAR)(deps.state)


def test_landscape_clusters_named(fake_deps):
    deps = fake_deps()
    all_ids = deps.state["retrieved_paper_ids"]

    updates = run(deps)

    assert set(updates) == {"landscape", "llm_calls"}
    view = updates["landscape"]
    assert isinstance(view, LandscapeView)
    assert [cluster.cluster_id for cluster in view.clusters] == [0, 1, 2]
    assert all(cluster.name == "主题簇" and cluster.description for cluster in view.clusters)
    for cluster in view.clusters:
        assert len(cluster.paper_ids) == PER_GROUP
        assert 1 <= len(cluster.representative_ids) <= 5
        assert set(cluster.representative_ids) <= set(cluster.paper_ids)
    assert sorted(pid for cluster in view.clusters for pid in cluster.paper_ids) == sorted(all_ids)

    [(sid, cluster_ids, _)] = deps.repo.cluster_calls
    assert sid == SESSION_ID
    assert len(cluster_ids) == len(all_ids)
    for cluster in view.clusters:
        assert {cluster_ids[pid] for pid in cluster.paper_ids} == {cluster.cluster_id}

    requests = deps.chat.requests_for(ClusterNaming)
    assert len(requests) == 3
    assert [record.node for record in updates["llm_calls"]] == ["landscape"] * 3
    for cluster, messages in zip(view.clusters, requests, strict=True):
        system, user = messages
        assert "中文" in system["content"]
        for pid in cluster.representative_ids:
            (paper,) = deps.repo.get_papers([pid])
            assert f"[{pid}] {paper.title} ({paper.year})" in user["content"]
            assert paper.abstract[:300] in user["content"]
            assert paper.abstract not in user["content"]
        non_reps = set(cluster.paper_ids) - set(cluster.representative_ids)
        assert all(f"[{pid}]" not in user["content"] for pid in non_reps)


def test_landscape_landmarks_from_pagerank(fake_deps):
    deps = fake_deps()

    view = run(deps)["landscape"]

    assert view.landmarks[0] == HUB
    assert len(view.landmarks) == 10
    [(_, _, landmarks)] = deps.repo.cluster_calls
    assert landmarks == view.landmarks
    flags = deps.repo.landmark_flags(SESSION_ID)
    assert flags[HUB] is True
    assert sum(flags.values()) == 10


@pytest.mark.parametrize(
    ("years", "expected"),
    [
        pytest.param([2025] * 30 + [2026] * 30 + [2010] * 50, "high", id="high"),
        pytest.param([2026] * 30, "medium", id="ratio-high-but-total-le-100"),
        pytest.param([2026] * 10 + [2020] * 20, "medium", id="ratio-between"),
        pytest.param([2026] * 5 + [2020] * 25, "low", id="ratio-low"),
        pytest.param([None] * 30, "low", id="no-years"),
    ],
)
def test_landscape_saturation_levels(fake_deps, years, expected):
    deps = fake_deps(n=len(years), years=years, edges=[])

    view = run(deps)["landscape"]

    assert view.saturation_level == expected
    assert list(view.timeline) == sorted(view.timeline)
    assert sum(view.timeline.values()) == sum(1 for year in years if year is not None)


def test_landscape_with_almost_no_papers(fake_deps):
    deps = fake_deps(n=2, edges=[])

    updates = run(deps)

    view = updates["landscape"]
    assert 1 <= len(view.clusters) <= 2
    assert updates["llm_calls"]
    assert len(updates["llm_calls"]) == len(view.clusters)
    assert sorted(pid for cluster in view.clusters for pid in cluster.paper_ids) == ["p00", "p01"]
    assert view.landmarks == []
    assert view.timeline == {2024: 2}
    assert len(deps.repo.cluster_calls[0][1]) == 2


def test_landscape_empty_embeddings(fake_deps):
    deps = fake_deps(n=0, edges=[])

    updates = run(deps)

    view = updates["landscape"]
    assert view.clusters == [] and view.landmarks == [] and view.timeline == {}
    assert view.saturation_level == "low"
    assert any("无文献" in warning for warning in view.warnings)
    assert updates["llm_calls"] == []
    assert deps.chat.calls == []
    assert deps.repo.cluster_calls == []


def test_landscape_papers_without_embeddings_are_treated_as_empty(fake_deps):
    deps = fake_deps(n=5, edges=[], embed=False)

    updates = run(deps)

    assert updates["landscape"].clusters == []
    assert any("无文献" in warning for warning in updates["landscape"].warnings)
    assert updates["llm_calls"] == []


@pytest.mark.parametrize(
    ("year_offset", "expected"),
    [pytest.param(-5, "low", id="old-papers"), pytest.param(0, "medium", id="current-year-papers")],
)
def test_landscape_defaults_to_runtime_year(fake_deps, year_offset, expected):
    this_year = datetime.now().year
    deps = fake_deps(n=30, years=[this_year + year_offset] * 30, edges=[])

    view = build_landscape_node(deps.repo, deps.chat)(deps.state)["landscape"]

    assert view.saturation_level == expected


def test_landscape_view_survives_checkpoint_serde(fake_deps):
    view = run(fake_deps())["landscape"]

    restored = make_serde().loads_typed(make_serde().dumps_typed(view))

    assert isinstance(restored, LandscapeView)
    assert restored == view
    assert all(isinstance(year, int) for year in restored.timeline)
