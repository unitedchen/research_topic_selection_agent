"""InMemoryRepository 单元测试：纯内存、不依赖 PG；共享断言见 ``tests/repository_cases.py``。"""

from __future__ import annotations

import pytest

from tests.repository_cases import (
    MISSING_SID,
    OTHER_SID,
    SID,
    check_citations_only_within_session,
    check_clusters_and_evidence,
    check_nearest_papers_orders_by_cosine,
    check_papers_upsert_dedupes_across_sessions,
    check_save_papers_returns_stale_embedding_ids,
    check_save_papers_roundtrip,
    check_sessions_roundtrip,
    make_paper,
    make_vec,
)
from topic_agent.repository import InMemoryRepository
from topic_agent.schemas import UserInput


class _MemoryPeek:
    def __init__(self, repo: InMemoryRepository) -> None:
        self._repo = repo

    def count_papers(self) -> int:
        return len(self._repo._papers)

    def clusters(self, session_id: str) -> dict[str, tuple[int | None, bool]]:
        rows = self._repo._session_papers.get(session_id, {})
        return {paper_id: (row.cluster_id, row.is_landmark) for paper_id, row in rows.items()}


@pytest.fixture
def repo() -> InMemoryRepository:
    return InMemoryRepository()


def test_sessions_roundtrip(repo: InMemoryRepository) -> None:
    check_sessions_roundtrip(repo)


def test_save_papers_and_get_roundtrip(repo: InMemoryRepository) -> None:
    check_save_papers_roundtrip(repo, SID)


def test_save_papers_returns_stale_embedding_ids(repo: InMemoryRepository) -> None:
    check_save_papers_returns_stale_embedding_ids(repo, SID)


def test_nearest_papers_orders_by_cosine(repo: InMemoryRepository) -> None:
    check_nearest_papers_orders_by_cosine(repo, SID, OTHER_SID)


def test_nearest_papers_zero_vector_scores_zero(repo: InMemoryRepository) -> None:
    repo.create_session(SID, UserInput(research_idea="x", field="y"))
    repo.save_papers(SID, [make_paper("z"), make_paper("u")], {"z": 0, "u": 1}, "glm")
    repo.save_embeddings({"z": make_vec(), "u": make_vec(1, 0)}, "glm")

    results = repo.nearest_papers(SID, make_vec(1), k=5)

    assert [(paper_id, sim) for paper_id, sim, _ in results] == [("u", 1.0), ("z", 0.0)]
    assert [sim for _, sim, _ in repo.nearest_papers(SID, make_vec(), k=5)] == [0.0, 0.0]


def test_papers_upsert_dedupes_across_sessions(repo: InMemoryRepository) -> None:
    check_papers_upsert_dedupes_across_sessions(repo, _MemoryPeek(repo), SID, OTHER_SID)


def test_citations_only_within_session(repo: InMemoryRepository) -> None:
    check_citations_only_within_session(repo, SID, OTHER_SID)


def test_clusters_and_evidence(repo: InMemoryRepository) -> None:
    check_clusters_and_evidence(repo, _MemoryPeek(repo), SID, OTHER_SID)


def test_set_session_status_keeps_report_path_when_none(repo: InMemoryRepository) -> None:
    repo.create_session(SID, UserInput(research_idea="x", field="y"))
    repo.set_session_status(SID, "completed", report_path="reports/a.md")
    repo.set_session_status(SID, "failed")

    info = repo.get_session(SID)

    assert info is not None
    assert (info.status, info.report_path) == ("failed", "reports/a.md")


def test_get_session_missing_returns_none(repo: InMemoryRepository) -> None:
    assert repo.get_session(MISSING_SID) is None
    assert repo.get_session("not-a-uuid") is None
