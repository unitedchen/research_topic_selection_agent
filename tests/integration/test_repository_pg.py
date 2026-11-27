"""PostgresRepository 集成测试：对 ``tests/repository_cases.py`` 的同一组断言跑 PG 实现，另加与内存实现的一致性。

依赖 conftest 的 ``pg_dsn``（PG 不可用时 skip）。module 级 fixture 建表并创建 engine，
function 级 fixture 在每个用例前后 ``TRUNCATE`` 五张业务表。
"""

from __future__ import annotations

import uuid
from collections.abc import Iterator

import pytest
from sqlalchemy import func, select, text
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session

from tests.repository_cases import (
    OTHER_SID,
    SID,
    USER_INPUT,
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
from topic_agent.db import get_engine, init_db
from topic_agent.models import PaperRow, SessionPaperRow
from topic_agent.repository import InMemoryRepository, PostgresRepository

pytestmark = pytest.mark.integration

TRUNCATE_SQL = "TRUNCATE sessions, papers, session_papers, citations, evidence"


class _PgPeek:
    def __init__(self, engine: Engine) -> None:
        self._engine = engine

    def count_papers(self) -> int:
        with Session(self._engine) as s:
            return s.execute(select(func.count()).select_from(PaperRow)).scalar_one()

    def clusters(self, session_id: str) -> dict[str, tuple[int | None, bool]]:
        stmt = select(SessionPaperRow).where(SessionPaperRow.session_id == uuid.UUID(session_id))
        with Session(self._engine) as s:
            rows = s.execute(stmt).scalars().all()
        return {row.paper_id: (row.cluster_id, row.is_landmark) for row in rows}


@pytest.fixture(scope="module")
def engine(pg_dsn: str) -> Iterator[Engine]:
    init_db(pg_dsn)
    engine = get_engine(pg_dsn)
    try:
        yield engine
    finally:
        engine.dispose()


@pytest.fixture
def repo(engine: Engine) -> Iterator[PostgresRepository]:
    with engine.begin() as conn:
        conn.execute(text(TRUNCATE_SQL))
    yield PostgresRepository(engine)
    with engine.begin() as conn:
        conn.execute(text(TRUNCATE_SQL))


@pytest.fixture
def peek(engine: Engine) -> _PgPeek:
    return _PgPeek(engine)


def test_sessions_roundtrip(repo: PostgresRepository) -> None:
    check_sessions_roundtrip(repo)


def test_save_papers_and_get_roundtrip(repo: PostgresRepository) -> None:
    check_save_papers_roundtrip(repo, SID)


def test_save_papers_returns_stale_embedding_ids(repo: PostgresRepository) -> None:
    check_save_papers_returns_stale_embedding_ids(repo, SID)


def test_nearest_papers_orders_by_cosine(repo: PostgresRepository) -> None:
    check_nearest_papers_orders_by_cosine(repo, SID, OTHER_SID)


def test_papers_upsert_dedupes_across_sessions(repo: PostgresRepository, peek: _PgPeek) -> None:
    check_papers_upsert_dedupes_across_sessions(repo, peek, SID, OTHER_SID)


def test_citations_only_within_session(repo: PostgresRepository) -> None:
    check_citations_only_within_session(repo, SID, OTHER_SID)


def test_clusters_and_evidence(repo: PostgresRepository, peek: _PgPeek) -> None:
    check_clusters_and_evidence(repo, peek, SID, OTHER_SID)


def test_nearest_papers_matches_inmemory(repo: PostgresRepository) -> None:
    vectors = {
        "n1": make_vec(1, 0),
        "n2": make_vec(0.8, 0.6),
        "n3": make_vec(0, 1),
        "n4": make_vec(-0.6, 0.8),
        "n5": make_vec(0.3, 0.4),
    }
    papers = [make_paper(paper_id) for paper_id in vectors]
    ranks = {paper_id: i for i, paper_id in enumerate(vectors)}
    memory = InMemoryRepository()
    for target in (repo, memory):
        target.create_session(SID, USER_INPUT)
        target.save_papers(SID, papers, ranks, "glm")
        target.save_embeddings(vectors, "glm")

    for query in (make_vec(1, 0), make_vec(0.9, 0.1), make_vec(0, 1), make_vec(-1, 0)):
        pg = repo.nearest_papers(SID, query, k=5)
        mem = memory.nearest_papers(SID, query, k=5)
        assert [row[0] for row in pg] == [row[0] for row in mem]
        assert [row[1] for row in pg] == pytest.approx([row[1] for row in mem], abs=1e-5)
        assert [row[2] for row in pg] == [row[2] for row in mem]


def test_save_papers_rolls_back_on_missing_rank(repo: PostgresRepository, peek: _PgPeek) -> None:
    repo.create_session(SID, USER_INPUT)

    with pytest.raises(KeyError):
        repo.save_papers(SID, [make_paper("p1"), make_paper("p2")], {"p1": 0}, "glm")

    assert peek.count_papers() == 0
    assert repo.get_session_paper_ids(SID) == []


def test_save_embeddings_ignores_unknown_paper(repo: PostgresRepository) -> None:
    repo.save_embeddings({"ghost": make_vec(1)}, "glm")

    repo.create_session(SID, USER_INPUT)
    repo.save_papers(SID, [make_paper("ghost")], {"ghost": 0}, "glm")
    assert repo.get_embeddings(SID) == []


def test_invalid_session_id_reads_as_missing(repo: PostgresRepository) -> None:
    assert repo.get_session("not-a-uuid") is None
    assert repo.get_session_paper_ids("not-a-uuid") == []
    assert repo.get_evidence("not-a-uuid") == []
    assert repo.nearest_papers("not-a-uuid", make_vec(1)) == []
    repo.set_session_status("not-a-uuid", "completed")
