"""db.py / models.py 集成测试：init_db 幂等、pgvector 1024 维往返、UUID 主键往返。

依赖 conftest 的 ``pg_dsn``（PG 不可用时 skip）。测试库跨用例共享，写数据的用例自行清理。
"""

from __future__ import annotations

import math
import uuid
from collections.abc import Iterator
from contextlib import contextmanager

import pytest
from sqlalchemy import delete, text
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session

from topic_agent.db import get_engine, init_db
from topic_agent.models import EvidenceRow, PaperRow, SessionRow

EXPECTED_TABLES = {
    "sessions",
    "papers",
    "session_papers",
    "citations",
    "evidence",
    "checkpoints",
}


@contextmanager
def _connected(pg_dsn: str) -> Iterator[Engine]:
    init_db(pg_dsn)
    engine = get_engine(pg_dsn)
    try:
        yield engine
    finally:
        engine.dispose()


@pytest.mark.integration
def test_init_db_idempotent(pg_dsn):
    init_db(pg_dsn)
    init_db(pg_dsn)

    with _connected(pg_dsn) as engine, engine.connect() as conn:
        tables = set(
            conn.execute(
                text("SELECT table_name FROM information_schema.tables WHERE table_schema = 'public'")
            ).scalars()
        )
        index_def = conn.execute(
            text("SELECT indexdef FROM pg_indexes WHERE indexname = 'idx_papers_embedding_hnsw'")
        ).scalar_one()

    assert EXPECTED_TABLES <= tables
    assert "USING hnsw" in index_def and "(embedding vector_cosine_ops)" in index_def


@pytest.mark.integration
def test_papers_vector_column_accepts_1024(pg_dsn):
    paper_id = "test-vector-1024"
    embedding = [math.sin(i / 10) for i in range(1024)]

    with _connected(pg_dsn) as engine:
        try:
            with Session(engine) as session:
                session.add(
                    PaperRow(
                        paper_id=paper_id,
                        title="向量列往返测试",
                        abstract="abstract",
                        authors=[],
                        source_tier="C",
                        embedding=embedding,
                        embedding_model="test",
                    )
                )
                session.commit()

            with Session(engine) as session:
                row = session.get(PaperRow, paper_id)
                assert row is not None
                assert row.embedding_model == "test"
                assert len(row.embedding) == 1024
                assert row.embedding == pytest.approx(embedding, rel=1e-5)
        finally:
            with Session(engine) as session:
                session.execute(delete(PaperRow).where(PaperRow.paper_id == paper_id))
                session.commit()


@pytest.mark.integration
def test_sessions_uuid_roundtrip(pg_dsn):
    session_id = "0193f1a2-7c4d-4e8b-9a1f-2b3c4d5e6f70"

    with _connected(pg_dsn) as engine:
        try:
            with Session(engine) as session:
                session.add(
                    SessionRow(
                        id=uuid.UUID(session_id),
                        user_input={"research_idea": "幻觉检测", "field": "NLP"},
                    )
                )
                session.commit()

            with Session(engine) as session:
                row = session.get(SessionRow, uuid.UUID(session_id))
                assert row is not None
                assert str(row.id) == session_id
                assert row.user_input["field"] == "NLP"
                assert row.status == "running"
                assert row.created_at is not None
        finally:
            with Session(engine) as session:
                session.execute(delete(SessionRow).where(SessionRow.id == uuid.UUID(session_id)))
                session.commit()


@pytest.mark.integration
def test_evidence_identity_pk_autogenerates(pg_dsn):
    session_id = uuid.uuid4()

    with _connected(pg_dsn) as engine:
        try:
            with Session(engine) as session:
                first = EvidenceRow(
                    session_id=session_id,
                    stage="report",
                    claim="claim",
                    paper_id="paper-1",
                    verification_status="verified",
                )
                second = EvidenceRow(
                    session_id=session_id,
                    stage="report",
                    claim="claim",
                    paper_id="paper-2",
                    verification_status="unverified",
                )
                session.add_all([first, second])
                session.commit()
                ids = (first.id, second.id)
                assert None not in ids and len(set(ids)) == 2
        finally:
            with Session(engine) as session:
                session.execute(delete(EvidenceRow).where(EvidenceRow.session_id == session_id))
                session.commit()
