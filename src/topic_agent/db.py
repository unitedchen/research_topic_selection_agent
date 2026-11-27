"""数据库接入：engine 工厂与幂等的 init_db()。

init_db 在每个入口连上 PG 后、跑图之前调用一次，不在 import 或 uv sync 时触发。
首次运行建全部对象，之后每次启动是幂等检查；MVP 不引入 Alembic（spec §4.3）。
"""

from __future__ import annotations

from langgraph.checkpoint.postgres import PostgresSaver
from sqlalchemy import Engine, create_engine, text

from topic_agent.models import Base


def get_engine(database_url: str) -> Engine:
    return create_engine(database_url, pool_pre_ping=True)


def init_db(database_url: str) -> None:
    """幂等建库：vector 扩展 → 五张业务表 → HNSW 索引 → LangGraph checkpoint 表。"""
    engine = get_engine(database_url)
    try:
        with engine.begin() as conn:
            # vector 类型要先存在，create_all 才能发出 embedding VECTOR(1024)；同一事务保证不会留下半套 schema
            conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
            Base.metadata.create_all(conn)
            conn.execute(
                text(
                    "CREATE INDEX IF NOT EXISTS idx_papers_embedding_hnsw "
                    "ON papers USING hnsw (embedding vector_cosine_ops)"
                )
            )
    finally:
        engine.dispose()

    with PostgresSaver.from_conn_string(database_url) as saver:
        saver.setup()
