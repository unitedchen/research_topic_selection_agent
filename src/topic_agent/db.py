"""数据库接入：engine 工厂、幂等的 init_db() 与 checkpoint 序列化器。

init_db 在每个入口连上 PG 后、跑图之前调用一次，不在 import 或 uv sync 时触发。
首次运行建全部对象，之后每次启动是幂等检查；MVP 不引入 Alembic（spec §4.3）。
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

import psycopg
from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from psycopg.rows import dict_row
from sqlalchemy import Engine, create_engine, text

from topic_agent import schemas
from topic_agent.models import Base


def get_engine(database_url: str) -> Engine:
    return create_engine(database_url, pool_pre_ping=True)


def make_serde() -> JsonPlusSerializer:
    """checkpoint 序列化器：显式放行 state 里的全部 Pydantic 类型。

    langgraph-checkpoint 4.x 对未注册类型的反序列化会告警，严格模式下直接阻断；
    这里把 schemas.__all__ 一次性登记，state 中的 IntentCard / LandscapeView 等才能随 checkpoint 往返。
    """
    return JsonPlusSerializer(allowed_msgpack_modules=[getattr(schemas, name) for name in schemas.__all__])


@contextmanager
def open_checkpointer(database_url: str) -> Iterator[PostgresSaver]:
    """与 PostgresSaver.from_conn_string 相同的连接参数，但注入 make_serde()。连接在 with 块内保持打开。"""
    with psycopg.connect(database_url, autocommit=True, prepare_threshold=0, row_factory=dict_row) as conn:
        yield PostgresSaver(conn, serde=make_serde())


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

    with open_checkpointer(database_url) as saver:
        saver.setup()
