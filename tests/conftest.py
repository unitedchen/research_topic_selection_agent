"""pytest 公共 fixture。

集成测试（``@pytest.mark.integration``）依赖 ``pg_dsn``：读 ``TEST_DATABASE_URL``
（默认本地 ``topic_agent_test`` 库），连不上时 skip 而非 fail，保证无 PG 的机器上
``uv run pytest`` 仍然全绿。
"""

from __future__ import annotations

import os

import pytest

DEFAULT_TEST_DSN = "postgresql://localhost:5432/topic_agent_test"


@pytest.fixture(scope="session")
def pg_dsn() -> str:
    dsn = os.environ.get("TEST_DATABASE_URL", DEFAULT_TEST_DSN)
    try:
        import psycopg

        with psycopg.connect(dsn, connect_timeout=2):
            pass
    except Exception:  # noqa: BLE001 - 任何连接错误都视为 PG 不可用
        pytest.skip("PostgreSQL 不可用，跳过集成测试")
    return dsn
