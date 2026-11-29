"""pytest 公共 fixture。

- ``hermetic_settings``：所有测试不读仓库根目录的 ``.env``，也不受 shell 同名变量影响。
  评估者按 README 配好真实 key 之后 ``uv run pytest`` 仍必须全绿；需要 ``.env`` 行为的用例自己写临时文件并显式传入。
- ``pg_dsn``：集成测试（``@pytest.mark.integration``）读 ``TEST_DATABASE_URL``（默认本地 ``topic_agent_test`` 库），
  连不上时 skip 而非 fail，保证无 PG 的机器上 ``uv run pytest`` 仍然全绿。
"""

from __future__ import annotations

import os

import pytest

from topic_agent.config import Settings

DEFAULT_TEST_DSN = "postgresql://localhost:5432/topic_agent_test"
_PASSTHROUGH_ENV = {"TEST_DATABASE_URL"}


@pytest.fixture(autouse=True)
def hermetic_settings(monkeypatch):
    monkeypatch.setitem(Settings.model_config, "env_file", None)
    for name in Settings.model_fields:
        if name not in _PASSTHROUGH_ENV:
            monkeypatch.delenv(name.upper(), raising=False)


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
