"""run_eval 测试：graph_factory 注入 build_fake_app、embedder 用 FakeEmbedder，不依赖 PG / 网络 / 真实 key。

cli.py 由并行任务提供、可能尚不存在，因此这里同时断言：注入 graph_factory 时 run_eval 不会 import topic_agent.cli。
"""

from __future__ import annotations

import logging
import re
import sys
from collections.abc import Iterator
from itertools import count
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests.fake_app import build_fake_app
from tests.fakes import FakeChat, FakeEmbedder
from topic_agent.config import Settings
from topic_agent.eval.metrics import METRIC_COLUMNS, format_table
from topic_agent.eval.run_eval import run_eval
from topic_agent.logging_setup import LOGGER_NAME, set_session_id

CASE_IDS = ["case_001", "case_002", "case_003"]
UUID_RE = re.compile(r"[0-9a-f]{8}(-[0-9a-f]{4}){3}-[0-9a-f]{12}")


class _EventCollector(logging.Handler):
    """收集 topic_agent logger 的全部记录：结构化事件取 event_fields，普通消息取 level + message。"""

    def __init__(self) -> None:
        super().__init__()
        self.records: list[dict] = []

    def emit(self, record: logging.LogRecord) -> None:
        fields = getattr(record, "event_fields", None)
        if fields:
            self.records.append(fields)
        else:
            self.records.append({"level": record.levelname, "message": record.getMessage()})


@pytest.fixture
def event_log() -> Iterator[_EventCollector]:
    """挂内存 handler；结束后卸载新增 handler、恢复级别、清空 session_id。"""
    logger = logging.getLogger(LOGGER_NAME)
    saved_handlers = list(logger.handlers)
    saved_level = logger.level
    collector = _EventCollector()
    logger.addHandler(collector)
    logger.setLevel(logging.INFO)
    set_session_id("")
    yield collector
    for handler in list(logger.handlers):
        if handler not in saved_handlers:
            logger.removeHandler(handler)
            handler.close()
    logger.setLevel(saved_level)
    set_session_id("")


@pytest.fixture
def fake_deps(tmp_path: Path) -> SimpleNamespace:
    """run_eval 需要的假依赖：不读 .env 的 Settings、FakeEmbedder，以及各自独立的输出目录。"""
    return SimpleNamespace(
        settings=Settings(_env_file=None),
        embedder=FakeEmbedder(),
        reports_dir=tmp_path / "reports",
        out_dir=tmp_path / "eval" / "results",
        log_dir=tmp_path / "logs",
    )


def _fake_factory(reports_dir: Path, chat: FakeChat | None = None):
    """graph_factory 契约是 (graph, repo)，build_fake_app 返回 5 元组，这里只取前两个。"""
    built = build_fake_app(reports_dir, chat=chat) if chat else build_fake_app(reports_dir)
    return built[0], built[1]


def _events(collector: _EventCollector, event: str) -> list[dict]:
    return [record for record in collector.records if record.get("event") == event]


def _case_rows(collector: _EventCollector) -> list[dict]:
    return [record["metrics"] for record in _events(collector, "eval_case_end")]


# ---------- run_eval ----------


def test_run_eval_with_fakes_writes_results(fake_deps, event_log, capsys):
    path = run_eval(
        settings=fake_deps.settings,
        graph_factory=lambda settings: _fake_factory(fake_deps.reports_dir),
        out_dir=fake_deps.out_dir,
        embedder=fake_deps.embedder,
        log_dir=fake_deps.log_dir,
    )

    # 结果文件：<UTC 时间戳>.md
    assert path.parent == fake_deps.out_dir
    assert re.fullmatch(r"\d{8}T\d{6}Z\.md", path.name)

    # 3 个 case 全部跑完：start / end 事件成对，session_id 是互不相同的 UUID
    starts = _events(event_log, "eval_case_start")
    rows = _case_rows(event_log)
    assert [record["case_id"] for record in starts] == CASE_IDS
    assert [row["case_id"] for row in rows] == CASE_IDS
    assert len({record["session_id"] for record in starts}) == 3
    assert all(UUID_RE.fullmatch(record["session_id"]) for record in starts)
    assert all(row["task_completion"] == 1.0 for row in rows)
    assert all(row["latency_total_s"] >= 0.0 for row in rows)

    # 指标值：fake 数据下引用全部可验证、路径 4 条、检索 24 篇、provider / model 来自 llm_calls
    for row in rows:
        assert row["citation_verify_rate"] == 1.0
        assert row["hallucination_rate"] == 0.0
        assert row["json_schema_validity"] == 1.0
        assert row["path_count"] == 4
        assert row["path_distinctness"] >= 0.3
        assert row["retrieved_paper_count"] == 24
        assert row["provider"] == "fake"
        assert row["model"] == "fake-model"
    assert rows[0]["concept_coverage"] == 1.0  # fake 意图卡含 hallucination / detection
    assert rows[0]["must_find_recall"] == 0.0  # fake 文献标题不含 SelfCheckGrep 等

    # 文件头含 provider / model / 时间；表格含全部指标列与 3 行数据，并打印到 stdout
    text = path.read_text(encoding="utf-8")
    head = text.split("| case_id")[0]
    assert "provider" in head and "model" in head and "UTC" in head
    assert fake_deps.settings.llm_provider in head
    for column in METRIC_COLUMNS:
        assert f"| {column} |" in text
    assert text.count("\n| case_00") == 3
    assert "| case_id |" in capsys.readouterr().out

    # 每个 case 一个会话日志文件，报告落在 reports_dir；路径向量由传入的 embedder 计算
    log_names = sorted(p.name for p in fake_deps.log_dir.glob("*.jsonl"))
    assert log_names == sorted(f"{record['session_id']}.jsonl" for record in starts)
    assert len(list(fake_deps.reports_dir.glob("*.md"))) == 3
    assert len(fake_deps.embedder.calls[-1]) == 4


def test_run_eval_single_case_failure_continues(monkeypatch, fake_deps, event_log):
    # 注入 graph_factory 时不得 import cli：把模块占位为 None，任何 import 都会立刻报错
    monkeypatch.setitem(sys.modules, "topic_agent.cli", None)
    calls = count()

    def factory(settings):
        chat = FakeChat(fail_times=99) if next(calls) == 1 else None
        return _fake_factory(fake_deps.reports_dir, chat)

    path = run_eval(
        settings=fake_deps.settings,
        graph_factory=factory,
        out_dir=fake_deps.out_dir,
        embedder=fake_deps.embedder,
    )

    rows = _case_rows(event_log)
    assert [row["case_id"] for row in rows] == CASE_IDS
    assert rows[1]["task_completion"] == 0.0
    assert "LLMSchemaError" in rows[1]["error"]
    assert rows[0]["task_completion"] == 1.0
    assert rows[2]["task_completion"] == 1.0

    # 失败只记一条中文 warning，不影响后续 case
    warnings = [record for record in event_log.records if record.get("level") == "WARNING"]
    assert len(warnings) == 1
    assert "case_002" in warnings[0]["message"]

    text = path.read_text(encoding="utf-8")
    assert "LLMSchemaError" in text
    assert text.count("\n| case_00") == 3


# ---------- format_table ----------


def _cells(line: str) -> list[str]:
    return [cell.strip().replace("\\|", "|") for cell in re.split(r"(?<!\\)\|", line)[1:-1]]


def test_format_table_markdown():
    rows = [
        {"case_id": "case_001", "task_completion": 1.0, "citation_verify_rate": 0.8, "path_distinctness": 2 / 3},
        {"case_id": "case_002", "task_completion": 0.0, "citation_verify_rate": 1 / 3, "error": "ValueError('x | y')"},
    ]

    table = format_table(rows)
    lines = table.splitlines()

    assert len(lines) == 4
    header = _cells(lines[0])
    assert header == ["case_id", *METRIC_COLUMNS, "error"]
    assert _cells(lines[1]) == ["---"] * len(header)

    first = _cells(lines[2])
    second = _cells(lines[3])
    assert first[0] == "case_001"
    assert first[1] == "1.0"
    assert first[header.index("citation_verify_rate")] == "0.8"
    assert first[header.index("path_distinctness")] == "0.6667"
    assert first[header.index("json_schema_validity")] == ""  # 缺失的指标留空
    assert first[-1] == ""
    assert second[0] == "case_002"
    assert second[1] == "0.0"
    assert second[header.index("citation_verify_rate")] == "0.3333"
    assert second[-1] == "ValueError('x | y')"  # 单元格内的竖线已转义，不破坏表格结构
    assert lines[3].endswith("| ValueError('x \\| y') |")

    # 换行压成空格；空输入只剩表头
    assert _cells(format_table([{"case_id": "a", "error": "第一行\n第二行"}]).splitlines()[2])[-1] == "第一行 第二行"
    assert len(format_table([]).splitlines()) == 2
