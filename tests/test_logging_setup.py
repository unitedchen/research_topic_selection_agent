"""logging_setup 单元测试：事件断言全部走内存 handler，不依赖文件系统；configure 测试只用 tmp_path。"""

from __future__ import annotations

import json
import logging
from datetime import datetime
from pathlib import Path

import pytest
from langgraph.errors import GraphInterrupt
from pydantic import BaseModel

from topic_agent import logging_setup as ls
from topic_agent.logging_setup import JsonlFormatter, logged_node


class MemoryHandler(logging.Handler):
    """把 LogRecord 原样存进 list，供测试直接读 record.event_fields。"""

    def __init__(self) -> None:
        super().__init__()
        self.records: list[logging.LogRecord] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(record)


@pytest.fixture
def clean_logger():
    """快照 topic_agent logger；测试结束后卸载新增 handler、恢复级别、清空 session_id。"""
    logger = logging.getLogger("topic_agent")
    saved_handlers = list(logger.handlers)
    saved_level = logger.level
    ls.set_session_id("")
    yield logger
    for handler in list(logger.handlers):
        if handler not in saved_handlers:
            logger.removeHandler(handler)
            handler.close()
    logger.setLevel(saved_level)
    ls.set_session_id("")


@pytest.fixture
def memory_handler(clean_logger):
    handler = MemoryHandler()
    clean_logger.addHandler(handler)
    clean_logger.setLevel(logging.INFO)
    return handler


def events(handler: MemoryHandler, event: str) -> list[dict]:
    return [
        r.event_fields
        for r in handler.records
        if getattr(r, "event_fields", None) and r.event_fields["event"] == event
    ]


def event_names(handler: MemoryHandler) -> list[str]:
    return [r.event_fields["event"] for r in handler.records if getattr(r, "event_fields", None)]


# ---------- log_event ----------


def test_log_event_writes_json_line_with_common_fields(memory_handler):
    ls.log_event(
        "llm_call_end",
        node="path_gen",
        latency_ms=812,
        usage={"prompt_tokens": 10, "completion_tokens": 5},
    )

    records = events(memory_handler, "llm_call_end")
    assert len(records) == 1
    rec = records[0]
    assert set(rec) == {"ts", "level", "session_id", "event", "node", "latency_ms", "usage"}
    assert rec["level"] == "INFO"
    assert rec["session_id"] == ""  # 未 configure 时为空串
    assert rec["node"] == "path_gen"
    assert rec["latency_ms"] == 812
    assert rec["usage"] == {"prompt_tokens": 10, "completion_tokens": 5}
    assert datetime.fromisoformat(rec["ts"]).tzinfo is not None

    record = memory_handler.records[0]
    assert record.name == "topic_agent"
    assert record.levelno == logging.INFO
    assert logging.getLogger("topic_agent").propagate is False


def test_log_event_tolerates_logrecord_reserved_field_names(memory_handler):
    ls.log_event("odd", name="foo", module="bar", msg="baz", args=[1], created="z", pathname="p")

    rec = events(memory_handler, "odd")[0]
    assert rec["name"] == "foo"
    assert rec["module"] == "bar"
    assert rec["msg"] == "baz"
    assert rec["args"] == [1]
    assert rec["created"] == "z"
    assert rec["pathname"] == "p"
    assert isinstance(json.loads(JsonlFormatter().format(memory_handler.records[0])), dict)


def test_log_event_never_writes_api_keys(memory_handler):
    ls.log_event(
        "llm_call",
        api_key="sk-secret",
        GLM_API_KEY="sk-glm",
        s2_api_key="sk-s2",
        other="x",
        model="deepseek-chat",
    )

    rec = events(memory_handler, "llm_call")[0]
    serialized = JsonlFormatter().format(memory_handler.records[0])
    assert "sk-" not in serialized
    assert "api_key" not in rec
    assert "GLM_API_KEY" not in rec
    assert "s2_api_key" not in rec
    assert rec["other"] == "x"
    assert rec["model"] == "deepseek-chat"


def test_session_id_comes_from_set_and_explicit_field_wins(memory_handler):
    ls.set_session_id("sess-42")
    ls.log_event("node_start", node="intent_node")
    assert events(memory_handler, "node_start")[0]["session_id"] == "sess-42"

    # spec 的 session_start / session_end 把 session_id 列为关键字段，显式传入应优先
    ls.log_event("session_start", session_id="explicit")
    assert events(memory_handler, "session_start")[0]["session_id"] == "explicit"


# ---------- logged_node ----------


class _Card(BaseModel):
    goal: str


def test_logged_node_records_state_change_summary(memory_handler):
    @logged_node
    def intent_node(state: dict) -> dict:
        return {"intent_card": _Card(goal="x"), "warnings": ["w1"], "note": "a" * 200}

    assert intent_node.__name__ == "intent_node"

    before = {"intent_card": None, "warnings": ["old"], "note": "short", "untouched": 1}
    result = intent_node(before)

    assert result == {"intent_card": _Card(goal="x"), "warnings": ["w1"], "note": "a" * 200}
    assert event_names(memory_handler) == ["node_start", "node_end"]

    starts = events(memory_handler, "node_start")
    assert len(starts) == 1
    assert starts[0]["node"] == "intent_node"

    ends = events(memory_handler, "node_end")
    assert len(ends) == 1
    assert ends[0]["node"] == "intent_node"
    assert isinstance(ends[0]["duration_ms"], int)
    assert ends[0]["state_changes"] == {
        "intent_card": {"from": "None", "to": "_Card"},
        "warnings": {"from": 1, "to": 1},
        "note": {"from": "short", "to": "a" * 120},
    }


def test_logged_node_lists_recorded_as_length(memory_handler):
    @logged_node
    def retrieve_node(state: dict) -> dict:
        return {
            "retrieved_paper_ids": [f"p{i}" for i in range(143)],
            "clusters": [1, 2, 3, 4],  # 输入 state 里没有这个 key
        }

    retrieve_node({"retrieved_paper_ids": []})

    changes = events(memory_handler, "node_end")[0]["state_changes"]
    assert changes["retrieved_paper_ids"] == {"from": 0, "to": 143}
    assert changes["clusters"] == {"from": "None", "to": 4}


def test_logged_node_reraises_and_logs_error(memory_handler):
    @logged_node
    def boom(state: dict) -> dict:
        raise ValueError("bad state")

    with pytest.raises(ValueError, match="bad state"):
        boom({})

    assert event_names(memory_handler) == ["node_start", "node_error"]
    errors = events(memory_handler, "node_error")
    assert len(errors) == 1
    assert errors[0]["node"] == "boom"
    assert errors[0]["error"] == "ValueError('bad state')"
    assert isinstance(errors[0]["duration_ms"], int)
    assert events(memory_handler, "node_end") == []


def test_logged_node_lets_graph_interrupt_pass_silently(memory_handler):
    # interrupt() 在 runnable 上下文之外只会抛 RuntimeError，所以这里直接抛它内部使用的 GraphInterrupt
    sentinel = GraphInterrupt(())

    @logged_node
    def hil_intent_node(state: dict) -> dict:
        raise sentinel

    with pytest.raises(GraphInterrupt) as info:
        hil_intent_node({"session_id": "s1"})

    assert info.value is sentinel
    assert event_names(memory_handler) == ["node_start"]


# ---------- JsonlFormatter ----------


def test_jsonl_formatter_is_one_line_json():
    record = logging.LogRecord("topic_agent", logging.INFO, __file__, 1, "plain %s", ("msg",), None)
    out = JsonlFormatter().format(record)
    assert "\n" not in out
    obj = json.loads(out)
    assert set(obj) == {"ts", "level", "message"}
    assert obj["level"] == "INFO"
    assert obj["message"] == "plain msg"
    assert datetime.fromisoformat(obj["ts"]).tzinfo is not None

    # message 本身含换行也不能把 JSONL 撑成多行
    record = logging.LogRecord("topic_agent", logging.INFO, __file__, 1, "line1\nline2", None, None)
    assert "\n" not in JsonlFormatter().format(record)


def test_jsonl_formatter_serializes_event_fields_with_fallbacks():
    record = logging.LogRecord("topic_agent", logging.INFO, __file__, 1, "verify", None, None)
    record.event_fields = {
        "ts": "2026-11-27T00:00:00+00:00",
        "level": "INFO",
        "session_id": "s",
        "event": "verify",
        "invalid_ids": ["a"],
        "when": datetime(2026, 11, 27, 12, 0, 0),
        "label": "中文",
    }
    out = JsonlFormatter().format(record)
    assert "\n" not in out
    assert "中文" in out  # ensure_ascii=False
    obj = json.loads(out)
    assert obj["event"] == "verify"
    assert obj["invalid_ids"] == ["a"]
    assert obj["when"] == "2026-11-27 12:00:00"  # default=str 兜底
    assert obj["label"] == "中文"


# ---------- configure_logging ----------


def test_configure_logging_writes_file_and_is_idempotent(tmp_path, clean_logger, monkeypatch):
    monkeypatch.delenv("LOG_LEVEL", raising=False)
    foreign_handlers = [h for h in clean_logger.handlers]  # 例如 pytest 的 LogCaptureHandler，不属于本模块
    ls.configure_logging("sess-1", log_dir=tmp_path)
    first_installed = list(ls._installed_handlers)
    ls.configure_logging("sess-1", log_dir=tmp_path)
    second_installed = list(ls._installed_handlers)

    # 上次安装的 handler 全部卸载并关闭（文件 handler 的 stream 已释放）；外部 handler 原样保留
    assert all(h not in clean_logger.handlers for h in first_installed)
    assert all(
        getattr(h, "stream", None) is None for h in first_installed if isinstance(h, logging.FileHandler)
    )
    assert all(h in clean_logger.handlers for h in foreign_handlers)

    file_handlers = [h for h in second_installed if isinstance(h, logging.FileHandler)]
    console_handlers = [h for h in second_installed if type(h) is logging.StreamHandler]
    assert len(file_handlers) == 1
    assert len(console_handlers) == 1
    assert all(h in clean_logger.handlers for h in second_installed)
    assert clean_logger.level == logging.INFO
    assert isinstance(file_handlers[0].formatter, JsonlFormatter)

    path = tmp_path / "sess-1.jsonl"
    assert path.exists()
    assert Path(file_handlers[0].baseFilename) == path

    ls.log_event("node_start", node="intent_node")
    ls.log_event(
        "node_end",
        node="intent_node",
        duration_ms=5,
        state_changes={"intent_card": {"from": "None", "to": "IntentCard"}},
    )
    file_handlers[0].flush()

    lines = path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    parsed = [json.loads(line) for line in lines]
    assert [p["event"] for p in parsed] == ["node_start", "node_end"]
    assert all(p["session_id"] == "sess-1" for p in parsed)
    assert parsed[1]["state_changes"]["intent_card"]["to"] == "IntentCard"


def test_configure_logging_reads_log_level_from_env(tmp_path, clean_logger, monkeypatch):
    nested = tmp_path / "nested" / "logs"

    monkeypatch.setenv("LOG_LEVEL", "DEBUG")
    ls.configure_logging("s", log_dir=nested, level=None)
    assert clean_logger.level == logging.DEBUG
    assert nested.exists()

    ls.configure_logging("s", log_dir=nested, level="WARNING")
    assert clean_logger.level == logging.WARNING

    monkeypatch.delenv("LOG_LEVEL")
    ls.configure_logging("s", log_dir=nested, level=None)
    assert clean_logger.level == logging.INFO


def test_configure_logging_console_summary_is_single_line(tmp_path, clean_logger, capsys):
    ls.configure_logging("s", log_dir=tmp_path)
    ls.log_event("node_end", node="intent_node", duration_ms=123, state_changes={"a": {"from": 0, "to": 1}})
    ls.log_event("llm_call_end", node="path_gen", latency_ms=812)

    err = capsys.readouterr().err
    lines = err.strip().splitlines()
    assert len(lines) == 2
    assert "[INFO]" in lines[0]
    assert "intent_node" in lines[0]
    assert "node_end" in lines[0]
    assert "(123ms)" in lines[0]
    assert "llm_call_end" in lines[1]
    assert "latency_ms=812" in lines[1]
