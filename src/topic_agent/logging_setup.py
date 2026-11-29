"""JSONL 结构化日志：每会话一个 ``logs/<session_id>.jsonl``，外加控制台单行摘要（spec §4.10）。

事件统一经 ``log_event`` 写入命名 logger ``"topic_agent"`` 且不向 root 传播，这样 urllib3 / langchain 等
第三方噪音不会混进会话日志。字段字典放在 ``LogRecord.event_fields`` 里由 ``JsonlFormatter`` 序列化，
而不是直接塞进 ``extra``——否则字段名与 LogRecord 保留属性（name / msg / args / module / created …）重名会 KeyError。
"""

from __future__ import annotations

import functools
import json
import logging
import os
import time
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, TypeVar, cast

from langgraph.errors import GraphInterrupt
from pydantic import BaseModel

LOGGER_NAME = "topic_agent"
_SUMMARY_MAX_CHARS = 120
_COMMON_FIELDS = frozenset({"ts", "level", "session_id", "event"})

_session_id = ""

F = TypeVar("F", bound=Callable[[dict], dict])


def _resolve_level(level: str | None) -> int:
    name = (level or os.environ.get("LOG_LEVEL") or "INFO").upper()
    return logging.getLevelNamesMapping().get(name, logging.INFO)


def _get_logger() -> logging.Logger:
    logger = logging.getLogger(LOGGER_NAME)
    logger.propagate = False
    if logger.level == logging.NOTSET:
        logger.setLevel(_resolve_level(None))
    return logger


def set_session_id(session_id: str) -> None:
    """设置当前会话 id，供后续 ``log_event`` 写入 ``session_id`` 字段。"""
    global _session_id
    _session_id = session_id


_installed_handlers: list[logging.Handler] = []


def configure_logging(
    session_id: str, log_dir: Path = Path("logs"), level: str | None = None
) -> None:
    """幂等地配置会话日志：清理上次安装的 handler，挂 JSONL 文件 handler 与控制台 handler。

    只移除本函数上次安装的 handler，不碰别人挂在同一 logger 上的 handler（如测试的内存 handler）。
    ``level=None`` 时读 env ``LOG_LEVEL``（默认 INFO）。
    """
    log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)

    logger = _get_logger()
    for handler in _installed_handlers:
        logger.removeHandler(handler)
        handler.close()
    _installed_handlers.clear()
    logger.setLevel(_resolve_level(level))

    file_handler = logging.FileHandler(log_dir / f"{session_id}.jsonl", encoding="utf-8")
    file_handler.setFormatter(JsonlFormatter())
    logger.addHandler(file_handler)

    console_handler = logging.StreamHandler()
    console_handler.setFormatter(ConsoleFormatter())
    logger.addHandler(console_handler)
    _installed_handlers.extend([file_handler, console_handler])

    set_session_id(session_id)


def log_event(event: str, **fields: Any) -> None:
    """写一条 INFO 事件；字段名含 ``key`` 的 kwarg 一律丢弃，永不记录 API key。"""
    safe_fields = {key: value for key, value in fields.items() if "key" not in key.lower()}
    payload = {
        "ts": datetime.now(timezone.utc).isoformat(),
        "level": "INFO",
        "session_id": _session_id,
        "event": event,
        **safe_fields,
    }
    _get_logger().info(event, extra={"event_fields": payload})


def _summarize(value: Any) -> Any:
    if value is None:
        return "None"
    if isinstance(value, list):
        return len(value)
    if isinstance(value, BaseModel):
        return type(value).__name__
    return str(value)[:_SUMMARY_MAX_CHARS]


def _state_changes(before: dict, after: dict) -> dict[str, dict[str, Any]]:
    return {key: {"from": _summarize(before.get(key)), "to": _summarize(value)} for key, value in after.items()}


def _elapsed_ms(started: float) -> int:
    return int((time.perf_counter() - started) * 1000)


def logged_node(func: F) -> F:
    """装饰 LangGraph 节点：自动记录 node_start / node_end（含 state 变化摘要）；异常时记 node_error 并原样重抛。

    HIL 节点里的 ``interrupt()`` 以 ``GraphInterrupt`` 异常穿出，这是正常流程而非错误：原样放行、不记事件，
    ``hil_interrupt`` / ``hil_resume`` 事件由 CLI 负责记录。
    """

    @functools.wraps(func)
    def wrapper(state: dict) -> dict:
        node = func.__name__
        log_event("node_start", node=node)
        started = time.perf_counter()
        try:
            updates = func(state) or {}
        except GraphInterrupt:
            raise
        except Exception as exc:
            log_event("node_error", node=node, duration_ms=_elapsed_ms(started), error=repr(exc))
            raise
        log_event(
            "node_end",
            node=node,
            duration_ms=_elapsed_ms(started),
            state_changes=_state_changes(state, updates),
        )
        return updates

    return cast(F, wrapper)


class JsonlFormatter(logging.Formatter):
    """一行一个 JSON；有 ``event_fields`` 直接序列化，否则退化为 ``{ts, level, message}``。"""

    def format(self, record: logging.LogRecord) -> str:
        payload: Any = getattr(record, "event_fields", None)
        if payload is None:
            payload = {
                "ts": datetime.fromtimestamp(record.created, tz=timezone.utc).isoformat(),
                "level": record.levelname,
                "message": record.getMessage(),
            }
        return json.dumps(payload, ensure_ascii=False, default=str)


def _one_line(value: Any, limit: int = 80) -> str:
    text = " ".join(str(value).split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


class ConsoleFormatter(logging.Formatter):
    """控制台单行摘要：``[INFO] intent_node node_end (123ms) k=v``。"""

    def format(self, record: logging.LogRecord) -> str:
        fields = getattr(record, "event_fields", None)
        if fields is None:
            return f"[{record.levelname}] {record.getMessage()}"
        parts = [f"[{record.levelname}]"]
        if fields.get("node"):
            parts.append(str(fields["node"]))
        parts.append(str(fields.get("event", record.getMessage())))
        if "duration_ms" in fields:
            parts.append(f"({fields['duration_ms']}ms)")
        parts.extend(
            f"{key}={_one_line(value)}"
            for key, value in fields.items()
            if key not in _COMMON_FIELDS and key not in ("node", "duration_ms")
        )
        return " ".join(parts)


__all__ = [
    "LOGGER_NAME",
    "ConsoleFormatter",
    "JsonlFormatter",
    "configure_logging",
    "log_event",
    "logged_node",
    "set_session_id",
]
