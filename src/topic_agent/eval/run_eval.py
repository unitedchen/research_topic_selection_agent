"""评估脚本（spec §4.8）：对每个 golden case 自动走完两个 HIL 点（意图一律 approve、路径选加权分最高的一条），
收集终态 state 与 evidence 计算指标，打印 Markdown 表并写入 ``eval/results/<UTC 时间戳>.md``。

单 case 的任何异常只记为 ``task_completion=0`` 并继续下一个。``cli.build_app`` 只在函数体内延迟 import，
保证 cli.py 尚不存在时本模块仍可 import、测试仍可用注入的 graph_factory 跑通。
"""

from __future__ import annotations

import logging
import sys
import time
import uuid
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from langgraph.types import Command

from topic_agent.config import KNOWN_EMBEDDING_PROVIDERS, Settings, SettingsError, load_settings
from topic_agent.embedding import get_embedding_client
from topic_agent.eval.metrics import GoldenCase, Metrics, compute_metrics, format_table, load_golden_cases
from topic_agent.logging_setup import LOGGER_NAME, configure_logging, log_event, set_session_id
from topic_agent.llm import PROVIDERS
from topic_agent.schemas import CandidatePath, UserInput

GraphFactory = Callable[[Settings], tuple[Any, Any]]

RECURSION_LIMIT = 50
RESULTS_DIR = Path("eval/results")
LOG_DIR = Path("logs")

logger = logging.getLogger(LOGGER_NAME)

__all__ = ["LOG_DIR", "RECURSION_LIMIT", "RESULTS_DIR", "GraphFactory", "main", "run_eval"]


def _default_graph_factory(settings: Settings) -> tuple[Any, Any]:
    from topic_agent.cli import build_app  # noqa: PLC0415 - 延迟 import：cli.py 由并行任务提供，可能尚不存在

    return build_app(settings)


def _pending_interrupt(graph: Any, config: dict) -> dict:
    interrupts = [interrupt for task in graph.get_state(config).tasks for interrupt in task.interrupts]
    if not interrupts:
        raise RuntimeError("图在到达 HIL 确认点之前就已停止，无法自动恢复")
    return interrupts[0].value


def _run_graph(graph: Any, session_id: str, user_input: UserInput) -> dict:
    """跑完整张图：intent 一律 approve，path 选加权分最高的 1 条；返回终态 state。"""
    config = {"configurable": {"thread_id": session_id}, "recursion_limit": RECURSION_LIMIT}
    initial = {"session_id": session_id, "user_input": user_input, "warnings": [], "llm_calls": []}
    graph.invoke(initial, config)

    payload = _pending_interrupt(graph, config)
    if payload.get("kind") != "intent":
        raise RuntimeError(f"第一个 HIL 点应为 intent，实际为 {payload.get('kind')!r}")
    graph.invoke(Command(resume={"decision": "approve"}), config)

    payload = _pending_interrupt(graph, config)
    if payload.get("kind") != "path":
        raise RuntimeError(f"第二个 HIL 点应为 path，实际为 {payload.get('kind')!r}")
    candidates = payload["matrix"].paths or payload.get("paths") or []
    graph.invoke(Command(resume={"selected_ids": [path.path_id for path in candidates[:1]]}), config)
    return graph.get_state(config).values


def _path_text(path: CandidatePath) -> str:
    return f"{path.title} {path.research_question} {path.approach}"


def _evaluate_case(
    graph: Any,
    repo: Any,
    session_id: str,
    case: GoldenCase,
    settings: Settings,
    embedder: Any,
    started: float,
) -> Metrics:
    """跑完一个 case 并算指标；latency 从 started 计到图跑完为止，不含取数与指标计算。"""
    repo.create_session(session_id, case.query)
    final = _run_graph(graph, session_id, case.query)
    latency = time.perf_counter() - started

    evidence = repo.get_evidence(session_id)
    titles = {paper.paper_id: paper.title for paper in repo.get_papers(final.get("retrieved_paper_ids") or [])}
    paths = final.get("paths") or []
    vectors = (
        (embedder or get_embedding_client(settings)).embed([_path_text(path) for path in paths]) if paths else None
    )

    metrics = {"case_id": case.case_id, **compute_metrics(final, evidence, case, titles, vectors)}
    metrics["latency_total_s"] = latency
    return metrics


def _mark_failed(repo: Any, session_id: str) -> None:
    """失败的会话标成 failed（与 CLI 一致）；标记本身出错不能反过来中断评估。"""
    try:
        repo.set_session_status(session_id, "failed")
    except Exception:  # noqa: BLE001
        logger.warning("会话 %s 标记 failed 失败", session_id, exc_info=True)


def _model_name(settings: Settings, provider: str, override: str = "") -> str:
    try:
        return override or settings.chat_model(provider) or PROVIDERS[provider].default_model
    except (SettingsError, KeyError):
        return override


def _header_lines(
    settings: Settings, sessions: list[tuple[GoldenCase, str]], now: datetime, log_dir: Path | None
) -> list[str]:
    provider = settings.llm_provider
    reasoning_provider = settings.llm_reasoning_provider or provider
    reasoning_note = (
        "" if (settings.llm_reasoning_provider or settings.llm_model_reasoning) else "（未单独配置，同 chat 档）"
    )
    embedding = settings.embedding_provider
    embedding_model = (
        getattr(settings, f"{embedding}_embedding_model", "") if embedding in KNOWN_EMBEDDING_PROVIDERS else ""
    )
    sessions_text = "；".join(
        f"{case.case_id} → {session_id}" + (f"（{Path(log_dir) / f'{session_id}.jsonl'}）" if log_dir is not None else "")
        for case, session_id in sessions
    )
    return [
        "# 科研选题 Agent 评估结果",
        "",
        f"- 时间（UTC）：{now:%Y-%m-%d %H:%M:%S}Z",
        f"- chat provider：{provider}",
        f"- model：{_model_name(settings, provider)}",
        f"- reasoning 档：{reasoning_provider} / {_model_name(settings, reasoning_provider, settings.llm_model_reasoning)}"
        f"{reasoning_note}",
        f"- embedding provider：{embedding}（{embedding_model}）",
        "- golden cases：" + "、".join(f"{case.case_id}（{case.difficulty}）" for case, _ in sessions),
        f"- 会话：{sessions_text}",
    ]


def run_eval(
    settings: Settings | None = None,
    graph_factory: GraphFactory | None = None,
    out_dir: Path = RESULTS_DIR,
    embedder: Any = None,
    log_dir: Path | None = None,
) -> Path:
    """跑完全部 golden case，表格打印到 stdout 并写入 ``out_dir/<UTC 时间戳>.md``，返回该文件路径。

    ``graph_factory`` 为 None 时延迟 import ``cli.build_app``；``embedder`` 为 None 时按 settings 构造
    （只在需要算路径向量时才会构造）。``log_dir`` 给定时每个 case 用自己的 session_id 配置 JSONL 日志
    （spec §4.10），不给则只设置 session_id、不碰 handler。
    """
    settings = settings if settings is not None else load_settings()
    factory = graph_factory or _default_graph_factory
    now = datetime.now(UTC)
    out_path = Path(out_dir) / f"{now:%Y%m%dT%H%M%SZ}.md"

    rows: list[Metrics] = []
    sessions: list[tuple[GoldenCase, str]] = []
    for case in load_golden_cases():
        # PostgresRepository 的 create_session 要求 UUID，可读的 case 标识靠事件与结果文件头关联
        session_id = str(uuid.uuid4())
        sessions.append((case, session_id))
        if log_dir is not None:
            configure_logging(session_id, log_dir=Path(log_dir))
        else:
            set_session_id(session_id)
        log_event("eval_case_start", case_id=case.case_id, difficulty=case.difficulty)

        repo = None
        started = time.perf_counter()
        try:
            graph, repo = factory(settings)
            metrics = _evaluate_case(graph, repo, session_id, case, settings, embedder, started)
        except Exception as exc:  # noqa: BLE001 - 单 case 失败不中断评估
            if repo is not None:
                _mark_failed(repo, session_id)
            logger.warning("评估 case %s 失败，已记为 task_completion=0 并继续下一个：%r", case.case_id, exc)
            metrics = {"case_id": case.case_id, "task_completion": 0.0, "error": repr(exc)}
        log_event("eval_case_end", case_id=case.case_id, metrics=metrics)
        rows.append(metrics)

    table = format_table(rows)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(_header_lines(settings, sessions, now, log_dir)) + "\n\n" + table + "\n", encoding="utf-8")
    print(table)
    print(f"\n结果已写入 {out_path}")
    return out_path


def main() -> int:
    """``uv run eval`` 入口：先校验配置再跑评估；配置缺失或运行失败时打印中文错误并以 1 退出。"""
    settings = load_settings()
    try:
        settings.validate_for_run()
    except SettingsError as exc:
        print(f"配置校验失败，无法运行评估：{exc}", file=sys.stderr)
        return 1
    try:
        run_eval(settings, log_dir=LOG_DIR)
    except Exception as exc:  # noqa: BLE001 - 入口统一转成中文错误与非零退出码，不向用户抛 traceback
        print(f"评估运行失败：{exc!r}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
