"""CLI 入口（spec §4.1 / §4.4）：驱动 graph.stream，在 interrupt() 处真阻塞等待用户，--resume 从 checkpoint 续跑，--list 列会话。

HIL 事件（hil_interrupt / hil_resume）只在这里记录：节点层的 interrupt() 对日志是透明的，
只有 CLI 知道用户等了多久、做了什么决定。
"""

from __future__ import annotations

import argparse
import atexit
import re
import sys
import time
import uuid
from collections.abc import Callable
from contextlib import ExitStack
from pathlib import Path
from typing import Any

from langgraph.types import Command

from topic_agent.config import Settings, SettingsError, load_settings
from topic_agent.db import get_engine, init_db, open_checkpointer
from topic_agent.embedding import get_embedding_client
from topic_agent.graph.build import build_graph
from topic_agent.graph.nodes.compare import build_compare_node
from topic_agent.graph.nodes.hil import build_hil_intent_node, build_hil_path_node
from topic_agent.graph.nodes.intent import build_intent_node
from topic_agent.graph.nodes.landscape import build_landscape_node
from topic_agent.graph.nodes.path_gen import build_path_gen_node
from topic_agent.graph.nodes.report import build_report_node
from topic_agent.graph.nodes.retrieval import build_retrieval_node
from topic_agent.llm import get_chat_model
from topic_agent.logging_setup import configure_logging, log_event
from topic_agent.repository import PostgresRepository, Repository
from topic_agent.schemas import CandidatePath, ComparisonMatrix, IntentCard, UserInput
from topic_agent.sources.s2 import S2Client

LOG_DIR = Path("logs")
REPORTS_DIR = Path("reports")
RECURSION_LIMIT = 50
MAX_SELECTED_PATHS = 2
INTERRUPT_EXIT_CODE = 130
_IDEA_TRUNCATE = 40

_stack = ExitStack()
atexit.register(_stack.close)


# ---------- 交互 ----------


def prompt_user_input(input_fn: Callable[[str], str] | None = None, output_fn: Callable[[str], None] = print) -> UserInput:
    input_fn = input_fn or input
    while True:
        idea = input_fn("研究想法: ").strip()
        if idea:
            break
        output_fn("研究想法不能为空。")
    field = input_fn("领域 [默认 NLP]: ").strip() or "NLP"
    timeframe = input_fn("时间约束 [可选，如 1 semester]: ").strip() or None
    raw_constraints = input_fn("资源约束 [可选，逗号分隔，如 4xA100]: ").strip()
    constraints = [part.strip() for part in re.split(r"[,，]", raw_constraints) if part.strip()]
    return UserInput(research_idea=idea, field=field, timeframe=timeframe, resource_constraints=constraints)


def _render_intent_card(card: IntentCard) -> str:
    start, end = card.time_window
    lines = [
        "── 意图卡 ──────────────────────────────",
        f"核心问题: {card.core_question}",
        f"关键概念: {', '.join(card.key_concepts)}",
        f"检索式: {card.search_query}",
        f"年份范围: {start}-{end}",
    ]
    if card.ambiguity_notes:
        lines.append("歧义标记:")
        lines.extend(f"  - {note}" for note in card.ambiguity_notes)
    else:
        lines.append("歧义标记: 无")
    lines.append("────────────────────────────────────────")
    return "\n".join(lines)


_YEAR_RANGE_RE = re.compile(r"(\d{4})\D+(\d{4})")


def _parse_year_range(text: str) -> tuple[int, int] | None:
    match = _YEAR_RANGE_RE.fullmatch(text.strip())
    if not match:
        return None
    start, end = int(match.group(1)), int(match.group(2))
    return (start, end) if start <= end else None


def _edit_intent_card(
    card: IntentCard, input_fn: Callable[[str], str], output_fn: Callable[[str], None]
) -> IntentCard:
    core_question = input_fn(f"核心问题 [{card.core_question}]: ").strip() or card.core_question
    raw_concepts = input_fn(f"关键概念，逗号分隔 [{', '.join(card.key_concepts)}]: ").strip()
    key_concepts = [part.strip() for part in re.split(r"[,，]", raw_concepts) if part.strip()] or list(
        card.key_concepts
    )
    search_query = input_fn(f"检索式 [{card.search_query}]: ").strip() or card.search_query
    time_window = card.time_window
    while True:
        raw_window = input_fn(f"年份范围，如 2021-2026 [{card.time_window[0]}-{card.time_window[1]}]: ").strip()
        if not raw_window:
            break
        parsed = _parse_year_range(raw_window)
        if parsed:
            time_window = parsed
            break
        output_fn("年份范围格式应为 起始年-结束年（如 2021-2026），且起始年不能大于结束年。")
    current_notes = "; ".join(card.ambiguity_notes) or "无"
    raw_notes = input_fn(f"歧义标记，分号分隔，- 表示无 [{current_notes}]: ").strip()
    if raw_notes in {"-", "无"}:
        ambiguity_notes: list[str] = []
    elif not raw_notes:
        ambiguity_notes = list(card.ambiguity_notes)
    else:
        ambiguity_notes = [part.strip() for part in re.split(r"[;；]", raw_notes) if part.strip()]
    return IntentCard(
        core_question=core_question,
        key_concepts=key_concepts,
        search_query=search_query,
        time_window=time_window,
        ambiguity_notes=ambiguity_notes,
    )


def confirm_intent_card(
    card: IntentCard, input_fn: Callable[[str], str] | None = None, output_fn: Callable[[str], None] = print
) -> dict:
    input_fn = input_fn or input
    output_fn(_render_intent_card(card))
    current = card
    while True:
        choice = input_fn("[a] 确认  [e] 修改  [r] 重新输入: ").strip().lower()
        if choice == "a":
            if current is card:
                return {"decision": "approve"}
            return {"decision": "edit", "card": current}
        if choice == "e":
            current = _edit_intent_card(current, input_fn, output_fn)
            output_fn(_render_intent_card(current))
            continue
        if choice == "r":
            return {"decision": "restart"}
        output_fn("无效输入：请输入 a / e / r。")


def _render_matrix(matrix: ComparisonMatrix, paths: list[CandidatePath]) -> str:
    by_id = {path.path_id: path for path in paths}
    lines = ["── 对比矩阵 ────────────────────────────", "序号 | 路径 | 标题 | 新颖度 | 可行性 | 影响 | 风险 | 加权"]
    for rank, compared in enumerate(matrix.paths, start=1):
        candidate = by_id.get(compared.path_id)
        title = candidate.title if candidate else "-"
        novelty = f"{candidate.novelty.score:.1f}" if candidate else "-"
        feasibility = f"{candidate.feasibility.score:.1f}" if candidate else "-"
        lines.append(
            f"{rank} | {compared.path_id} | {title} | {novelty} | {feasibility} "
            f"| {compared.impact.score:.1f} | {compared.risk.score:.1f} | {compared.weighted_score:.1f}"
        )
    lines.append("────────────────────────────────────────")
    return "\n".join(lines)


def select_paths(
    matrix: ComparisonMatrix,
    paths: list[CandidatePath],
    input_fn: Callable[[str], str] | None = None,
    output_fn: Callable[[str], None] = print,
) -> list[str]:
    input_fn = input_fn or input
    output_fn(_render_matrix(matrix, paths))
    total = len(matrix.paths)
    while True:
        raw = input_fn("选择 1-2 条深入 [如 1,3]: ").strip()
        tokens = [token for token in re.split(r"[,，\s]+", raw) if token]
        if not tokens or not all(token.isdigit() for token in tokens):
            output_fn("无效输入：请输入序号，多条用逗号分隔，如 1,3。")
            continue
        numbers = [int(token) for token in tokens]
        if any(number < 1 or number > total for number in numbers):
            output_fn(f"无效输入：序号超出范围 1-{total}。")
            continue
        if len(numbers) > MAX_SELECTED_PATHS:
            output_fn(f"无效输入：最多选择 {MAX_SELECTED_PATHS} 条。")
            continue
        if len(set(numbers)) != len(numbers):
            output_fn("无效输入：序号重复。")
            continue
        return [matrix.paths[number - 1].path_id for number in numbers]


# ---------- 驱动图 ----------


def _pending_interrupts(graph: Any, config: dict) -> list:
    snapshot = graph.get_state(config)
    return [interrupt for task in snapshot.tasks for interrupt in task.interrupts]


def _payload_summary(payload: dict) -> str:
    if payload.get("kind") == "intent":
        card = payload.get("card")
        return f"search_query={getattr(card, 'search_query', None)!r}"
    return f"{len(payload.get('paths') or [])} 条候选路径"


def _print_progress(node: str, update: dict, output_fn: Callable[[str], None]) -> None:
    if node == "retrieval":
        output_fn(f"检索到 {len(update.get('retrieved_paper_ids') or [])} 篇")
    elif node == "landscape":
        landscape = update.get("landscape")
        output_fn(f"全景：{len(getattr(landscape, 'clusters', []))} 个主题簇")
    elif node == "path_gen":
        output_fn(f"生成候选路径 {len(update.get('paths') or [])} 条")
    elif node == "report" and update.get("report_path"):
        output_fn(f"报告已生成：{update['report_path']}")


def _stream(graph: Any, command: Any, config: dict, output_fn: Callable[[str], None]) -> None:
    for chunk in graph.stream(command, config, stream_mode="updates"):
        for node, update in chunk.items():
            if isinstance(update, dict):
                _print_progress(node, update, output_fn)


def run_graph(
    graph: Any,
    session_id: str,
    repo: Any,
    input_fn: Callable[[str], str] | None = None,
    output_fn: Callable[[str], None] = print,
    initial: dict | None = None,
) -> str | None:
    """跑图并在每个 interrupt 处阻塞等待用户；返回报告路径，用户选择重新输入时返回 None。

    KeyboardInterrupt 不捕获：用户在中断点 Ctrl-C 退出，会话状态保持 awaiting_*，供 --resume 继续。
    """
    input_fn = input_fn or input
    config = {"configurable": {"thread_id": session_id}, "recursion_limit": RECURSION_LIMIT}
    try:
        _stream(graph, initial, config, output_fn)
        while True:
            interrupts = _pending_interrupts(graph, config)
            if not interrupts:
                break
            payload = interrupts[0].value
            kind = payload.get("kind")
            log_event("hil_interrupt", point=kind, payload_summary=_payload_summary(payload))
            waited_from = time.perf_counter()
            if kind == "intent":
                decision = confirm_intent_card(payload["card"], input_fn=input_fn, output_fn=output_fn)
                resume = decision
            else:
                selected = select_paths(payload["matrix"], payload["paths"], input_fn=input_fn, output_fn=output_fn)
                decision = {"decision": "select"}
                resume = {"selected_ids": selected}
            log_event(
                "hil_resume",
                point=kind,
                decision=decision["decision"],
                waited_s=round(time.perf_counter() - waited_from, 3),
            )
            if decision["decision"] == "restart":
                repo.set_session_status(session_id, "failed")
                return None
            repo.set_session_status(session_id, "running")
            _stream(graph, Command(resume=resume), config, output_fn)
        return graph.get_state(config).values.get("report_path")
    except Exception as exc:
        repo.set_session_status(session_id, "failed")
        log_event("session_failed", error=repr(exc))
        raise


# ---------- 依赖组装 ----------


def build_repo(settings: Settings) -> Repository:
    return PostgresRepository(get_engine(settings.database_url))


def build_app(
    settings: Settings,
    *,
    reports_dir: Path = REPORTS_DIR,
    checkpointer: Any | None = None,
    repo: Repository | None = None,
) -> tuple[Any, Repository]:
    """组装真实依赖并拼图，返回 (graph, repo)。不调 init_db，由调用方在此之前完成。

    S2 客户端与默认打开的 PostgresSaver 连接保持到进程结束（atexit 统一关闭）。
    """
    chat = get_chat_model(settings)
    reasoning = get_chat_model(settings, "reasoning")
    embedder = get_embedding_client(settings)
    s2 = S2Client(api_key=settings.s2_api_key or None)
    _stack.callback(getattr(s2, "close", lambda: None))
    repo = repo if repo is not None else PostgresRepository(get_engine(settings.database_url))
    if checkpointer is None:
        checkpointer = _stack.enter_context(open_checkpointer(settings.database_url))
    graph = build_graph(
        intent=build_intent_node(chat),
        hil_intent=build_hil_intent_node(repo),
        retrieval=build_retrieval_node(s2, embedder, repo),
        landscape=build_landscape_node(repo, chat),
        path_gen=build_path_gen_node(repo, reasoning, embedder, settings.path_min_distance),
        compare=build_compare_node(repo, reasoning),
        hil_path=build_hil_path_node(repo),
        report=build_report_node(repo, chat, reports_dir),
        checkpointer=checkpointer,
    )
    return graph, repo


# ---------- 子命令 ----------


def _reasoning_model(settings: Settings) -> str:
    provider = settings.llm_reasoning_provider or settings.llm_provider
    return settings.llm_model_reasoning or settings.chat_model(provider)


def _embedding_model(settings: Settings) -> str:
    provider = settings.embedding_provider
    if provider == "glm":
        return settings.glm_embedding_model
    if provider == "siliconflow":
        return settings.siliconflow_embedding_model
    return settings.local_embedding_model


def _print_sessions(sessions: list) -> None:
    if not sessions:
        print("暂无会话。")
        return
    for info in sessions:
        idea = (info.user_input.research_idea if info.user_input else "")[:_IDEA_TRUNCATE]
        print(f"{info.session_id} | {info.status} | {info.created_at} | {idea} | {info.report_path or '-'}")


def _run_session(settings: Settings, session_id: str, repo: Any, initial: dict | None) -> int:
    started = time.perf_counter()
    report_path: str | None = None
    try:
        graph, repo = build_app(settings, reports_dir=REPORTS_DIR, repo=repo)
        report_path = run_graph(graph, session_id, repo, initial=initial)
        if not report_path:
            print("会话已按用户要求重新开始，未生成报告。", file=sys.stderr)
            return 1
        return 0
    except KeyboardInterrupt:
        print(f"\n已中断，稍后可用 uv run topic-agent --resume {session_id} 继续。", file=sys.stderr)
        return INTERRUPT_EXIT_CODE
    except Exception as exc:  # noqa: BLE001 - 入口统一转成中文错误与退出码，不向用户抛 traceback
        print(f"会话失败：{exc!r}", file=sys.stderr)
        return 1
    finally:
        info = repo.get_session(session_id)
        log_event(
            "session_end",
            session_id=session_id,
            status=info.status if info else "unknown",
            duration_s=round(time.perf_counter() - started, 3),
            report_path=report_path,
        )


def _new_session(settings: Settings, repo: Any) -> int:
    session_id = uuid.uuid4().hex
    configure_logging(session_id, LOG_DIR, settings.log_level)
    print(f"会话 ID：{session_id}")
    user_input = prompt_user_input()
    repo.create_session(session_id, user_input)
    log_event(
        "session_start",
        session_id=session_id,
        user_input=user_input.model_dump(mode="json"),
        llm_provider=settings.llm_provider,
        llm_model=settings.chat_model(settings.llm_provider),
        reasoning_model=_reasoning_model(settings),
        embedding_provider=settings.embedding_provider,
        embedding_model=_embedding_model(settings),
    )
    return _run_session(settings, session_id, repo, initial={
        "session_id": session_id, "user_input": user_input, "warnings": [], "llm_calls": [],
    })


def _resume_session(settings: Settings, session_id: str, repo: Any) -> int:
    info = repo.get_session(session_id)
    if info is None:
        print(f"会话不存在：{session_id}", file=sys.stderr)
        return 1
    if info.status == "completed":
        print(f"会话已完成，报告：{info.report_path or '（无报告路径）'}")
        return 0
    configure_logging(session_id, LOG_DIR, settings.log_level)
    print(f"续跑会话 {session_id}（当前状态：{info.status}）")
    log_event("session_resume", session_id=session_id, status=info.status)
    return _run_session(settings, session_id, repo, initial=None)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="topic-agent", description="科研选题 Agent：从研究想法到带证据链的选题报告")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--resume", metavar="SESSION_ID", help="从上次中断的会话继续")
    group.add_argument("--list", action="store_true", help="列出全部会话")
    args = parser.parse_args(argv)

    try:
        settings = load_settings()
        settings.validate_for_run()
    except SettingsError as exc:
        print(f"配置校验失败：{exc}", file=sys.stderr)
        return 1

    init_db(settings.database_url)
    repo = build_repo(settings)
    if args.list:
        _print_sessions(repo.list_sessions())
        return 0
    if args.resume:
        return _resume_session(settings, args.resume, repo)
    return _new_session(settings, repo)


__all__ = [
    "LOG_DIR",
    "REPORTS_DIR",
    "build_app",
    "build_repo",
    "confirm_intent_card",
    "main",
    "prompt_user_input",
    "run_graph",
    "select_paths",
]


if __name__ == "__main__":
    sys.exit(main())
