"""CLI 测试：交互函数用脚本化 input_fn，main 用 fake 整图 + 内存 repo，PG / 配置 / 日志入口全部 monkeypatch。"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from types import SimpleNamespace

import pytest
from langgraph.checkpoint.memory import MemorySaver

from tests.fake_app import build_fake_app
from tests.fakes import FakeChat
from topic_agent import cli
from topic_agent.config import Settings, SettingsError
from topic_agent.db import make_serde
from topic_agent.logging_setup import configure_logging
from topic_agent.schemas import CandidatePath, ComparisonMatrix, IntentCard, PathComparison, ScoredDimension, UserInput

CARD = IntentCard(
    core_question="How to detect hallucinations in LLMs without labels?",
    key_concepts=["hallucination", "detection", "LLM"],
    search_query="LLM hallucination detection unsupervised",
    time_window=(2021, 2026),
    ambiguity_notes=["“幻觉”可能指事实性幻觉或忠实度幻觉"],
)


class MemoryHandler(logging.Handler):
    def __init__(self) -> None:
        super().__init__()
        self.records: list[logging.LogRecord] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(record)


@pytest.fixture(autouse=True)
def clean_logger():
    """快照 topic_agent logger；测试结束后卸载新增 handler、恢复级别、清空 session_id。"""
    logger = logging.getLogger("topic_agent")
    saved_handlers = list(logger.handlers)
    saved_level = logger.level
    logging.getLogger("topic_agent").setLevel(logging.INFO)
    yield logger
    for handler in list(logger.handlers):
        if handler not in saved_handlers:
            logger.removeHandler(handler)
            handler.close()
    logger.setLevel(saved_level)


@pytest.fixture
def memory_handler(clean_logger):
    handler = MemoryHandler()
    clean_logger.addHandler(handler)
    return handler


def events(handler: MemoryHandler, event: str) -> list[dict]:
    return [
        r.event_fields
        for r in handler.records
        if getattr(r, "event_fields", None) and r.event_fields["event"] == event
    ]


def scripted_input(*responses: str, then_raise: BaseException | None = None):
    """按序返回 responses；用尽后抛 then_raise（默认 AssertionError，暴露多余的输入请求）。记录每次提示。"""
    remaining = iter(responses)
    prompts: list[str] = []

    def fake_input(prompt: str) -> str:
        prompts.append(prompt)
        try:
            return next(remaining)
        except StopIteration:
            if then_raise is not None:
                raise then_raise
            raise AssertionError(f"脚本输入已用尽，多余的提示：{prompt}") from None

    fake_input.prompts = prompts  # type: ignore[attr-defined]
    return fake_input


def make_paths() -> list[CandidatePath]:
    def scored(score: float) -> ScoredDimension:
        return ScoredDimension(score=score, reasoning=f"score {score}")

    return [
        CandidatePath(
            path_id=f"P{i}",
            title=f"路径 {i}",
            research_question=f"问题 {i}",
            approach=f"做法 {i}",
            novelty=scored(3.0 + 0.5 * i),
            feasibility=scored(4.0 - 0.5 * i),
        )
        for i in range(1, 4)
    ]


def make_matrix(paths: list[CandidatePath], order: list[str]) -> ComparisonMatrix:
    return ComparisonMatrix(
        paths=[
            PathComparison(
                path_id=pid,
                impact=ScoredDimension(score=4.0, reasoning="impact"),
                risk=ScoredDimension(score=2.0, reasoning="risk"),
                weighted_score=4.5 - 0.5 * rank,
                dimension_confidence={"impact": 0.9, "risk": 0.8},
            )
            for rank, pid in enumerate(order)
        ],
        weights={"novelty": 0.25, "feasibility": 0.3, "impact": 0.25, "risk": 0.2},
    )


def read_log_events(log_dir: Path, session_id: str) -> list[dict]:
    lines = (log_dir / f"{session_id}.jsonl").read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines]


# ---------- prompt_user_input ----------


def test_prompt_user_input_requires_idea_and_applies_defaults():
    fake = scripted_input("", "  ", "想做大模型的幻觉检测", "", "1 semester", "4xA100, 2 张卡", "IGNORED")

    user_input = cli.prompt_user_input(input_fn=fake)

    assert user_input == UserInput(
        research_idea="想做大模型的幻觉检测",
        field="NLP",
        timeframe="1 semester",
        resource_constraints=["4xA100", "2 张卡"],
    )
    # 前两次为空被重问，所以研究想法共提示了三次
    assert sum(1 for p in fake.prompts if p.startswith("研究想法")) == 3
    assert any("NLP" in p for p in fake.prompts)


def test_prompt_user_input_optional_fields_default_to_empty():
    fake = scripted_input("idea", "CV", "", "")

    user_input = cli.prompt_user_input(input_fn=fake)

    assert user_input.field == "CV"
    assert user_input.timeframe is None
    assert user_input.resource_constraints == []


# ---------- confirm_intent_card ----------


def test_confirm_intent_approve_edit_restart(capsys):
    fake = scripted_input("a")
    assert cli.confirm_intent_card(CARD, input_fn=fake) == {"decision": "approve"}
    out = capsys.readouterr().out
    assert "核心问题" in out and CARD.core_question in out
    assert "检索式" in out and CARD.search_query in out
    assert "2021-2026" in out and "歧义标记" in out and CARD.ambiguity_notes[0] in out

    new_values = ("新核心问题", "faithfulness, RAG，detection", "faithfulness hallucination RAG", "2023-2027", "范围限定为生成阶段; 不做评测基准")
    fake = scripted_input("e", *new_values, "a")
    result = cli.confirm_intent_card(CARD, input_fn=fake)
    assert result["decision"] == "edit"
    edited = result["card"]
    assert isinstance(edited, IntentCard)
    assert edited == IntentCard(
        core_question="新核心问题",
        key_concepts=["faithfulness", "RAG", "detection"],
        search_query="faithfulness hallucination RAG",
        time_window=(2023, 2027),
        ambiguity_notes=["范围限定为生成阶段", "不做评测基准"],
    )
    out = capsys.readouterr().out
    assert out.count("意图卡") == 2  # 原卡 + 修改后的卡
    assert "新核心问题" in out and "2023-2027" in out
    assert len(fake.prompts) == 7  # 选择 + 5 个字段 + 再次确认

    assert cli.confirm_intent_card(CARD, input_fn=scripted_input("r")) == {"decision": "restart"}
    capsys.readouterr()  # 上一步打印的卡不计入下面的计数

    fake = scripted_input("x", "q", "A")
    assert cli.confirm_intent_card(CARD, input_fn=fake) == {"decision": "approve"}
    out = capsys.readouterr().out
    assert out.count("无效输入") == 2
    # 无效输入只重新提示选择，不重打印整张卡
    assert out.count("核心问题") == 1


def test_confirm_intent_edit_keeps_defaults_on_enter_and_validates_window(capsys):
    fake = scripted_input("e", "", "", "", "2027-2023", "abc", "", "-", "a")
    result = cli.confirm_intent_card(CARD, input_fn=fake)
    card = result["card"]
    assert result["decision"] == "edit"
    assert card.core_question == CARD.core_question
    assert card.key_concepts == CARD.key_concepts
    assert card.search_query == CARD.search_query
    assert card.time_window == CARD.time_window
    assert card.ambiguity_notes == []
    # 非法年份范围被拒绝两次后才保留默认值
    assert sum(1 for p in fake.prompts if "年份范围" in p) == 3
    out = capsys.readouterr().out
    assert out.count("年份范围格式") == 2


# ---------- select_paths ----------


def test_select_paths_rejects_invalid_input(capsys):
    paths = make_paths()
    matrix = make_matrix(paths, order=["P2", "P1", "P3"])

    assert cli.select_paths(matrix, paths, input_fn=scripted_input("0", "1,2,3", "9", "1,1", "abc", "", "1")) == ["P2"]
    assert cli.select_paths(matrix, paths, input_fn=scripted_input("2,1")) == ["P1", "P2"]

    out = capsys.readouterr().out
    assert "超出范围" in out
    assert "最多" in out
    assert "重复" in out
    assert out.count("无效输入") == 6
    printed = out.split("无效输入")[0]
    assert "P2" in printed and "路径 2" in printed and "加权" in printed


def test_select_paths_matrix_rows_follow_ranking_order(capsys):
    paths = make_paths()
    matrix = make_matrix(paths, order=["P3", "P1", "P2"])

    cli.select_paths(matrix, paths, input_fn=scripted_input("1, 3"))

    out = capsys.readouterr().out
    rows = [line for line in out.splitlines() if line.strip().startswith(("1", "2", "3"))]
    assert "P3" in rows[0] and "路径 3" in rows[0]
    assert "P1" in rows[1]
    assert "P2" in rows[2]
    assert "4.5" in rows[0] and "4.0" in rows[1] and "3.5" in rows[2]


# ---------- run_graph ----------


@pytest.fixture
def fake_run(tmp_path):
    graph, repo, chat, embedder, s2 = build_fake_app(tmp_path / "reports")
    repo.create_session("s1", UserInput(research_idea="x", field="NLP"))
    return SimpleNamespace(graph=graph, repo=repo, chat=chat, reports_dir=tmp_path / "reports")


def initial(session_id: str = "s1") -> dict:
    return {
        "session_id": session_id,
        "user_input": UserInput(research_idea="x", field="NLP"),
        "warnings": [],
        "llm_calls": [],
    }


def test_run_graph_logs_hil_events(memory_handler, fake_run, capsys):
    fake = scripted_input("a", "1")

    report_path = cli.run_graph(fake_run.graph, "s1", fake_run.repo, input_fn=fake, initial=initial())

    assert report_path and Path(report_path).exists()
    assert Path(report_path).parent == fake_run.reports_dir
    assert fake_run.repo.get_session("s1").status == "completed"

    interrupts = events(memory_handler, "hil_interrupt")
    resumes = events(memory_handler, "hil_resume")
    assert [e["point"] for e in interrupts] == ["intent", "path"]
    assert [e["point"] for e in resumes] == ["intent", "path"]
    assert all(isinstance(e["payload_summary"], str) and e["payload_summary"] for e in interrupts)
    assert resumes[0]["decision"] == "approve"
    assert resumes[1]["decision"] == "select"
    assert all(isinstance(e["waited_s"], (int, float)) for e in resumes)

    out = capsys.readouterr().out
    assert "检索到" in out and "生成候选路径" in out and "报告已生成" in out


def test_run_graph_edit_applies_card_and_restart_marks_failed(fake_run, capsys):
    graph, repo = fake_run.graph, fake_run.repo
    fake = scripted_input(
        "e", "edited", "", "edited query xyz", "", "", "a", "1",
    )
    report_path = cli.run_graph(graph, "s1", repo, input_fn=fake, initial=initial())
    assert report_path and graph.get_state({"configurable": {"thread_id": "s1"}}).values["intent_card"].search_query == "edited query xyz"

    graph2, repo2, *_ = build_fake_app(fake_run.reports_dir)
    repo2.create_session("s2", UserInput(research_idea="x", field="NLP"))
    assert cli.run_graph(graph2, "s2", repo2, input_fn=scripted_input("r"), initial=initial("s2")) is None
    assert repo2.get_session("s2").status == "failed"


def test_run_graph_failure_marks_failed_and_reraises(memory_handler, tmp_path):
    graph, repo, chat, *_ = build_fake_app(tmp_path / "reports", chat=FakeChat(fail_times=99))
    repo.create_session("s1", UserInput(research_idea="x", field="NLP"))

    with pytest.raises(Exception) as info:
        cli.run_graph(graph, "s1", repo, input_fn=scripted_input(), initial=initial())

    assert type(info.value).__name__ == "LLMSchemaError"
    assert repo.get_session("s1").status == "failed"
    failed = events(memory_handler, "session_failed")
    assert len(failed) == 1 and "LLMSchemaError" in failed[0]["error"]


def test_run_graph_keyboard_interrupt_keeps_awaiting_status(memory_handler, fake_run):
    graph, repo = fake_run.graph, fake_run.repo
    fake = scripted_input(then_raise=KeyboardInterrupt())

    with pytest.raises(KeyboardInterrupt):
        cli.run_graph(graph, "s1", repo, input_fn=fake, initial=initial())

    assert repo.get_session("s1").status == "awaiting_intent"
    assert len(events(memory_handler, "hil_interrupt")) == 1
    assert events(memory_handler, "hil_resume") == []
    assert events(memory_handler, "session_failed") == []
    # 同一 thread 的 checkpoint 仍停在中断点，--resume 时可继续
    snapshot = graph.get_state({"configurable": {"thread_id": "s1"}})
    assert snapshot.tasks[0].interrupts[0].value["kind"] == "intent"


# ---------- build_app ----------


def test_build_app_wires_real_dependencies_without_init_db(monkeypatch, tmp_path):
    settings = Settings(
        deepseek_api_key="k-deepseek",
        siliconflow_api_key="k-sf",
        s2_api_key="k-s2",
        database_url="postgresql://db/topic_agent",
        path_min_distance=0.45,
    )
    fake = build_fake_app(tmp_path / "reports")
    fake_graph, fake_repo, chat, embedder, s2 = fake
    calls: list[tuple] = []
    monkeypatch.setattr(cli, "init_db", lambda url: calls.append(("init_db", url)))
    monkeypatch.setattr(cli, "get_chat_model", lambda s, tier="default": (calls.append(("chat", tier)), chat)[1])
    monkeypatch.setattr(cli, "get_embedding_client", lambda s: (calls.append(("embed", s.embedding_provider)), embedder)[1])
    monkeypatch.setattr(cli, "get_paper_source", lambda s: (calls.append(("source", s.data_source)), s2)[1])
    monkeypatch.setattr(cli, "get_engine", lambda url: (calls.append(("engine", url)), "ENGINE")[1])
    monkeypatch.setattr(cli, "PostgresRepository", lambda engine: (calls.append(("repo", engine)), fake_repo)[1])

    graph, repo = cli.build_app(settings, reports_dir=tmp_path / "reports", checkpointer=MemorySaver(serde=make_serde()))

    assert repo is fake_repo
    assert ("chat", "default") in calls and ("chat", "reasoning") in calls
    assert ("embed", "siliconflow") in calls
    assert ("source", "") in calls
    assert ("engine", "postgresql://db/topic_agent") in calls and ("repo", "ENGINE") in calls
    assert not [c for c in calls if c[0] == "init_db"]
    assert {"intent", "hil_intent", "retrieval", "landscape", "path_gen", "compare", "hil_path", "report"} <= set(graph.nodes)

    fake_repo.create_session("w1", UserInput(research_idea="x", field="NLP"))
    report_path = cli.run_graph(graph, "w1", repo, input_fn=scripted_input("a", "1"), initial=initial("w1"))
    assert report_path and Path(report_path).exists()


# ---------- main ----------


@pytest.fixture
def fake_deps(monkeypatch, tmp_path):
    graph, repo, chat, embedder, s2 = build_fake_app(tmp_path / "reports")
    settings = Settings(deepseek_api_key="k", siliconflow_api_key="k")
    init_calls: list[str] = []
    log_dir = tmp_path / "logs"
    monkeypatch.setattr(cli, "load_settings", lambda: settings)
    monkeypatch.setattr(cli, "init_db", lambda url: init_calls.append(url))
    monkeypatch.setattr(cli, "build_app", lambda settings, **kw: (graph, repo))
    monkeypatch.setattr(cli, "build_repo", lambda settings: repo)
    monkeypatch.setattr(
        cli, "configure_logging", lambda session_id, log_dir_arg, level: configure_logging(session_id, log_dir, level)
    )
    monkeypatch.setattr("builtins.input", scripted_input())
    return SimpleNamespace(
        graph=graph, repo=repo, chat=chat, settings=settings, init_calls=init_calls,
        log_dir=log_dir, reports_dir=tmp_path / "reports",
    )


def test_main_full_run_with_fakes(monkeypatch, fake_deps, capsys):
    monkeypatch.setattr("builtins.input", scripted_input("想做大模型的幻觉检测", "", "", "", "a", "1"))

    rc = cli.main([])

    assert rc == 0
    (session,) = fake_deps.repo.list_sessions()
    sid = session.session_id
    assert len(sid) == 32 and all(ch in "0123456789abcdef" for ch in sid)
    assert session.status == "completed"
    assert (fake_deps.reports_dir / f"{sid}.md").exists()
    assert session.user_input == UserInput(research_idea="想做大模型的幻觉检测", field="NLP")
    assert fake_deps.init_calls == [fake_deps.settings.database_url]

    logged = read_log_events(fake_deps.log_dir, sid)
    names = [e["event"] for e in logged]
    assert names[0] == "session_start" and names[-1] == "session_end"
    assert {"hil_interrupt", "hil_resume", "node_start", "node_end"} <= set(names)
    start = logged[0]
    assert start["session_id"] == sid
    assert start["user_input"]["research_idea"] == "想做大模型的幻觉检测"
    assert start["llm_provider"] == "deepseek" and start["llm_model"] == "deepseek-chat"
    assert start["reasoning_model"] == "deepseek-chat"
    assert start["embedding_provider"] == "siliconflow" and start["embedding_model"] == "BAAI/bge-m3"
    end = logged[-1]
    assert end["status"] == "completed" and end["report_path"] == str(fake_deps.reports_dir / f"{sid}.md")
    assert isinstance(end["duration_s"], (int, float))

    out = capsys.readouterr().out
    assert f"报告已生成：{fake_deps.reports_dir / f'{sid}.md'}" in out
    assert sid in out


def test_main_marks_session_failed_on_llm_schema_error(monkeypatch, fake_deps, capsys):
    graph, repo, chat, *_ = build_fake_app(fake_deps.reports_dir, chat=FakeChat(fail_times=99))
    fake_deps.repo = repo
    monkeypatch.setattr(cli, "build_app", lambda settings, **kw: (graph, repo))
    monkeypatch.setattr(cli, "build_repo", lambda settings: repo)
    monkeypatch.setattr("builtins.input", scripted_input("idea", "", "", ""))

    rc = cli.main([])

    assert rc == 1
    (session,) = repo.list_sessions()
    assert session.status == "failed"
    assert len(chat.calls) == 3  # structured() 三次尝试后放弃
    captured = capsys.readouterr()
    assert "会话失败" in captured.err and "LLMSchemaError" in captured.err
    assert "Traceback" not in captured.err and "Traceback" not in captured.out
    logged = read_log_events(fake_deps.log_dir, session.session_id)
    assert [e["event"] for e in logged][-2:] == ["session_failed", "session_end"]
    assert logged[-1]["status"] == "failed"


def test_main_list(monkeypatch, fake_deps, capsys):
    repo = fake_deps.repo
    repo.create_session("a" * 32, UserInput(research_idea="想做大模型的幻觉检测，但不想做需要标注数据的方法", field="NLP"))
    repo.set_session_status("a" * 32, "completed", "reports/a.md")
    repo.create_session("b" * 32, UserInput(research_idea="另一个想法", field="CV"))

    rc = cli.main(["--list"])

    assert rc == 0
    out = capsys.readouterr().out
    assert "a" * 32 in out and "b" * 32 in out
    assert "completed" in out and "running" in out
    assert "想做大模型的幻觉检测" in out and "另一个想法" in out
    assert "reports/a.md" in out
    assert fake_deps.chat.calls == []
    assert fake_deps.init_calls == [fake_deps.settings.database_url]


def test_main_resume_completed_session(monkeypatch, fake_deps, capsys):
    sid = "c" * 32
    fake_deps.repo.create_session(sid, UserInput(research_idea="done", field="NLP"))
    fake_deps.repo.set_session_status(sid, "completed", "reports/c.md")
    monkeypatch.setattr("builtins.input", scripted_input())

    rc = cli.main(["--resume", sid])

    assert rc == 0
    out = capsys.readouterr().out
    assert "已完成" in out and "reports/c.md" in out
    assert fake_deps.chat.calls == []


def test_main_resume_unknown_session(monkeypatch, fake_deps, capsys):
    rc = cli.main(["--resume", "f" * 32])

    assert rc == 1
    assert "不存在" in capsys.readouterr().err
    assert fake_deps.chat.calls == []


def test_main_resume_after_interrupt_completes(monkeypatch, fake_deps, tmp_path):
    monkeypatch.setattr("builtins.input", scripted_input("想做大模型的幻觉检测", "", "", "", then_raise=KeyboardInterrupt()))

    outcome: object = cli.main([])

    assert outcome != 0
    (session,) = fake_deps.repo.list_sessions()
    sid = session.session_id
    assert session.status == "awaiting_intent"
    assert not (fake_deps.reports_dir / f"{sid}.md").exists()
    assert any(e["event"] == "session_end" and e["status"] == "awaiting_intent" for e in read_log_events(fake_deps.log_dir, sid))

    monkeypatch.setattr("builtins.input", scripted_input("a", "1"))
    rc = cli.main(["--resume", sid])

    assert rc == 0
    assert fake_deps.repo.get_session(sid).status == "completed"
    assert (fake_deps.reports_dir / f"{sid}.md").exists()
    logged = read_log_events(fake_deps.log_dir, sid)
    resumed = [e for e in logged if e["event"] == "session_resume"]
    assert len(resumed) == 1 and resumed[0]["status"] == "awaiting_intent"
    # 意图节点只跑了一次：续跑没有从头重来
    assert sum(1 for e in logged if e["event"] == "node_start" and e["node"] == "intent_node") == 1


def test_main_settings_error_returns_1_before_pg(monkeypatch, capsys):
    # 显式传空串覆盖 init 值，避免 shell 里的同名 env 让校验意外通过
    settings = Settings(deepseek_api_key="", siliconflow_api_key="", llm_reasoning_provider="", llm_model_reasoning="")
    init_calls: list[str] = []
    monkeypatch.setattr(cli, "load_settings", lambda: settings)
    monkeypatch.setattr(cli, "init_db", lambda url: init_calls.append(url))

    for argv in ([], ["--list"], ["--resume", "a" * 32]):
        assert cli.main(argv) == 1
    captured = capsys.readouterr()
    assert "DEEPSEEK_API_KEY" in captured.err
    assert "SILICONFLOW_API_KEY" in captured.err
    assert init_calls == []


def test_main_rejects_list_and_resume_together(capsys):
    with pytest.raises(SystemExit) as info:
        cli.main(["--list", "--resume", "a" * 32])
    assert info.value.code == 2
