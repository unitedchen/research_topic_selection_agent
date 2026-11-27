"""真实 PostgreSQL 下的端到端：PostgresRepository + PostgresSaver，中断后关闭连接再重开（模拟进程重启）续跑。"""

from __future__ import annotations

import pytest
from sqlalchemy import text
from langgraph.types import Command

from tests.fake_app import HUB_PAPER_ID, initial_state, make_fake_s2
from tests.fakes import FakeChat, FakeEmbedder
from topic_agent.db import get_engine, init_db, open_checkpointer
from topic_agent.graph.build import build_graph
from topic_agent.graph.nodes.compare import build_compare_node
from topic_agent.graph.nodes.hil import build_hil_intent_node, build_hil_path_node
from topic_agent.graph.nodes.intent import build_intent_node
from topic_agent.graph.nodes.landscape import build_landscape_node
from topic_agent.graph.nodes.path_gen import build_path_gen_node
from topic_agent.graph.nodes.report import build_report_node
from topic_agent.graph.nodes.retrieval import build_retrieval_node
from topic_agent.repository import PostgresRepository

pytestmark = pytest.mark.integration

TABLES = "sessions, papers, session_papers, citations, evidence"


def _build_real_graph(repo: PostgresRepository, checkpointer, reports_dir):
    chat, embedder = FakeChat(), FakeEmbedder()
    return build_graph(
        intent=build_intent_node(chat),
        hil_intent=build_hil_intent_node(repo),
        retrieval=build_retrieval_node(make_fake_s2(), embedder, repo),
        landscape=build_landscape_node(repo, chat),
        path_gen=build_path_gen_node(repo, chat, embedder),
        compare=build_compare_node(repo, chat),
        hil_path=build_hil_path_node(repo),
        report=build_report_node(repo, chat, reports_dir),
        checkpointer=checkpointer,
    )


@pytest.fixture
def pg_engine(pg_dsn):
    init_db(pg_dsn)
    engine = get_engine(pg_dsn)
    with engine.begin() as conn:
        conn.execute(text(f"TRUNCATE {TABLES}"))
    yield engine
    with engine.begin() as conn:
        conn.execute(text(f"TRUNCATE {TABLES}"))
    engine.dispose()


def test_pg_checkpoint_survives_reconnect_and_resumes(pg_dsn, pg_engine, tmp_path):
    repo = PostgresRepository(pg_engine)
    config = {"configurable": {"thread_id": "11111111-2222-3333-4444-555555555555"}, "recursion_limit": 50}
    session_id = config["configurable"]["thread_id"]

    # 第一次"进程"：跑到 HIL-1 中断，然后关闭 checkpointer 连接
    with open_checkpointer(pg_dsn) as saver:
        graph = _build_real_graph(repo, saver, tmp_path / "reports")
        repo.create_session(session_id, initial_state()["user_input"])
        graph.invoke(initial_state(session_id), config)
        snapshot = graph.get_state(config)
        assert snapshot.tasks[0].interrupts[0].value["kind"] == "intent"
    assert repo.get_session(session_id).status == "awaiting_intent"

    # 第二次"进程"：重新打开连接，从同一 thread_id 续跑到底
    with open_checkpointer(pg_dsn) as saver:
        graph = _build_real_graph(repo, saver, tmp_path / "reports")
        snapshot = graph.get_state(config)
        assert snapshot.values["intent_card"].search_query == "LLM hallucination detection unsupervised"
        graph.invoke(Command(resume={"decision": "approve"}), config)
        snapshot = graph.get_state(config)
        assert snapshot.tasks[0].interrupts[0].value["kind"] == "path"
        top = snapshot.tasks[0].interrupts[0].value["matrix"].paths[0].path_id
        graph.invoke(Command(resume={"selected_ids": [top]}), config)
        final = graph.get_state(config).values

    assert 3 <= len(final["paths"]) <= 5
    assert (tmp_path / "reports" / f"{session_id}.md").exists()
    assert HUB_PAPER_ID in final["landscape"].landmarks[:1]
    assert repo.get_session(session_id).status == "completed"
    stages = {item.stage for item in repo.get_evidence(session_id)}
    assert {"path_gen", "compare", "report"} <= stages
    assert all(item.verification_status == "verified" for item in repo.get_evidence(session_id))


def test_pg_papers_vector_roundtrip_through_repository(pg_engine):
    repo = PostgresRepository(pg_engine)
    session_id = "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"
    repo.create_session(session_id, initial_state(session_id)["user_input"])
    node = build_retrieval_node(make_fake_s2(), FakeEmbedder(), repo)
    result = node({"session_id": session_id, "intent_card": _card()})
    assert len(result["retrieved_paper_ids"]) == 24
    vectors = dict(repo.get_embeddings(session_id))
    assert len(vectors) == 24 and all(len(vector) == 1024 for vector in vectors.values())
    query = next(iter(vectors.values()))
    nearest = repo.nearest_papers(session_id, query, k=3)
    assert nearest[0][1] == pytest.approx(1.0, abs=1e-4)


def _card():
    from topic_agent.schemas import IntentCard

    return IntentCard(core_question="q", key_concepts=["k"], search_query="LLM hallucination detection unsupervised", time_window=(2021, 2026))
