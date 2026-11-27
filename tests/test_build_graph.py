"""全图端到端：真 LangGraph + MemorySaver，依赖全部用 fakes，两个 HIL 点都走 Command(resume)。"""

from __future__ import annotations

from pathlib import Path

import pytest
from langgraph.types import Command

from tests.fake_app import HUB_PAPER_ID, build_fake_app, initial_state
from topic_agent.repository import InMemoryRepository
from topic_agent.schemas import IntentCard, UserInput


@pytest.fixture
def fake_app(tmp_path: Path):
    graph, repo, chat, embedder, s2 = build_fake_app(tmp_path / "reports")
    repo.create_session("s1", UserInput(research_idea="x", field="NLP"))
    return graph, repo, chat, embedder, s2, {"configurable": {"thread_id": "s1"}, "recursion_limit": 50}


def _run_to_end(graph, config, edit_card: IntentCard | None = None):
    graph.invoke(initial_state(), config)
    state = graph.get_state(config)
    interrupts = state.tasks[0].interrupts
    assert interrupts and interrupts[0].value["kind"] == "intent"
    resume = {"decision": "edit", "card": edit_card} if edit_card else {"decision": "approve"}
    graph.invoke(Command(resume=resume), config)
    state = graph.get_state(config)
    interrupts = state.tasks[0].interrupts
    assert interrupts and interrupts[0].value["kind"] == "path"
    top = interrupts[0].value["matrix"].paths[0].path_id
    graph.invoke(Command(resume={"selected_ids": [top]}), config)
    return graph.get_state(config)


def test_e2e_happy_path_with_fakes(fake_app, tmp_path: Path):
    graph, repo, chat, embedder, s2, config = fake_app
    final = _run_to_end(graph, config)
    values = final.values

    assert final.next == ()
    assert 3 <= len(values["paths"]) <= 5
    assert values["report_path"] and Path(values["report_path"]).exists()
    assert Path(values["report_path"]).parent == tmp_path / "reports"
    assert len(values["analyses"]) == 1
    assert HUB_PAPER_ID in values["landscape"].landmarks[:1]

    stages = {item.stage for item in repo.get_evidence("s1")}
    assert {"path_gen", "compare", "report"} <= stages
    assert all(item.verification_status == "verified" for item in repo.get_evidence("s1"))
    assert repo.get_session("s1").status == "completed"
    assert {record.node for record in values["llm_calls"]} >= {"intent", "landscape", "path_gen", "compare", "report"}


def test_e2e_intent_edit_changes_search_query(fake_app):
    graph, repo, chat, embedder, s2, config = fake_app
    edited = IntentCard(
        core_question="edited",
        key_concepts=["edited"],
        search_query="edited query xyz",
        time_window=(2021, 2026),
    )
    _run_to_end(graph, config, edit_card=edited)
    assert s2.queries[0][0] == "edited query xyz"
    assert graph.get_state(config).values["intent_card"] == edited


def test_e2e_checkpoints_persisted(fake_app):
    graph, *_ , config = fake_app
    _run_to_end(graph, config)
    history = list(graph.get_state_history(config))
    assert len(history) >= 8
    roots = [checkpoint for checkpoint in history if checkpoint.parent_config is None]
    assert len(roots) == 1


def test_e2e_state_holds_only_ids_not_papers(fake_app):
    graph, *_ , config = fake_app
    values = _run_to_end(graph, config).values
    assert all(isinstance(paper_id, str) for paper_id in values["retrieved_paper_ids"])
    assert "papers" not in values and "embeddings" not in values
