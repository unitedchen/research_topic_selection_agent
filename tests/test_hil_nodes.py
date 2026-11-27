"""HIL 中断节点测试：用真 LangGraph + MemorySaver 验证 interrupt / resume 语义，而不是 mock interrupt()。"""

from __future__ import annotations

from collections.abc import Callable
from itertools import count

import pytest
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command

from topic_agent.db import make_serde
from topic_agent.graph.nodes.hil import build_hil_intent_node, build_hil_path_node
from topic_agent.graph.state import TopicAgentState
from topic_agent.schemas import (
    CandidatePath,
    ComparisonMatrix,
    IntentCard,
    PathComparison,
    ScoredDimension,
    UserInput,
)

SESSION_ID = "s1"

CARD = IntentCard(
    core_question="如何检测大模型幻觉？",
    key_concepts=["hallucination", "detection"],
    search_query="LLM hallucination detection",
    time_window=(2021, 2026),
)

NEW_CARD = IntentCard(
    core_question="如何无监督地检测检索增强生成中的忠实度幻觉？",
    key_concepts=["faithfulness", "hallucination", "retrieval-augmented generation"],
    search_query="faithfulness hallucination retrieval-augmented generation",
    time_window=(2023, 2026),
    ambiguity_notes=["“幻觉”限定为忠实度幻觉"],
)


class FakeRepo:
    """只记录 set_session_status 调用。"""

    def __init__(self) -> None:
        self.status_calls: list[tuple[str, str]] = []

    def set_session_status(self, session_id: str, status: str, report_path: str | None = None) -> None:
        self.status_calls.append((session_id, status))


@pytest.fixture
def memory_graph() -> Callable[..., tuple]:
    """工厂：把单个节点包成 START -> node -> END，用 MemorySaver(serde=make_serde()) 编译；返回 (app, config)。"""

    threads = count(1)

    def build(node_fn, name: str = "hil") -> tuple:
        graph = StateGraph(TopicAgentState)
        graph.add_node(name, node_fn)
        graph.add_edge(START, name)
        graph.add_edge(name, END)
        app = graph.compile(checkpointer=MemorySaver(serde=make_serde()))
        config = {"configurable": {"thread_id": f"t{next(threads)}"}, "recursion_limit": 50}
        return app, config

    return build


def base_state(**overrides) -> dict:
    state = {
        "session_id": SESSION_ID,
        "user_input": UserInput(research_idea="想做大模型的幻觉检测", field="NLP"),
    }
    state.update(overrides)
    return state


def single_interrupt(app, config) -> dict:
    """图此时必须恰好停在一个中断上，返回其 payload。"""
    snapshot = app.get_state(config)
    assert snapshot.next, "expected the graph to be interrupted"
    (task,) = snapshot.tasks
    (interrupt,) = task.interrupts
    return interrupt.value


def final_values(app, config) -> dict:
    snapshot = app.get_state(config)
    assert snapshot.next == ()
    assert snapshot.tasks == ()
    return snapshot.values


# ---------- hil_intent ----------


def test_hil_intent_interrupts_and_applies_edit(memory_graph):
    repo = FakeRepo()
    app, config = memory_graph(build_hil_intent_node(repo), name="hil_intent")

    app.invoke(base_state(intent_card=CARD), config=config)

    value = single_interrupt(app, config)
    assert value["kind"] == "intent"
    assert value["card"] == CARD
    assert (SESSION_ID, "awaiting_intent") in repo.status_calls
    assert all(status == "awaiting_intent" for _, status in repo.status_calls)

    app.invoke(Command(resume={"decision": "edit", "card": NEW_CARD}), config=config)

    final = final_values(app, config)
    assert isinstance(final["intent_card"], IntentCard)
    assert final["intent_card"] == NEW_CARD


def test_hil_intent_edit_accepts_dict_card(memory_graph):
    app, config = memory_graph(build_hil_intent_node(FakeRepo()), name="hil_intent")
    app.invoke(base_state(intent_card=CARD), config=config)

    # 模拟 JSON 往返后的形态：time_window 变成 list
    as_dict = NEW_CARD.model_dump(mode="json")
    assert isinstance(as_dict["time_window"], list)
    app.invoke(Command(resume={"decision": "edit", "card": as_dict}), config=config)

    final = final_values(app, config)
    assert isinstance(final["intent_card"], IntentCard)
    assert final["intent_card"].time_window == (2023, 2026)
    assert final["intent_card"] == NEW_CARD


def test_hil_intent_approve_keeps_card(memory_graph):
    app, config = memory_graph(build_hil_intent_node(FakeRepo()), name="hil_intent")
    app.invoke(base_state(intent_card=CARD), config=config)

    app.invoke(Command(resume={"decision": "approve"}), config=config)

    final = final_values(app, config)
    assert final["intent_card"] == CARD


# ---------- hil_path ----------


def make_paths() -> list[CandidatePath]:
    def scored(score: float) -> ScoredDimension:
        return ScoredDimension(score=score, reasoning=f"score {score}")

    return [
        CandidatePath(
            path_id=f"p{i}",
            title=f"路径 {i}",
            research_question=f"问题 {i}",
            approach=f"做法 {i}",
            novelty=scored(3 + 0.1 * i),
            feasibility=scored(4 - 0.1 * i),
        )
        for i in range(1, 4)
    ]


def make_matrix(paths: list[CandidatePath]) -> ComparisonMatrix:
    return ComparisonMatrix(
        paths=[
            PathComparison(
                path_id=p.path_id,
                impact=ScoredDimension(score=4.0, reasoning="impact"),
                risk=ScoredDimension(score=2.0, reasoning="risk"),
                weighted_score=3.5,
                dimension_confidence={"impact": 0.9, "risk": 0.8},
            )
            for p in paths
        ],
        weights={"novelty": 0.25, "feasibility": 0.3, "impact": 0.25, "risk": 0.2},
    )


def test_hil_path_returns_selected_ids(memory_graph):
    repo = FakeRepo()
    app, config = memory_graph(build_hil_path_node(repo), name="hil_path")
    paths = make_paths()
    matrix = make_matrix(paths)
    app.invoke(base_state(matrix=matrix, paths=paths), config=config)

    value = single_interrupt(app, config)
    assert value["kind"] == "path"
    assert value["matrix"] == matrix
    assert isinstance(value["matrix"], ComparisonMatrix)
    assert value["paths"] == paths
    assert all(isinstance(p, CandidatePath) for p in value["paths"])
    assert (SESSION_ID, "awaiting_path") in repo.status_calls

    app.invoke(Command(resume={"selected_ids": ["p1", "p3"]}), config=config)

    final = final_values(app, config)
    assert final["selected_path_ids"] == ["p1", "p3"]
    assert final["matrix"] == matrix
