"""全图拼装（spec §4.4）：START → intent → hil_intent → retrieval → landscape → path_gen → compare → hil_path → report → END。

节点与 checkpointer 都由调用方注入：生产用 PostgresRepository + 真实 LLM / S2 + PostgresSaver，
测试用内存实现 + fakes + MemorySaver。本模块只负责拓扑，不依赖任何具体实现。
"""

from __future__ import annotations

from typing import Any

from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from topic_agent.graph.state import TopicAgentState

NODE_ORDER = ("intent", "hil_intent", "retrieval", "landscape", "path_gen", "compare", "hil_path", "report")


def build_graph(
    *,
    intent: Any,
    hil_intent: Any,
    retrieval: Any,
    landscape: Any,
    path_gen: Any,
    compare: Any,
    hil_path: Any,
    report: Any,
    checkpointer: Any,
) -> CompiledStateGraph:
    nodes = {
        "intent": intent,
        "hil_intent": hil_intent,
        "retrieval": retrieval,
        "landscape": landscape,
        "path_gen": path_gen,
        "compare": compare,
        "hil_path": hil_path,
        "report": report,
    }
    graph = StateGraph(TopicAgentState)
    for name, node in nodes.items():
        graph.add_node(name, node)
    graph.add_edge(START, NODE_ORDER[0])
    for source, target in zip(NODE_ORDER, NODE_ORDER[1:], strict=False):
        graph.add_edge(source, target)
    graph.add_edge(NODE_ORDER[-1], END)
    return graph.compile(checkpointer=checkpointer)


__all__ = ["NODE_ORDER", "build_graph"]
