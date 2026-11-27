"""两个 HIL 中断节点（spec §4.4）：hil_intent 确认 / 修改意图卡，hil_path 选择深入的方向。

resume 时 LangGraph 会从头重新执行节点，到 interrupt() 处直接返回 resume 值，所以 interrupt() 之前的
set_session_status 会再执行一次，必须是幂等的。
"""

from __future__ import annotations

from typing import Any

from langgraph.types import interrupt

from topic_agent.graph.nodes import NodeFn
from topic_agent.logging_setup import logged_node
from topic_agent.schemas import IntentCard


def build_hil_intent_node(repo: Any) -> NodeFn:
    """resume 形如 ``{"decision": "approve"}`` 或 ``{"decision": "edit", "card": IntentCard | dict}``。"""

    @logged_node
    def hil_intent_node(state: dict) -> dict:
        repo.set_session_status(state["session_id"], "awaiting_intent")
        resume = interrupt({"kind": "intent", "card": state["intent_card"]})
        if resume.get("decision") == "edit":
            return {"intent_card": IntentCard.model_validate(resume["card"])}
        return {}

    return hil_intent_node


def build_hil_path_node(repo: Any) -> NodeFn:
    """resume 形如 ``{"selected_ids": [str]}``。"""

    @logged_node
    def hil_path_node(state: dict) -> dict:
        repo.set_session_status(state["session_id"], "awaiting_path")
        resume = interrupt({"kind": "path", "matrix": state["matrix"], "paths": state["paths"]})
        return {"selected_path_ids": list(resume["selected_ids"])}

    return hil_path_node


__all__ = ["build_hil_intent_node", "build_hil_path_node"]
