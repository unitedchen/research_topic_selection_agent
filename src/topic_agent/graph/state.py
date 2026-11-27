"""LangGraph 状态定义（spec §4.2）：只放 ID 与结构化产出，论文正文与向量永不进 state，需要时按 ID 回查数据库。

``warnings`` / ``llm_calls`` 用 ``operator.add`` 合并，各节点只需追加自己产生的条目。
"""

from __future__ import annotations

import operator
from typing import Annotated, TypedDict

from topic_agent.schemas import (
    CandidatePath,
    ComparisonMatrix,
    DeepAnalysis,
    IntentCard,
    LandscapeView,
    LlmCallRecord,
    UserInput,
)


class TopicAgentState(TypedDict):
    session_id: str
    user_input: UserInput
    intent_card: IntentCard | None
    retrieved_paper_ids: list[str]
    landscape: LandscapeView | None
    paths: list[CandidatePath]
    matrix: ComparisonMatrix | None
    selected_path_ids: list[str]
    analyses: list[DeepAnalysis]
    report_path: str | None
    warnings: Annotated[list[str], operator.add]
    llm_calls: Annotated[list[LlmCallRecord], operator.add]


__all__ = ["TopicAgentState"]
