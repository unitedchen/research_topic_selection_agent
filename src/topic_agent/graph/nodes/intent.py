"""Stage 1 意图理解节点：LLM 把 UserInput 结构化成 IntentCard（spec §4.5 Stage 1）。"""

from __future__ import annotations

from datetime import datetime
from typing import Any

from topic_agent.graph.nodes import NodeFn
from topic_agent.llm import structured
from topic_agent.logging_setup import logged_node
from topic_agent.schemas import IntentCard, UserInput

INTENT_SYSTEM_PROMPT = """你是科研选题助手，负责把用户的输入整理成一张意图卡（IntentCard），后续用它去 Semantic Scholar 检索文献。

字段要求：
- core_question：一句话概括用户想研究的核心问题。
- key_concepts：3-6 个英文检索关键词，必须是该领域英文文献中实际会出现的标准术语。
- search_query：恰好一个用于 Semantic Scholar 的英文检索串：5-8 个关键术语用空格直接拼接（如 LLM hallucination detection unsupervised self-consistency）。
  不要使用引号或 AND / OR / NOT 等布尔语法——S2 的检索接口会把它们当成普通单词参与匹配，反而拖低召回；不要输出多个候选，不要附加解释。
- time_window：文献发表年份范围 [起始年, 结束年]，由时间约束推断；时间约束为空或描述的是研究周期（如 1 semester）时取 [{start_year}, {current_year}]。
- ambiguity_notes：列出输入中含糊或存在多种解读的地方（术语多义、范围不清、约束冲突等）；没有则为空列表。

只使用英文文献中会出现的英文术语，不要把中文说法直译成文献里不用的词。"""


def _default_time_window() -> tuple[int, int]:
    current_year = datetime.now().year
    return current_year - 5, current_year


def _format_user_input(user_input: UserInput) -> str:
    constraints = "、".join(user_input.resource_constraints)
    return "\n".join(
        [
            f"研究想法：{user_input.research_idea}",
            f"领域：{user_input.field}",
            f"时间约束：{user_input.timeframe or '未给出'}",
            f"资源约束：{constraints or '无'}",
        ]
    )


def build_intent_node(chat: Any) -> NodeFn:
    @logged_node
    def intent_node(state: dict) -> dict:
        start_year, current_year = _default_time_window()
        system = INTENT_SYSTEM_PROMPT.format(start_year=start_year, current_year=current_year)
        card, record = structured(chat, IntentCard, system, _format_user_input(state["user_input"]), node="intent")
        return {"intent_card": card, "llm_calls": [record]}

    return intent_node


__all__ = ["INTENT_SYSTEM_PROMPT", "build_intent_node"]
