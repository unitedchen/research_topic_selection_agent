"""intent 节点单元测试：FakeChat 返回固定 IntentCard，验证返回形态与提示词里带上了用户输入。"""

from __future__ import annotations

from typing import Any

from topic_agent.graph.nodes.intent import build_intent_node
from topic_agent.schemas import IntentCard, UserInput

CARD = IntentCard(
    core_question="如何在不依赖标注数据的条件下检测大模型幻觉？",
    key_concepts=["hallucination", "detection", "unsupervised"],
    search_query="LLM hallucination detection unsupervised",
    time_window=(2024, 2026),
    ambiguity_notes=["“幻觉”可能指事实性幻觉或忠实度幻觉"],
)


class FakeChat:
    """最小 chat 替身：只实现 structured() 用到的 surface；invoke 记录 messages 并返回固定结果。"""

    def __init__(self, result: IntentCard) -> None:
        self.metadata = {"provider": "glm"}
        self.model_name = "glm-test"
        self.result = result
        self.messages: list[dict] = []

    def with_structured_output(self, schema: Any, **kwargs: Any) -> "FakeChat":
        return self

    def invoke(self, messages: list[dict]) -> IntentCard:
        self.messages = [dict(m) for m in messages]
        return self.result


def make_state() -> dict:
    return {
        "session_id": "s1",
        "user_input": UserInput(
            research_idea="想做大模型的幻觉检测，但不想做需要标注数据的方法",
            field="NLP",
            timeframe="最近 3 年",
            resource_constraints=["4xA100"],
        ),
    }


def test_intent_node_returns_card_and_record():
    chat = FakeChat(CARD)
    node = build_intent_node(chat)

    updates = node(make_state())

    assert set(updates) == {"intent_card", "llm_calls"}
    assert updates["intent_card"] is CARD
    (record,) = updates["llm_calls"]
    assert record.node == "intent"
    assert record.provider == "glm"
    assert record.model == "glm-test"
    assert record.attempts == 1
    assert record.schema_valid_first_try is True


def test_intent_node_passes_user_input_to_prompt():
    chat = FakeChat(CARD)
    state = make_state()

    build_intent_node(chat)(state)

    system, user = chat.messages
    assert system["role"] == "system"
    assert user["role"] == "user"
    assert "意图卡" in system["content"]
    assert state["user_input"].research_idea in user["content"]
    assert state["user_input"].field in user["content"]
    assert "最近 3 年" in user["content"]
    assert "4xA100" in user["content"]


def test_intent_prompt_forbids_boolean_search_syntax():
    """S2 的 relevance search 不认引号 / AND / OR，会把它们当普通词；prompt 必须明确禁止。"""
    from topic_agent.graph.nodes.intent import INTENT_SYSTEM_PROMPT

    assert "空格" in INTENT_SYSTEM_PROMPT
    assert "AND / OR / NOT" in INTENT_SYSTEM_PROMPT and "布尔" in INTENT_SYSTEM_PROMPT
