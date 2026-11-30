"""llm.py 单元测试：FakeChat 不触网、不需要 API key；日志断言走内存 handler，不依赖文件系统。

真实的 ``ChatOpenAI`` 只在构造层面出现（构造不发请求），用来验证 ``metadata`` / ``model_name``
这些 ``structured()`` 读取的属性在当前 langchain-openai 版本里确实存在。
"""

from __future__ import annotations

import logging
from types import SimpleNamespace
from typing import Any

import pytest
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, ValidationError

from topic_agent.config import Settings, SettingsError
from topic_agent.llm import PROVIDERS, LLMSchemaError, ProviderSpec, get_chat_model, structured
from topic_agent.schemas import LlmCallRecord


class Answer(BaseModel):
    answer: str
    score: int


# 同一个 ValidationError 实例可以反复 raise，充当"这次 invoke 输出不符合 schema"的剧本项
VE = ValidationError.from_exception_data("Answer", [{"type": "missing", "loc": ("answer",), "input": {}}])


class MemoryHandler(logging.Handler):
    """把 LogRecord 原样存进 list，供测试直接读 record.event_fields。"""

    def __init__(self) -> None:
        super().__init__()
        self.records: list[logging.LogRecord] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(record)


@pytest.fixture
def memory_handler():
    """挂到 topic_agent logger；结束后卸载 handler 并恢复级别。"""
    logger = logging.getLogger("topic_agent")
    saved_level = logger.level
    handler = MemoryHandler()
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    yield handler
    logger.removeHandler(handler)
    handler.close()
    logger.setLevel(saved_level)


def events(handler: MemoryHandler, event: str) -> list[dict]:
    return [
        r.event_fields
        for r in handler.records
        if getattr(r, "event_fields", None) and r.event_fields["event"] == event
    ]


def event_names(handler: MemoryHandler) -> list[str]:
    return [r.event_fields["event"] for r in handler.records if getattr(r, "event_fields", None)]


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    # shell 变量优先于 .env，机器上若 export 过真实 key / LOG_LEVEL 会污染用例
    for name in Settings.model_fields:
        monkeypatch.delenv(name.upper(), raising=False)
    monkeypatch.delenv("LOG_LEVEL", raising=False)


def make_settings(**overrides) -> Settings:
    base: dict[str, Any] = dict(
        _env_file=None,
        llm_provider="glm",
        glm_api_key="sk-glm",
        glm_base_url="https://glm.test/v4",
        glm_model="glm-custom",
        deepseek_api_key="sk-deepseek",
        deepseek_base_url="https://deepseek.test",
        deepseek_model="deepseek-custom",
        siliconflow_api_key="sk-sf",
        siliconflow_base_url="https://sf.test/v1",
        siliconflow_model="",
        llm_reasoning_provider="",
        llm_model_reasoning="",
    )
    base.update(overrides)
    return Settings(**base)


class FakeChat:
    """最小 chat 替身：只实现 ``structured()`` 用到的 surface。

    ``outcomes`` 按调用顺序决定每次 invoke 的结果：Exception 实例原样抛出，其余作为返回值；
    用完后重复最后一项。
    """

    def __init__(self, outcomes: list[Any], model_name: str = "glm-custom", provider: str = "glm") -> None:
        self.metadata = {"provider": provider}
        self.model_name = model_name
        self.outcomes = outcomes
        self.invocations: list[list[dict]] = []
        self.structured_schema: Any = None
        self.structured_kwargs: dict | None = None

    def with_structured_output(self, schema: Any, **kwargs: Any) -> "_FakeStructured":
        self.structured_schema = schema
        self.structured_kwargs = kwargs
        return _FakeStructured(self)


class _FakeStructured:
    def __init__(self, chat: FakeChat) -> None:
        self.chat = chat

    def invoke(self, messages: list[dict]) -> Any:
        self.chat.invocations.append([dict(m) for m in messages])
        index = min(len(self.chat.invocations), len(self.chat.outcomes)) - 1
        outcome = self.chat.outcomes[index]
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def raw_result(parsed: Any, content: str = "", usage: dict | None = None) -> dict:
    """模拟 with_structured_output(include_raw=True) 的返回形态。"""
    return {"raw": SimpleNamespace(content=content, usage_metadata=usage), "parsed": parsed, "parsing_error": None}


# ---------- PROVIDERS 注册表 ----------


def test_providers_registry():
    assert set(PROVIDERS) == {"glm", "deepseek", "siliconflow"}
    assert PROVIDERS["glm"] == ProviderSpec(
        "https://open.bigmodel.cn/api/paas/v4/", "glm-5.3-flash", True, thinking_toggle=True
    )
    assert PROVIDERS["deepseek"] == ProviderSpec("https://api.deepseek.com", "deepseek-chat", False)
    assert PROVIDERS["siliconflow"] == ProviderSpec("https://api.siliconflow.cn/v1", "", True)
    assert PROVIDERS["glm"].supports_embedding is True
    assert PROVIDERS["deepseek"].supports_embedding is False


# ---------- get_chat_model ----------


def test_get_chat_model_default_and_reasoning_tier():
    settings = make_settings(llm_reasoning_provider="deepseek", llm_model_reasoning="deepseek-reasoner")

    default = get_chat_model(settings)
    assert isinstance(default, ChatOpenAI)
    assert default.model_name == "glm-custom"
    assert default.openai_api_key.get_secret_value() == "sk-glm"
    assert default.openai_api_base == "https://glm.test/v4"
    assert default.temperature == 0.2
    assert default.metadata["provider"] == "glm"

    reasoning = get_chat_model(settings, "reasoning")
    assert isinstance(reasoning, ChatOpenAI)
    assert reasoning.model_name == "deepseek-reasoner"
    assert reasoning.openai_api_key.get_secret_value() == "sk-deepseek"
    assert reasoning.openai_api_base == "https://deepseek.test"
    assert reasoning.temperature == 0.2
    assert reasoning.metadata["provider"] == "deepseek"

    # reasoning provider 留空 → 回落 llm_provider；model 留空 → 回落该 provider 的 model
    fallback = get_chat_model(make_settings(), "reasoning")
    assert fallback.metadata["provider"] == "glm"
    assert fallback.model_name == "glm-custom"
    assert fallback.openai_api_key.get_secret_value() == "sk-glm"

    # provider 配了、model 留空 → 用该 provider 自己的 model
    provider_only = get_chat_model(make_settings(llm_reasoning_provider="deepseek"), "reasoning")
    assert provider_only.metadata["provider"] == "deepseek"
    assert provider_only.model_name == "deepseek-custom"


class _BlankGlmSettings(Settings):
    # 绕过 config 的"留空即默认"，模拟 settings 侧完全没有 model 配置
    glm_model: str = ""


def test_get_chat_model_falls_back_to_registry_default_model():
    chat = get_chat_model(_BlankGlmSettings(_env_file=None, llm_provider="glm", glm_api_key="sk-glm"))
    assert chat.metadata["provider"] == "glm"
    assert chat.model_name == PROVIDERS["glm"].default_model == "glm-5.3-flash"


def test_get_chat_model_thinking_toggle_only_for_default_tier_on_supporting_provider():
    # LLM_THINKING 只作用于 default 档，且只对声明了 thinking_toggle 的 provider 传扩展参数
    glm = make_settings(llm_thinking="disabled")
    assert get_chat_model(glm).extra_body == {"thinking": {"type": "disabled"}}
    assert not get_chat_model(glm, "reasoning").extra_body
    assert not get_chat_model(make_settings()).extra_body

    # deepseek 未声明 thinking_toggle：即使配了 LLM_THINKING 也不传专有参数
    deepseek = make_settings(
        llm_provider="deepseek", llm_thinking="disabled",
        llm_reasoning_provider="deepseek", llm_model_reasoning="deepseek-reasoner",
    )
    assert not get_chat_model(deepseek).extra_body
    assert not get_chat_model(deepseek, "reasoning").extra_body


@pytest.mark.parametrize(
    ("tier", "overrides", "env_hint"),
    [
        ("default", {"llm_provider": "siliconflow"}, "SILICONFLOW_MODEL"),
        ("reasoning", {"llm_reasoning_provider": "siliconflow"}, "LLM_MODEL_REASONING 或 SILICONFLOW_MODEL"),
    ],
)
def test_get_chat_model_raises_when_no_model_available(tier, overrides, env_hint):
    with pytest.raises(SettingsError, match=env_hint):
        get_chat_model(make_settings(**overrides), tier)


@pytest.mark.parametrize(
    ("tier", "overrides"),
    [("default", {"llm_provider": "anthropic"}), ("reasoning", {"llm_reasoning_provider": "anthropic"})],
)
def test_get_chat_model_unknown_reasoning_provider_raises(tier, overrides):
    with pytest.raises(SettingsError, match="anthropic"):
        get_chat_model(make_settings(**overrides), tier)


def test_get_chat_model_unknown_tier_raises():
    with pytest.raises(ValueError, match="tier=heavy"):
        get_chat_model(make_settings(), "heavy")


# ---------- structured() ----------


def test_structured_success_first_try():
    expected = Answer(answer="ok", score=3)
    chat = FakeChat([expected], model_name="deepseek-chat", provider="deepseek")

    result, record = structured(chat, Answer, "系统提示", "用户提示", node="intent", tier="reasoning")

    assert result is expected
    assert chat.structured_schema is Answer
    assert chat.structured_kwargs == {"include_raw": True}
    assert chat.invocations == [[{"role": "system", "content": "系统提示"}, {"role": "user", "content": "用户提示"}]]

    assert isinstance(record, LlmCallRecord)
    assert record.node == "intent"
    assert record.tier == "reasoning"
    assert record.provider == "deepseek"
    assert record.model == "deepseek-chat"
    assert record.attempts == 1
    assert record.schema_valid_first_try is True
    assert record.prompt_tokens is None and record.completion_tokens is None
    assert isinstance(record.latency_ms, int) and record.latency_ms >= 0


def test_structured_retries_then_succeeds():
    expected = Answer(answer="ok", score=5)
    chat = FakeChat([VE, VE, expected])

    result, record = structured(chat, Answer, "系统提示", "原始问题", node="landscape")

    assert result is expected
    assert record.attempts == 3
    assert record.schema_valid_first_try is False
    assert len(chat.invocations) == 3

    first, second, third = (messages[1]["content"] for messages in chat.invocations)
    assert first == "原始问题"
    assert first in second and "不符合要求" in second and "answer" in second
    assert first in third and "不符合要求" in third
    assert all(messages[0]["content"] == "系统提示" for messages in chat.invocations)


def test_structured_raises_llm_schema_error_after_3():
    chat = FakeChat([VE], model_name="deepseek-chat")

    with pytest.raises(LLMSchemaError) as exc_info:
        structured(chat, Answer, "系统提示", "用户提示", node="compare")

    message = str(exc_info.value)
    assert "compare" in message and "deepseek-chat" in message and "3" in message and "answer" in message
    assert len(chat.invocations) == 3


def test_structured_rejects_non_positive_attempts():
    with pytest.raises(ValueError, match="max_attempts"):
        structured(FakeChat([Answer(answer="x", score=1)]), Answer, "s", "u", max_attempts=0)


def test_structured_non_validation_error_propagates(memory_handler):
    chat = FakeChat([RuntimeError("connection reset"), Answer(answer="late", score=1)])

    with pytest.raises(RuntimeError, match="connection reset"):
        structured(chat, Answer, "系统提示", "用户提示", node="path_gen")

    assert len(chat.invocations) == 1  # 不重试
    ends = events(memory_handler, "llm_call_end")
    assert len(ends) == 1
    assert ends[0]["node"] == "path_gen" and ends[0]["attempt"] == 1
    assert ends[0]["schema_valid"] is False
    assert "connection reset" in ends[0]["error"]


def test_structured_reads_usage_from_raw():
    expected = Answer(answer="ok", score=1)
    usage = {"input_tokens": 12, "output_tokens": 34, "total_tokens": 46}
    chat = FakeChat([raw_result(expected, usage=usage)])

    result, record = structured(chat, Answer, "系统提示", "用户提示")

    assert result is expected
    assert record.prompt_tokens == 12
    assert record.completion_tokens == 34


def test_structured_tokens_accumulate_across_attempts():
    expected = Answer(answer="ok", score=1)
    failed = {
        "raw": SimpleNamespace(content="", usage_metadata={"input_tokens": 10, "output_tokens": 5}),
        "parsed": None,
        "parsing_error": ValueError("invalid json"),
    }
    ok = raw_result(expected, usage={"input_tokens": 20, "output_tokens": 7})
    chat = FakeChat([failed, failed, ok])

    _, record = structured(chat, Answer, "系统提示", "用户提示")

    # 失败的尝试同样消耗 token，record 记录整次 structured() 的累计用量
    assert record.attempts == 3
    assert record.prompt_tokens == 40
    assert record.completion_tokens == 17


def test_structured_retries_on_parsing_error_or_wrong_type():
    expected = Answer(answer="ok", score=1)
    bad_json = {
        "raw": SimpleNamespace(content="不是 json", usage_metadata=None),
        "parsed": None,
        "parsing_error": ValueError("invalid json"),
    }
    wrong_type = {"raw": None, "parsed": {"answer": "是 dict 不是模型", "score": 1}, "parsing_error": None}
    chat = FakeChat([bad_json, wrong_type, expected])

    result, record = structured(chat, Answer, "系统提示", "用户提示")

    assert result is expected
    assert record.attempts == 3
    assert record.schema_valid_first_try is False
    assert "invalid json" in chat.invocations[1][1]["content"]
    assert "Answer" in chat.invocations[2][1]["content"]


def test_structured_logs_start_and_end(memory_handler):
    expected = Answer(answer="ok", score=1)
    chat = FakeChat(
        [VE, raw_result(expected, content="模型原文", usage={"input_tokens": 12, "output_tokens": 34})],
        model_name="deepseek-chat",
        provider="deepseek",
    )

    structured(chat, Answer, "系统提示", "用户提示!", node="intent", tier="reasoning")

    assert event_names(memory_handler) == ["llm_call_start", "llm_call_end", "llm_call_start", "llm_call_end"]

    starts = events(memory_handler, "llm_call_start")
    assert [s["attempt"] for s in starts] == [1, 2]
    for start in starts:
        assert start["node"] == "intent"
        assert start["tier"] == "reasoning"
        assert start["provider"] == "deepseek"
        assert start["model"] == "deepseek-chat"
        assert start["prompt_chars"] == len("系统提示") + len("用户提示!")

    ends = events(memory_handler, "llm_call_end")
    assert [e["attempt"] for e in ends] == [1, 2]
    assert all(e["node"] == "intent" and isinstance(e["latency_ms"], int) for e in ends)
    assert ends[0]["schema_valid"] is False
    assert "answer" in ends[0]["error"]
    assert ends[0]["usage"] == {"prompt_tokens": None, "completion_tokens": None}
    assert ends[1]["schema_valid"] is True
    assert "error" not in ends[1]
    assert ends[1]["usage"] == {"prompt_tokens": 12, "completion_tokens": 34}

    # INFO 级别不记录 prompt / response 全文
    assert events(memory_handler, "llm_prompt") == []
    assert events(memory_handler, "llm_response") == []


def test_structured_logs_prompt_and_response_at_debug_level(memory_handler):
    logging.getLogger("topic_agent").setLevel(logging.DEBUG)
    expected = Answer(answer="ok", score=1)
    chat = FakeChat([raw_result(expected, content="R" * 5000)])

    structured(chat, Answer, "S" * 5000, "用户提示", node="intent")

    prompts = events(memory_handler, "llm_prompt")
    assert len(prompts) == 1
    assert prompts[0]["node"] == "intent"
    assert prompts[0]["system"] == "S" * 4000
    assert prompts[0]["user"] == "用户提示"

    responses = events(memory_handler, "llm_response")
    assert len(responses) == 1
    assert responses[0]["node"] == "intent"
    assert responses[0]["content"] == "R" * 4000


def test_structured_reads_provider_and_model_from_real_chat_model(monkeypatch):
    chat = get_chat_model(make_settings())
    captured: dict[str, Any] = {}

    def fake_with_structured_output(self, schema, **kwargs):
        captured["schema"] = schema
        captured["kwargs"] = kwargs
        result = raw_result(Answer(answer="ok", score=1), usage={"input_tokens": 3, "output_tokens": 4})
        return SimpleNamespace(invoke=lambda messages: result)

    monkeypatch.setattr(ChatOpenAI, "with_structured_output", fake_with_structured_output)

    result, record = structured(chat, Answer, "系统提示", "用户提示", node="intent")

    assert result == Answer(answer="ok", score=1)
    assert captured == {"schema": Answer, "kwargs": {"include_raw": True}}
    assert record.provider == "glm"
    assert record.model == "glm-custom"
    assert record.attempts == 1
    assert record.prompt_tokens == 3 and record.completion_tokens == 4
