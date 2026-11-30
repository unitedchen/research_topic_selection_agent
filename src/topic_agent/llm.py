"""LLM 封装：provider 注册表、按档位构造 ChatOpenAI、带 schema 重试与审计记录的结构化输出（spec §4.7 / §4.10）。

GLM / DeepSeek / 硅基流动都走 OpenAI 兼容协议，本模块不出现任何 provider 专有调用。
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Any, TypeVar

from langchain_openai import ChatOpenAI
from pydantic import BaseModel, ValidationError

from topic_agent.config import Settings, SettingsError
from topic_agent.logging_setup import LOGGER_NAME, log_event
from topic_agent.schemas import LlmCallRecord

T = TypeVar("T", bound=BaseModel)

TIERS = ("default", "reasoning")
_DEBUG_LOG_MAX_CHARS = 4000


@dataclass(frozen=True)
class ProviderSpec:
    base_url_default: str
    default_model: str
    supports_embedding: bool
    # 该 provider 是否接受 OpenAI 兼容扩展参数 thinking.type（GLM 的思考型模型可按档位关闭思考以降低延迟）
    thinking_toggle: bool = False


# default_model 为空的 provider（硅基流动）必须由 env 指定 chat model
PROVIDERS: dict[str, ProviderSpec] = {
    "glm": ProviderSpec("https://open.bigmodel.cn/api/paas/v4/", "glm-5.3-flash", True, thinking_toggle=True),
    "deepseek": ProviderSpec("https://api.deepseek.com", "deepseek-chat", False),
    "siliconflow": ProviderSpec("https://api.siliconflow.cn/v1", "", True),
}


class LLMSchemaError(Exception):
    """结构化输出连续 max_attempts 次不符合 schema。"""


def get_chat_model(settings: Settings, tier: str = "default") -> ChatOpenAI:
    """按档位构造 ChatOpenAI，provider 名写进 metadata 供 structured() 审计。

    ``default`` 档读 ``LLM_PROVIDER``；``reasoning`` 档读 ``LLM_REASONING_PROVIDER``（留空回落
    ``LLM_PROVIDER``）与 ``LLM_MODEL_REASONING``（留空回落该 provider 的 model，再回落注册表默认值）。
    """
    if tier not in TIERS:
        raise ValueError(f"tier={tier} 不受支持，可选：{'、'.join(TIERS)}")

    if tier == "reasoning":
        provider = settings.llm_reasoning_provider or settings.llm_provider
    else:
        provider = settings.llm_provider
    if provider not in PROVIDERS:
        raise SettingsError(f"tier={tier} 的 provider={provider} 不受支持，可选：{'、'.join(sorted(PROVIDERS))}")

    model_override = settings.llm_model_reasoning if tier == "reasoning" else ""
    model = model_override or settings.chat_model(provider) or PROVIDERS[provider].default_model
    if not model:
        model_env = f"{provider.upper()}_MODEL"
        if tier == "reasoning":
            model_env = f"LLM_MODEL_REASONING 或 {model_env}"
        raise SettingsError(f"tier={tier} provider={provider} 但未配置 {model_env}（该 provider 无默认 chat model）")

    # LLM_THINKING 只作用于 default 档（意图卡 / 簇命名 / 报告等轻量任务）；reasoning 档保持 provider 默认，
    # 且只对声明了 thinking_toggle 的 provider 传扩展参数，其他 provider 零专有调用
    extra: dict[str, Any] = {}
    if tier == "default" and settings.llm_thinking and PROVIDERS[provider].thinking_toggle:
        extra["extra_body"] = {"thinking": {"type": settings.llm_thinking}}

    return ChatOpenAI(
        model=model,
        api_key=settings.chat_api_key(provider),
        base_url=settings.chat_base_url(provider),
        temperature=0.2,
        metadata={"provider": provider},
        **extra,
    )


def structured(
    chat: Any,
    model_cls: type[T],
    system: str,
    user: str,
    node: str = "",
    tier: str = "default",
    max_attempts: int = 3,
) -> tuple[T, LlmCallRecord]:
    """调用 ``chat.with_structured_output(model_cls)`` 得到 ``model_cls`` 实例，schema 不合法时把错误拼回提示重试。

    只有 schema 失败（pydantic ValidationError、parsing_error、类型不对）才重试；网络 / 鉴权等异常直接上抛。
    返回的 LlmCallRecord 记录整次调用的累计延迟与累计 token 用量，节点把它追加进 state["llm_calls"]。
    """
    if max_attempts < 1:
        raise ValueError(f"max_attempts 必须 >= 1，收到 {max_attempts}")

    runnable = chat.with_structured_output(model_cls, include_raw=True)
    provider = (getattr(chat, "metadata", None) or {}).get("provider", "")
    model = getattr(chat, "model_name", "") or getattr(chat, "model", "")
    logger = logging.getLogger(LOGGER_NAME)
    debug = logger.isEnabledFor(logging.DEBUG)

    current_user = user
    total_latency_ms = 0
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    last_error = ""

    for attempt in range(1, max_attempts + 1):
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": current_user},
        ]
        log_event(
            "llm_call_start",
            node=node,
            tier=tier,
            provider=provider,
            model=model,
            attempt=attempt,
            prompt_chars=len(system) + len(user),
        )
        if debug:
            log_event("llm_prompt", node=node, system=system[:_DEBUG_LOG_MAX_CHARS], user=current_user[:_DEBUG_LOG_MAX_CHARS])

        started = time.perf_counter()
        try:
            raw, parsed, error_text = _invoke_once(runnable, messages, model_cls)
        except Exception as exc:
            log_event(
                "llm_call_end",
                node=node,
                attempt=attempt,
                latency_ms=_elapsed_ms(started),
                usage=_usage_fields(None),
                schema_valid=False,
                error=repr(exc),
            )
            raise
        latency_ms = _elapsed_ms(started)
        total_latency_ms += latency_ms

        usage = _usage(raw)
        if usage is not None:
            prompt_tokens = (prompt_tokens or 0) + usage[0]
            completion_tokens = (completion_tokens or 0) + usage[1]
        end_fields: dict[str, Any] = {"schema_valid": not error_text}
        if error_text:
            end_fields["error"] = error_text
        log_event(
            "llm_call_end",
            node=node,
            attempt=attempt,
            latency_ms=latency_ms,
            usage=_usage_fields(usage),
            **end_fields,
        )
        if debug:
            log_event("llm_response", node=node, content=_response_text(raw, parsed)[:_DEBUG_LOG_MAX_CHARS])

        if not error_text:
            record = LlmCallRecord(
                node=node,
                tier=tier,
                provider=provider,
                model=model,
                attempts=attempt,
                latency_ms=total_latency_ms,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                schema_valid_first_try=(attempt == 1),
            )
            return parsed, record

        last_error = error_text
        current_user = f"{user}\n\n上一次输出不符合要求：{error_text}\n请严格按 schema 重新输出，不要输出任何额外说明。"

    raise LLMSchemaError(
        f"node={node or '-'} model={model} 结构化输出连续 {max_attempts} 次不符合 schema，最后一次错误：{last_error}"
    )


def _invoke_once(runnable: Any, messages: list[dict], model_cls: type[T]) -> tuple[Any, T | None, str]:
    """执行一次调用，返回 (raw, parsed, 错误文本)；错误文本为空表示 parsed 是合法的 model_cls 实例。"""
    try:
        result = runnable.invoke(messages)
    except ValidationError as exc:
        return None, None, str(exc)

    if isinstance(result, dict) and "parsed" in result:
        raw, parsed, parsing_error = result.get("raw"), result.get("parsed"), result.get("parsing_error")
    else:
        # 简化 fake 不包 include_raw 这一层，直接把返回值当作 parsed
        raw, parsed, parsing_error = None, result, None

    if parsing_error is not None:
        return raw, None, str(parsing_error)
    if not isinstance(parsed, model_cls):
        return raw, None, f"返回类型 {type(parsed).__name__}，应为 {model_cls.__name__}"
    return raw, parsed, ""


def _usage(raw: Any) -> tuple[int, int] | None:
    """从 AIMessage.usage_metadata 读 (input_tokens, output_tokens)，缺失则 None。"""
    meta = getattr(raw, "usage_metadata", None)
    if not isinstance(meta, dict):
        return None
    input_tokens, output_tokens = meta.get("input_tokens"), meta.get("output_tokens")
    if isinstance(input_tokens, int) and isinstance(output_tokens, int):
        return input_tokens, output_tokens
    return None


def _usage_fields(usage: tuple[int, int] | None) -> dict[str, int | None]:
    return {"prompt_tokens": usage[0] if usage else None, "completion_tokens": usage[1] if usage else None}


def _response_text(raw: Any, parsed: Any) -> str:
    content = getattr(raw, "content", None)
    return str(content if content is not None else parsed)


def _elapsed_ms(started: float) -> int:
    return int((time.perf_counter() - started) * 1000)


__all__ = ["LLMSchemaError", "PROVIDERS", "ProviderSpec", "get_chat_model", "structured"]
