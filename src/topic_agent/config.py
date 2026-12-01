"""应用配置：pydantic-settings 读取 .env / 环境变量，并在运行前校验激活的 provider。

import 与 ``Settings()`` 构造都不做必填校验，保证无 key 的环境（pytest、CI）能正常 import；
真正运行前由 ``Settings.validate_for_run()`` 统一校验**激活的** provider（spec §4.9）。
"""

from __future__ import annotations

from pydantic import ValidationInfo, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

KNOWN_CHAT_PROVIDERS: set[str] = {"glm", "deepseek", "siliconflow"}
KNOWN_EMBEDDING_PROVIDERS: set[str] = {"glm", "siliconflow", "local"}
THINKING_MODES: set[str] = {"enabled", "disabled"}
KNOWN_DATA_SOURCES: set[str] = {"s2", "openalex"}

_API_KEY_ENV = {
    "glm": "GLM_API_KEY",
    "deepseek": "DEEPSEEK_API_KEY",
    "siliconflow": "SILICONFLOW_API_KEY",
}


class SettingsError(Exception):
    """配置缺失或 provider 不受支持；信息中注明对应的 env 变量名。"""


def _unsupported(label: str, value: str, known: set[str]) -> str:
    return f"{label}={value} 不受支持，可选：{'、'.join(sorted(known))}"


class Settings(BaseSettings):
    """全部配置项，字段与 ``.env.example`` 一一对应（env 变量名为字段名大写）。"""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    llm_provider: str = "deepseek"
    embedding_provider: str = "siliconflow"

    deepseek_api_key: str = ""
    deepseek_base_url: str = "https://api.deepseek.com"
    deepseek_model: str = "deepseek-chat"

    glm_api_key: str = ""
    glm_base_url: str = "https://open.bigmodel.cn/api/paas/v4/"
    glm_model: str = "glm-5.3-flash"
    glm_embedding_model: str = "embedding-3"
    glm_embedding_dimensions: int = 1024

    siliconflow_api_key: str = ""
    siliconflow_base_url: str = "https://api.siliconflow.cn/v1"
    siliconflow_model: str = ""  # 硅基流动无默认 chat model，必须由 env 指定
    siliconflow_embedding_model: str = "BAAI/bge-m3"

    local_embedding_model: str = "BAAI/bge-m3"

    llm_reasoning_provider: str = ""
    llm_model_reasoning: str = ""
    llm_thinking: str = ""  # "" 跟随 provider 默认；"enabled" / "disabled" 仅作用于 default 档

    database_url: str = "postgresql://localhost:5432/topic_agent"
    test_database_url: str = "postgresql://localhost:5432/topic_agent_test"
    s2_api_key: str = ""
    # 留空：有 S2_API_KEY 则 S2 主源 + OpenAlex 备份，否则直接 OpenAlex（匿名 S2 共享池不可靠）
    data_source: str = ""
    openalex_mailto: str = ""
    log_level: str = "INFO"
    path_min_distance: float = 0.3

    @field_validator(
        "deepseek_model",
        "glm_model",
        "siliconflow_model",
        "glm_embedding_model",
        "siliconflow_embedding_model",
        "local_embedding_model",
        "deepseek_base_url",
        "glm_base_url",
        "siliconflow_base_url",
        mode="before",
    )
    @classmethod
    def _empty_means_default(cls, value: str, info: ValidationInfo) -> str:
        # .env.example 里 DEEPSEEK_MODEL= 这类留空项被原样复制成 .env 时，不应把默认值覆盖成空串
        if value == "":
            return cls.model_fields[info.field_name].get_default()
        return value

    def _chat_field(self, provider: str, suffix: str) -> str:
        if provider not in KNOWN_CHAT_PROVIDERS:
            raise SettingsError(_unsupported("provider", provider, KNOWN_CHAT_PROVIDERS))
        return getattr(self, f"{provider}_{suffix}")

    def chat_api_key(self, provider: str) -> str:
        """指定 chat provider 的 API key；provider 未知时抛 SettingsError。"""
        return self._chat_field(provider, "api_key")

    def chat_base_url(self, provider: str) -> str:
        return self._chat_field(provider, "base_url")

    def chat_model(self, provider: str) -> str:
        return self._chat_field(provider, "model")

    def _chat_errors(self, provider: str, label: str, model_override: str | None = None) -> list[str]:
        """校验一个 chat provider 的 key 与 model，返回问题列表。

        model_override 为 None 表示主 chat 档（model 直接取该 provider 字段）；为 str 表示
        reasoning 档，空串时回落该 provider 的 model。
        """
        if provider not in KNOWN_CHAT_PROVIDERS:
            return [_unsupported(label, provider, KNOWN_CHAT_PROVIDERS)]
        errors: list[str] = []
        if not self.chat_api_key(provider):
            errors.append(f"{label}={provider} 但未配置 {_API_KEY_ENV[provider]}")
        if not (model_override or self.chat_model(provider)):
            model_env = f"{provider.upper()}_MODEL"
            if model_override is not None:
                model_env = f"LLM_MODEL_REASONING 或 {model_env}"
            errors.append(f"{label}={provider} 但未配置 {model_env}（该 provider 无默认 chat model）")
        return errors

    def validate_for_run(self) -> None:
        """校验激活的 provider 必填项；有问题时把全部原因一次性抛出。"""
        errors = self._chat_errors(self.llm_provider, "LLM_PROVIDER")

        embedding = self.embedding_provider
        if embedding not in KNOWN_EMBEDDING_PROVIDERS:
            errors.append(_unsupported("EMBEDDING_PROVIDER", embedding, KNOWN_EMBEDDING_PROVIDERS))
        elif embedding != "local" and not getattr(self, f"{embedding}_api_key"):
            errors.append(f"EMBEDDING_PROVIDER={embedding} 但未配置 {_API_KEY_ENV[embedding]}")

        if self.llm_reasoning_provider:
            errors.extend(
                self._chat_errors(
                    self.llm_reasoning_provider, "LLM_REASONING_PROVIDER", self.llm_model_reasoning
                )
            )

        if self.llm_thinking and self.llm_thinking not in THINKING_MODES:
            errors.append(_unsupported("LLM_THINKING", self.llm_thinking, THINKING_MODES))

        if self.data_source and self.data_source not in KNOWN_DATA_SOURCES:
            errors.append(_unsupported("DATA_SOURCE", self.data_source, KNOWN_DATA_SOURCES))

        if errors:
            raise SettingsError("；".join(errors))


def load_settings(env_file: str | None = None) -> Settings:
    """读取配置。env_file 为 None 时读默认 .env（不存在也不报错）；shell 变量优先于文件。"""
    if env_file is None:
        return Settings()
    return Settings(_env_file=env_file)
