"""config.py 单元测试：.env 解析、chat 访问器与 validate_for_run 的激活 provider 校验。

每个用例把配置写进 tmp_path 下的临时 .env 并显式传给 load_settings，不依赖真实 .env、
PG 或网络；autouse fixture 清掉机器 shell 里可能存在的同名变量，避免其覆盖临时文件。
"""

from __future__ import annotations

import importlib

import pytest

from topic_agent.config import (
    KNOWN_CHAT_PROVIDERS,
    KNOWN_EMBEDDING_PROVIDERS,
    Settings,
    SettingsError,
    load_settings,
)


def _settings_from_env_file(tmp_path, **env) -> Settings:
    env_file = tmp_path / ".env"
    env_file.write_text("".join(f"{k}={v}\n" for k, v in env.items()), encoding="utf-8")
    return load_settings(str(env_file))


def test_known_provider_sets():
    assert KNOWN_CHAT_PROVIDERS == {"glm", "deepseek", "siliconflow"}
    assert KNOWN_EMBEDDING_PROVIDERS == {"glm", "siliconflow", "local"}


def test_load_settings_reads_env_file(tmp_path):
    settings = _settings_from_env_file(
        tmp_path,
        LLM_PROVIDER="glm",
        GLM_API_KEY="sk-glm-test",
        GLM_EMBEDDING_DIMENSIONS="512",
        LOG_LEVEL="DEBUG",
        PATH_MIN_DISTANCE="0.45",
    )
    assert settings.llm_provider == "glm"
    assert settings.glm_api_key == "sk-glm-test"
    assert settings.glm_embedding_dimensions == 512
    assert settings.log_level == "DEBUG"
    assert settings.path_min_distance == pytest.approx(0.45)
    # 未出现在 .env 中的字段保持默认值
    assert settings.embedding_provider == "siliconflow"
    assert settings.deepseek_model == "deepseek-chat"
    assert settings.database_url == "postgresql://localhost:5432/topic_agent"
    assert settings.test_database_url == "postgresql://localhost:5432/topic_agent_test"


def test_shell_env_overrides_env_file(tmp_path, monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "glm")
    settings = _settings_from_env_file(tmp_path, LLM_PROVIDER="deepseek")
    assert settings.llm_provider == "glm"


def test_empty_model_in_env_falls_back_to_default(tmp_path):
    # .env.example 里 DEEPSEEK_MODEL= / GLM_MODEL= 留空，原样复制成 .env 不应清掉默认 model
    settings = _settings_from_env_file(
        tmp_path, DEEPSEEK_MODEL="", GLM_MODEL="", SILICONFLOW_MODEL=""
    )
    assert settings.deepseek_model == "deepseek-chat"
    assert settings.glm_model == "glm-5.3-flash"
    assert settings.siliconflow_model == ""


def test_import_without_env_does_not_raise(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # 默认 .env 相对 CWD 解析，临时目录里不存在
    importlib.import_module("topic_agent.config")
    settings = load_settings()
    assert settings.llm_provider == "deepseek"
    assert settings.deepseek_api_key == ""
    # 校验只在 validate_for_run 时发生：无 key 环境下 import / 构造都不报错
    with pytest.raises(SettingsError):
        settings.validate_for_run()


def test_chat_accessors_map_provider_fields(tmp_path):
    settings = _settings_from_env_file(
        tmp_path,
        DEEPSEEK_API_KEY="sk-deepseek",
        GLM_API_KEY="sk-glm",
        GLM_MODEL="glm-4-air",
        SILICONFLOW_API_KEY="sk-sf",
        SILICONFLOW_MODEL="deepseek-ai/DeepSeek-V3",
    )
    assert settings.chat_api_key("deepseek") == "sk-deepseek"
    assert settings.chat_base_url("deepseek") == "https://api.deepseek.com"
    assert settings.chat_model("deepseek") == "deepseek-chat"
    assert settings.chat_api_key("glm") == "sk-glm"
    assert settings.chat_base_url("glm") == "https://open.bigmodel.cn/api/paas/v4/"
    assert settings.chat_model("glm") == "glm-4-air"
    assert settings.chat_api_key("siliconflow") == "sk-sf"
    assert settings.chat_base_url("siliconflow") == "https://api.siliconflow.cn/v1"
    assert settings.chat_model("siliconflow") == "deepseek-ai/DeepSeek-V3"


@pytest.mark.parametrize("accessor", ["chat_api_key", "chat_base_url", "chat_model"])
def test_chat_accessors_unknown_provider_raises(tmp_path, accessor):
    settings = _settings_from_env_file(tmp_path)
    with pytest.raises(SettingsError, match="openai"):
        getattr(settings, accessor)("openai")


def test_validate_for_run_ok_with_deepseek(tmp_path):
    settings = _settings_from_env_file(
        tmp_path,
        LLM_PROVIDER="deepseek",
        DEEPSEEK_API_KEY="sk-deepseek",
        EMBEDDING_PROVIDER="siliconflow",
        SILICONFLOW_API_KEY="sk-sf",
    )
    assert settings.validate_for_run() is None


def test_validate_for_run_missing_key_raises(tmp_path):
    settings = _settings_from_env_file(
        tmp_path, LLM_PROVIDER="deepseek", EMBEDDING_PROVIDER="local"
    )
    with pytest.raises(SettingsError, match="LLM_PROVIDER=deepseek 但未配置 DEEPSEEK_API_KEY"):
        settings.validate_for_run()


def test_validate_for_run_siliconflow_needs_chat_model(tmp_path):
    settings = _settings_from_env_file(
        tmp_path,
        LLM_PROVIDER="siliconflow",
        SILICONFLOW_API_KEY="sk-sf",
        EMBEDDING_PROVIDER="siliconflow",
    )
    with pytest.raises(SettingsError, match="SILICONFLOW_MODEL"):
        settings.validate_for_run()

    ok = _settings_from_env_file(
        tmp_path,
        LLM_PROVIDER="siliconflow",
        SILICONFLOW_API_KEY="sk-sf",
        SILICONFLOW_MODEL="deepseek-ai/DeepSeek-V3",
        EMBEDDING_PROVIDER="siliconflow",
    )
    assert ok.validate_for_run() is None


def test_validate_for_run_local_embedding_needs_no_key(tmp_path):
    settings = _settings_from_env_file(
        tmp_path,
        LLM_PROVIDER="deepseek",
        DEEPSEEK_API_KEY="sk-deepseek",
        EMBEDDING_PROVIDER="local",
    )
    assert settings.validate_for_run() is None


@pytest.mark.parametrize(
    ("provider", "env_name"), [("glm", "GLM_API_KEY"), ("siliconflow", "SILICONFLOW_API_KEY")]
)
def test_validate_for_run_embedding_provider_needs_key(tmp_path, provider, env_name):
    settings = _settings_from_env_file(
        tmp_path,
        LLM_PROVIDER="deepseek",
        DEEPSEEK_API_KEY="sk-deepseek",
        EMBEDDING_PROVIDER=provider,
    )
    with pytest.raises(SettingsError, match=env_name):
        settings.validate_for_run()


def test_validate_for_run_unknown_provider_raises(tmp_path):
    settings = _settings_from_env_file(tmp_path, LLM_PROVIDER="openai", DEEPSEEK_API_KEY="sk-x")
    with pytest.raises(SettingsError, match="LLM_PROVIDER=openai"):
        settings.validate_for_run()

    settings = _settings_from_env_file(
        tmp_path, DEEPSEEK_API_KEY="sk-x", EMBEDDING_PROVIDER="openai"
    )
    with pytest.raises(SettingsError, match="EMBEDDING_PROVIDER=openai"):
        settings.validate_for_run()


def test_validate_for_run_reasoning_provider_needs_key(tmp_path):
    settings = _settings_from_env_file(
        tmp_path,
        LLM_PROVIDER="deepseek",
        DEEPSEEK_API_KEY="sk-deepseek",
        EMBEDDING_PROVIDER="local",
        LLM_REASONING_PROVIDER="glm",
    )
    with pytest.raises(SettingsError, match="LLM_REASONING_PROVIDER=glm 但未配置 GLM_API_KEY"):
        settings.validate_for_run()


def test_validate_for_run_reasoning_provider_rules(tmp_path):
    base = dict(LLM_PROVIDER="deepseek", DEEPSEEK_API_KEY="sk-deepseek", EMBEDDING_PROVIDER="local")

    with pytest.raises(SettingsError, match="LLM_REASONING_PROVIDER=openai"):
        _settings_from_env_file(tmp_path, **base, LLM_REASONING_PROVIDER="openai").validate_for_run()

    # siliconflow 无默认 model：LLM_MODEL_REASONING 与 SILICONFLOW_MODEL 都为空 -> 报错
    with pytest.raises(SettingsError, match="LLM_MODEL_REASONING"):
        _settings_from_env_file(
            tmp_path, **base, LLM_REASONING_PROVIDER="siliconflow", SILICONFLOW_API_KEY="sk-sf"
        ).validate_for_run()

    # glm 有默认 model：给 key 即可
    ok = _settings_from_env_file(
        tmp_path, **base, LLM_REASONING_PROVIDER="glm", GLM_API_KEY="sk-glm"
    )
    assert ok.validate_for_run() is None

    # 显式指定 LLM_MODEL_REASONING 也可
    ok = _settings_from_env_file(
        tmp_path,
        **base,
        LLM_REASONING_PROVIDER="siliconflow",
        SILICONFLOW_API_KEY="sk-sf",
        LLM_MODEL_REASONING="Qwen/Qwen3-235B-A22B",
    )
    assert ok.validate_for_run() is None


@pytest.mark.parametrize("mode", ["enabled", "disabled"])
def test_validate_for_run_accepts_thinking_modes(tmp_path, mode):
    settings = _settings_from_env_file(
        tmp_path,
        LLM_PROVIDER="glm",
        GLM_API_KEY="sk-glm",
        EMBEDDING_PROVIDER="local",
        LLM_THINKING=mode,
    )
    assert settings.llm_thinking == mode
    assert settings.validate_for_run() is None


def test_validate_for_run_rejects_unknown_thinking_mode(tmp_path):
    settings = _settings_from_env_file(
        tmp_path,
        LLM_PROVIDER="glm",
        GLM_API_KEY="sk-glm",
        EMBEDDING_PROVIDER="local",
        LLM_THINKING="maybe",
    )
    with pytest.raises(SettingsError, match="LLM_THINKING=maybe"):
        settings.validate_for_run()
