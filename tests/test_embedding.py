"""embedding.py 单元测试：OpenAI 兼容实现用注入的假 client，本地实现往 sys.modules 注入假的 sentence_transformers。

不访问网络、不需要 API key、不下载模型；日志断言走内存 handler。
"""

from __future__ import annotations

import logging
import sys
import types
from types import SimpleNamespace

import openai
import pytest

from topic_agent.config import Settings
from topic_agent.embedding import (
    BATCH_SIZE,
    EXPECTED_DIM,
    LocalEmbedding,
    OpenAICompatibleEmbedding,
    get_embedding_client,
)


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    # shell 里若 export 过 EMBEDDING_PROVIDER 等，会覆盖 Settings() 从 .env 读到的值
    for name in Settings.model_fields:
        monkeypatch.delenv(name.upper(), raising=False)


# ---------- fakes ----------


class FakeEmbeddings:
    """模拟 ``openai.OpenAI().embeddings``：记录每次 create 的参数，返回与 input 等长、固定维度的向量。"""

    def __init__(self, dim: int = EXPECTED_DIM) -> None:
        self.dim = dim
        self.calls: list[dict] = []

    def create(self, model: str, input: list[str], **kwargs):  # noqa: A002 - 与 SDK 参数名一致
        self.calls.append({"model": model, "input": list(input), **kwargs})
        return SimpleNamespace(data=[SimpleNamespace(embedding=[0.0] * self.dim) for _ in input])


class FakeOpenAIClient:
    def __init__(self, dim: int = EXPECTED_DIM) -> None:
        self.embeddings = FakeEmbeddings(dim)


@pytest.fixture
def fake_client() -> FakeOpenAIClient:
    return FakeOpenAIClient()


class FakeSentenceTransformer:
    """记录 encode 调用；instances 让测试拿到被构造的实例。"""

    dim = EXPECTED_DIM
    instances: list["FakeSentenceTransformer"] = []

    def __init__(self, model_name: str) -> None:
        self.model_name = model_name
        self.encode_calls: list[dict] = []
        FakeSentenceTransformer.instances.append(self)

    def encode(self, batch: list[str], normalize_embeddings: bool = False) -> list[list[float]]:
        self.encode_calls.append({"batch": list(batch), "normalize_embeddings": normalize_embeddings})
        return [[0.1] * FakeSentenceTransformer.dim for _ in batch]


@pytest.fixture
def fake_sentence_transformers(monkeypatch) -> type[FakeSentenceTransformer]:
    module = types.ModuleType("sentence_transformers")
    module.SentenceTransformer = FakeSentenceTransformer  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "sentence_transformers", module)
    FakeSentenceTransformer.instances = []
    return FakeSentenceTransformer


class MemoryHandler(logging.Handler):
    def __init__(self) -> None:
        super().__init__()
        self.events: list[dict] = []

    def emit(self, record: logging.LogRecord) -> None:
        fields = getattr(record, "event_fields", None)
        if fields is not None:
            self.events.append(fields)


@pytest.fixture
def memory_handler():
    logger = logging.getLogger("topic_agent")
    saved_level = logger.level
    handler = MemoryHandler()
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    yield handler
    logger.removeHandler(handler)
    handler.close()
    logger.setLevel(saved_level)


def _client(fake_client: FakeOpenAIClient, **kwargs) -> OpenAICompatibleEmbedding:
    return OpenAICompatibleEmbedding("https://example.invalid/v1", "k", "embedding-3", client=fake_client, **kwargs)


# ---------- OpenAICompatibleEmbedding ----------


def test_openai_compatible_batches_by_64(fake_client):
    texts = [f"paper {i}" for i in range(100)]

    vectors = _client(fake_client).embed(texts)

    calls = fake_client.embeddings.calls
    assert BATCH_SIZE == 64
    assert [len(c["input"]) for c in calls] == [64, 36]
    assert all(c["model"] == "embedding-3" for c in calls)
    assert [t for c in calls for t in c["input"]] == texts  # 顺序保持
    assert len(vectors) == 100
    assert all(len(v) == EXPECTED_DIM for v in vectors)
    assert all(isinstance(x, float) for v in vectors for x in v[:3])


def test_dimensions_param_passed_for_glm_only(fake_client):
    _client(fake_client, dimensions=1024).embed(["a"])
    assert fake_client.embeddings.calls[0]["dimensions"] == 1024

    _client(fake_client, dimensions=None).embed(["b"])
    assert "dimensions" not in fake_client.embeddings.calls[1]


def test_dim_mismatch_raises():
    fake = FakeOpenAIClient(dim=768)

    with pytest.raises(ValueError) as exc_info:
        _client(fake, dimensions=1024).embed([f"t{i}" for i in range(100)])

    message = str(exc_info.value)
    assert "768" in message
    assert "embedding-3" in message
    assert str(EXPECTED_DIM) in message
    assert len(fake.embeddings.calls) == 1  # 第一批就拦住，不再继续请求


def test_embed_empty_returns_empty(fake_client):
    assert _client(fake_client).embed([]) == []
    assert fake_client.embeddings.calls == []

    # 本地实现在空输入时不应触发模型加载（未注入假模块，若去 import 会 ImportError）
    assert LocalEmbedding("BAAI/bge-m3").embed([]) == []


# ---------- get_embedding_client ----------


def test_get_embedding_client_dispatch():
    settings = Settings(
        embedding_provider="local",
        local_embedding_model="Qwen/Qwen3-Embedding-0.6B",
        glm_api_key="k-glm",
        siliconflow_api_key="k-sf",
    )

    local = get_embedding_client(settings)
    assert isinstance(local, LocalEmbedding)
    assert (local.name, local.model) == ("local", "Qwen/Qwen3-Embedding-0.6B")

    glm = get_embedding_client(settings.model_copy(update={"embedding_provider": "glm"}))
    assert isinstance(glm, OpenAICompatibleEmbedding)
    assert glm.name == "glm"
    assert glm.model == settings.glm_embedding_model == "embedding-3"
    assert glm.dimensions == settings.glm_embedding_dimensions == 1024
    assert isinstance(glm.client, openai.OpenAI)  # 未注入 client 时按 base_url / api_key 自建
    assert glm.client.api_key == "k-glm"
    assert str(glm.client.base_url).rstrip("/") == settings.glm_base_url.rstrip("/")

    siliconflow = get_embedding_client(settings.model_copy(update={"embedding_provider": "siliconflow"}))
    assert isinstance(siliconflow, OpenAICompatibleEmbedding)
    assert siliconflow.name == "siliconflow"
    assert siliconflow.model == settings.siliconflow_embedding_model == "BAAI/bge-m3"
    assert siliconflow.dimensions is None
    assert siliconflow.client.api_key == "k-sf"
    assert str(siliconflow.client.base_url).rstrip("/") == settings.siliconflow_base_url.rstrip("/")


def test_get_embedding_client_unknown_raises():
    with pytest.raises(ValueError, match="EMBEDDING_PROVIDER=foo"):
        get_embedding_client(Settings(embedding_provider="foo"))


# ---------- LocalEmbedding ----------


def test_local_embedding_batches_and_missing_dep(fake_sentence_transformers, monkeypatch):
    texts = [f"paper {i}" for i in range(100)]
    client = LocalEmbedding("BAAI/bge-m3")
    assert fake_sentence_transformers.instances == []  # __init__ 不加载模型
    assert (client.name, client.model) == ("local", "BAAI/bge-m3")

    vectors = client.embed(texts)

    assert len(vectors) == 100
    assert all(len(v) == EXPECTED_DIM for v in vectors)
    (encoder,) = fake_sentence_transformers.instances
    assert encoder.model_name == "BAAI/bge-m3"
    assert [len(c["batch"]) for c in encoder.encode_calls] == [64, 36]
    assert [t for c in encoder.encode_calls for t in c["batch"]] == texts
    assert all(c["normalize_embeddings"] is True for c in encoder.encode_calls)

    client.embed(["again"])
    assert len(fake_sentence_transformers.instances) == 1  # 复用已加载模型

    # sys.modules 里置 None 让 import 必定失败，无论机器上是否真的装了 sentence-transformers
    monkeypatch.setitem(sys.modules, "sentence_transformers", None)
    with pytest.raises(ImportError, match="--extra local-embedding"):
        LocalEmbedding("BAAI/bge-m3").embed(["x"])


def test_local_embedding_dim_mismatch_raises(fake_sentence_transformers):
    fake_sentence_transformers.dim = 768

    with pytest.raises(ValueError) as exc_info:
        LocalEmbedding("BAAI/bge-m3").embed(["x"])

    assert "768" in str(exc_info.value)
    assert "BAAI/bge-m3" in str(exc_info.value)


# ---------- 日志 ----------


def test_embedding_call_event_logged(fake_client, memory_handler):
    _client(fake_client, name="glm").embed([f"t{i}" for i in range(100)])

    (event,) = memory_handler.events
    assert event["event"] == "embedding_call"  # 每次 embed() 整体一条，而非每批一条
    assert set(event) == {"ts", "level", "session_id", "event", "provider", "model", "n_texts", "dim", "latency_ms"}
    assert event["provider"] == "glm"
    assert event["model"] == "embedding-3"
    assert event["n_texts"] == 100
    assert event["dim"] == EXPECTED_DIM
    assert isinstance(event["latency_ms"], int)
