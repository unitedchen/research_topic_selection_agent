"""可插拔 Embedding（spec §4.7）：OpenAI 兼容接口（glm / siliconflow）与本地 sentence-transformers 两种实现。

``embed()`` 内部按 ``BATCH_SIZE`` 分批，首次调用即校验输出维度等于 ``EXPECTED_DIM``——
``papers.embedding`` 列是 ``vector(1024)``，维度不对若拖到写库才暴露，排查成本高得多。
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterable
from typing import Protocol

import openai

from topic_agent.config import KNOWN_EMBEDDING_PROVIDERS, Settings
from topic_agent.logging_setup import log_event

EXPECTED_DIM = 1024
BATCH_SIZE = 64


class EmbeddingClient(Protocol):
    """所有实现的共同接口；``name`` 写入 ``papers.embedding_model``，``model`` 仅用于日志。"""

    name: str
    model: str

    def embed(self, texts: list[str]) -> list[list[float]]: ...


def _batches(texts: list[str]) -> list[list[str]]:
    return [texts[i : i + BATCH_SIZE] for i in range(0, len(texts), BATCH_SIZE)]


def _checked_dim(vectors: list[list[float]], model: str) -> int:
    if not vectors:
        raise ValueError(f"embedding 模型 {model} 未返回任何向量")
    dim = len(vectors[0])
    if dim != EXPECTED_DIM:
        raise ValueError(f"embedding 模型 {model} 输出 {dim} 维，期望 {EXPECTED_DIM} 维")
    return dim


def _embed_in_batches(
    texts: list[str],
    name: str,
    model: str,
    encode_batch: Callable[[list[str]], Iterable[Iterable[float]]],
) -> list[list[float]]:
    started = time.perf_counter()
    vectors: list[list[float]] = []
    dim: int | None = None
    for batch in _batches(texts):
        batch_vectors = [[float(x) for x in row] for row in encode_batch(batch)]
        if dim is None:
            dim = _checked_dim(batch_vectors, model)
        vectors.extend(batch_vectors)
    # 向量与文本按下标对齐入库，少一条就会张冠李戴，必须拦住
    if len(vectors) != len(texts):
        raise ValueError(f"embedding 模型 {model} 返回 {len(vectors)} 条向量，期望 {len(texts)} 条")
    log_event(
        "embedding_call",
        provider=name,
        model=model,
        n_texts=len(texts),
        dim=dim,
        latency_ms=int((time.perf_counter() - started) * 1000),
    )
    return vectors


class OpenAICompatibleEmbedding:
    """glm / siliconflow 等 OpenAI 兼容 embeddings 接口；两者只差 base_url、model 与是否传 dimensions。"""

    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
        dimensions: int | None = None,
        client: openai.OpenAI | None = None,
        name: str = "openai-compatible",
    ) -> None:
        self.name = name
        self.model = model
        self.dimensions = dimensions
        self.client = client if client is not None else openai.OpenAI(base_url=base_url, api_key=api_key)

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        extra = {"dimensions": self.dimensions} if self.dimensions else {}

        def encode_batch(batch: list[str]) -> list[list[float]]:
            response = self.client.embeddings.create(model=self.model, input=batch, **extra)
            return [item.embedding for item in response.data]

        return _embed_in_batches(texts, self.name, self.model, encode_batch)


def _load_local_model(model_name: str):
    try:
        import sentence_transformers  # noqa: PLC0415 - optional 依赖，仅 EMBEDDING_PROVIDER=local 时需要
    except ImportError as exc:
        raise ImportError(
            "EMBEDDING_PROVIDER=local 需要 sentence-transformers，请先执行 `uv sync --extra local-embedding`"
        ) from exc
    return sentence_transformers.SentenceTransformer(model_name)


class LocalEmbedding:
    """sentence-transformers 本地推理；模型在首次 ``embed()`` 时才加载，构造不触发下载。"""

    def __init__(self, model_name: str, name: str = "local") -> None:
        self.name = name
        self.model = model_name
        self._model = None

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        if self._model is None:
            self._model = _load_local_model(self.model)

        def encode_batch(batch: list[str]) -> Iterable[Iterable[float]]:
            return self._model.encode(batch, normalize_embeddings=True)

        return _embed_in_batches(texts, self.name, self.model, encode_batch)


def get_embedding_client(settings: Settings) -> EmbeddingClient:
    """按 ``EMBEDDING_PROVIDER`` 选择实现：glm 传 dimensions，siliconflow 不传（spec §4.7）。"""
    provider = settings.embedding_provider
    if provider == "glm":
        return OpenAICompatibleEmbedding(
            settings.glm_base_url,
            settings.glm_api_key,
            settings.glm_embedding_model,
            dimensions=settings.glm_embedding_dimensions,
            name="glm",
        )
    if provider == "siliconflow":
        return OpenAICompatibleEmbedding(
            settings.siliconflow_base_url,
            settings.siliconflow_api_key,
            settings.siliconflow_embedding_model,
            name="siliconflow",
        )
    if provider == "local":
        return LocalEmbedding(settings.local_embedding_model)
    raise ValueError(
        f"EMBEDDING_PROVIDER={provider} 不受支持，可选：{'、'.join(sorted(KNOWN_EMBEDDING_PROVIDERS))}"
    )


__all__ = [
    "BATCH_SIZE",
    "EXPECTED_DIM",
    "EmbeddingClient",
    "LocalEmbedding",
    "OpenAICompatibleEmbedding",
    "get_embedding_client",
]
