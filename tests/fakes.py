"""节点测试与端到端测试共用的假依赖：FakeChat / FakeEmbedder / FakeS2 与数据工厂。

全部确定性、无网络、无 PG。FakeChat 按请求的 Pydantic 类分发生成合理实例，默认处理器会让
意图卡 / 簇命名 / 路径生成 / 比较 / 深度分析都能跑通；测试可用 handler 覆盖任意一类。
"""

from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Callable
from typing import Any

from pydantic import BaseModel, ValidationError

from topic_agent.schemas import CandidatePath, Paper, ScoredDimension

DIM = 1024
_CITATION_RE = re.compile(r"\[([A-Za-z0-9]+)\]")


def make_validation_error(model_name: str = "Fake") -> ValidationError:
    return ValidationError.from_exception_data(
        model_name, [{"type": "missing", "loc": ("required_field",), "input": {}}]
    )


def pad_vec(*values: float) -> list[float]:
    """把少量维度补零到 1024 维，便于手工构造可预测的向量。"""
    vec = [float(v) for v in values] + [0.0] * (DIM - len(values))
    return vec[:DIM]


def make_paper(paper_id: str, title: str | None = None, abstract: str | None = None, **overrides: Any) -> Paper:
    fields: dict[str, Any] = {
        "paper_id": paper_id,
        "title": title or f"Paper {paper_id}",
        "abstract": abstract or f"Abstract of {paper_id}. " + "method result experiment " * 20,
        "year": 2024,
        "citations": 10,
        "doi": f"10.1000/{paper_id}",
        "source_tier": "B",
    }
    fields.update(overrides)
    return Paper(**fields)


def _tokens(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t]


def bag_of_words_vec(text: str) -> list[float]:
    """词袋哈希向量：每个不同 token 贡献一个确定性方向，归一化。无共有词的两段文本余弦≈0。"""
    vec = [0.0] * DIM
    for token in set(_tokens(text)):
        digest = hashlib.sha1(token.encode()).digest()
        for i in range(0, 16, 4):
            idx = int.from_bytes(digest[i : i + 4], "big") % DIM
            sign = 1.0 if digest[(i + 3) % 20] % 2 else -1.0
            vec[idx] += sign
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


def cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    na = math.sqrt(sum(x * x for x in a)) or 1.0
    nb = math.sqrt(sum(x * x for x in b)) or 1.0
    return dot / (na * nb)


Handler = Callable[[type[BaseModel], list[dict]], BaseModel]


def default_handler(cls: type[BaseModel], messages: list[dict]) -> BaseModel:
    """按类名生成合理实例：引用 id 从 user 提示里提取，保证生成的引用在检索集内。"""
    name = cls.__name__
    user_text = "\n".join(str(m.get("content", "")) for m in messages if m.get("role") == "user")
    ids = _CITATION_RE.findall(user_text)
    cite0 = f"[{ids[0]}]" if ids else "[unknown0]"
    cite = lambda i: f"[{ids[i % len(ids)]}]" if ids else f"[unknown{i}]"  # noqa: E731

    if name == "IntentCard":
        return cls.model_validate(
            {
                "core_question": "How to detect hallucinations in LLMs without labels?",
                "key_concepts": ["hallucination", "detection", "LLM"],
                "search_query": "LLM hallucination detection unsupervised",
                "time_window": [2021, 2026],
                "ambiguity_notes": [],
            }
        )
    if name == "ClusterNaming":
        return cls.model_validate({"name": "主题簇", "description": "该簇关注的方法与应用。"})
    if name == "PathBatch":
        # 四条路径刻意使用互不重叠的词汇：词袋向量下两两余弦距离 > 0.3，才不会被 path_gen 判为近似重复
        specs = [
            ("Unsupervised consistency probing", "Can self-consistency scores flag hallucinated statements without labels?", "Sample multiple generations and measure their disagreement"),
            ("Retrieval grounded verification", "Does evidence retrieval reduce factual errors in generated answers?", "Attach retrieved passages and check entailment"),
            ("Uncertainty calibration signals", "Do token probabilities predict fabricated claims?", "Train a calibrator on logit features"),
            ("Self-check prompting pipelines", "Can chain-of-verification questioning expose unsupported content?", "Generate verification questions and cross-examine them"),
        ]
        paths = [
            CandidatePath(
                path_id=f"P{i + 1}",
                title=title,
                research_question=f"{question} {cite(i)}",
                approach=f"{approach} {cite(i)}",
                novelty=ScoredDimension(score=3.0 + 0.5 * i, reasoning=f"Novel because {cite(i)}"),
                feasibility=ScoredDimension(score=4.0, reasoning=f"Feasible with 4xA100 {cite0}"),
            )
            for i, (title, question, approach) in enumerate(specs)
        ]
        return cls.model_validate({"paths": paths})
    if name == "PathScores":
        return cls.model_validate(
            {"path_id": "P1", "impact": {"score": 4.0, "reasoning": "high impact"}, "risk": {"score": 2.0, "reasoning": "low risk"}, "confidence": {"impact": 0.9, "risk": 0.8}}
        )
    if name == "CompareBatch":
        path_ids = sorted(set(re.findall(r"\bP\d+\b", user_text))) or ["P1", "P2", "P3", "P4"]
        return cls.model_validate(
            {
                "scores": [
                    {"path_id": pid, "impact": {"score": 4.0, "reasoning": "high impact"}, "risk": {"score": 2.0, "reasoning": "low risk"}, "confidence": {"impact": 0.9, "risk": 0.8}}
                    for pid in path_ids
                ]
            }
        )
    if name == "ConflictBatch":
        # 默认给前两条路径制造一处冲突，让 compare 阶段的 evidence 在端到端里也有覆盖
        path_ids = sorted(set(re.findall(r"\bP\d+\b", user_text)))
        if len(path_ids) < 2:
            return cls.model_validate({"conflicts": []})
        return cls.model_validate(
            {"conflicts": [{"path_a": path_ids[0], "path_b": path_ids[1], "description": f"两条路径对同一文献的解读相反 {cite0}"}]}
        )
    if name == "DeepAnalysis":
        return cls.model_validate(
            {
                "path_id": "P1",
                "recommended_approach": f"Build a self-check pipeline {cite0}",
                "timeline_estimate": "1 semester",
                "potential_risks": [f"Weak baseline coverage {cite0}"],
            }
        )
    raise NotImplementedError(f"FakeChat 没有类 {name} 的默认处理器，请在测试里传入自定义 handler")


class _FakeRunnable:
    def __init__(self, chat: FakeChat, cls: type[BaseModel]) -> None:
        self._chat = chat
        self._cls = cls

    def invoke(self, messages: list[dict]) -> dict:
        self._chat.calls.append((self._cls, messages))
        if self._chat.fail_times > 0:
            self._chat.fail_times -= 1
            raise make_validation_error(self._cls.__name__)
        parsed = self._chat.handler(self._cls, messages)
        return {"raw": None, "parsed": parsed, "parsing_error": None}


class FakeChat:
    """按 model_cls 分发的假 LLM。``fail_times``：前 N 次 invoke 抛 ValidationError（测重试）。"""

    def __init__(self, handler: Handler | None = None, fail_times: int = 0) -> None:
        self.metadata = {"provider": "fake"}
        self.model_name = "fake-model"
        self.handler = handler or default_handler
        self.fail_times = fail_times
        self.calls: list[tuple[type[BaseModel], list[dict]]] = []

    def with_structured_output(self, cls: type[BaseModel], **kwargs: Any) -> _FakeRunnable:
        return _FakeRunnable(self, cls)

    def requests_for(self, cls: type[BaseModel]) -> list[list[dict]]:
        return [messages for requested, messages in self.calls if requested is cls]


class FakeEmbedder:
    """确定性词袋向量；``overrides`` 可对指定文本精确指定向量。记录每次 embed 的文本。"""

    name = "fake"
    model = "fake-bag-of-words"

    def __init__(self, overrides: dict[str, list[float]] | None = None) -> None:
        self.overrides = overrides or {}
        self.calls: list[list[str]] = []

    def embed(self, texts: list[str]) -> list[list[float]]:
        self.calls.append(list(texts))
        return [self.overrides.get(t) or bag_of_words_vec(t) for t in texts]

    @property
    def all_texts(self) -> list[str]:
        return [t for batch in self.calls for t in batch]


class FakeS2:
    """按 query 返回预设论文的假 S2 客户端；记录查询与 references 调用。"""

    def __init__(self, default: list[Paper] | None = None, by_query: dict[str, list[Paper]] | None = None) -> None:
        self.default = default or []
        self.by_query = by_query or {}
        self.queries: list[tuple[str, int]] = []
        self.reference_calls: list[list[str]] = []
        self.refs: dict[str, list[str]] = {}

    def search(self, query: str, limit: int = 150) -> list[Paper]:
        self.queries.append((query, limit))
        return list(self.by_query.get(query, self.default))[:limit]

    def references(self, paper_ids: list[str]) -> dict[str, list[str]]:
        self.reference_calls.append(list(paper_ids))
        return {paper_id: list(self.refs.get(paper_id, [])) for paper_id in paper_ids}


class RecordingRepo:
    """只记录 set_session_status 的最小 repo，供不关心持久化的节点测试使用。"""

    def __init__(self) -> None:
        self.statuses: list[tuple[str, str, str | None]] = []

    def set_session_status(self, session_id: str, status: str, report_path: str | None = None) -> None:
        self.statuses.append((session_id, status, report_path))
