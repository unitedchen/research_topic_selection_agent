"""verify.py 单元测试：纯函数，断言引用提取 / 分流 / EvidenceItem 构建与 ``verify`` 日志事件。"""

from __future__ import annotations

import logging
from collections.abc import Iterator

import pytest

from topic_agent.schemas import Paper
from topic_agent.verify import (
    CITATION_RE,
    VerificationResult,
    build_evidence,
    check_citations,
    extract_citations,
)

LONG_ABSTRACT = (
    "Retrieval-augmented generation reduces hallucination by grounding answers in retrieved passages. " * 4
)


class MemoryHandler(logging.Handler):
    """把每条 LogRecord 的 event_fields 存进 list，供测试直接读字段。"""

    def __init__(self) -> None:
        super().__init__()
        self.events: list[dict] = []

    def emit(self, record: logging.LogRecord) -> None:
        fields = getattr(record, "event_fields", None)
        if fields is not None:
            self.events.append(fields)


@pytest.fixture
def memory_handler() -> Iterator[MemoryHandler]:
    """挂到 topic_agent logger；测试结束后卸载并恢复原级别。"""
    logger = logging.getLogger("topic_agent")
    handler = MemoryHandler()
    saved_level = logger.level
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    yield handler
    logger.removeHandler(handler)
    handler.close()
    logger.setLevel(saved_level)


def make_paper(paper_id: str, abstract: str = LONG_ABSTRACT, source_tier: str = "C") -> Paper:
    return Paper(paper_id=paper_id, title=f"Paper {paper_id}", abstract=abstract, source_tier=source_tier)


def test_citation_re_pattern_matches_spec():
    assert CITATION_RE.pattern == r"\[([A-Za-z0-9]+)\]"


def test_extract_citations_dedup_in_order():
    assert extract_citations("a [abc] ... [abc] [def]") == ["abc", "def"]


def test_extract_ignores_non_bracket_text():
    assert extract_citations("abc [x-y] [ ] plain [Zz9]") == ["Zz9"]
    assert extract_citations("no citations here") == []


def test_check_citations_split():
    result = check_citations(["c", "a", "d", "b"], {"a", "b", "c"})
    assert isinstance(result, VerificationResult)
    assert result.valid == ["c", "a", "b"]
    assert result.invalid == ["d"]
    assert result.rate == 0.75


def test_check_citations_empty_is_one():
    result = check_citations([], {"a"})
    assert result.valid == []
    assert result.invalid == []
    assert result.rate == 1.0


def test_check_citations_dedupes_ids():
    result = check_citations(["a", "a", "b", "x", "x"], {"a", "b"})
    assert result.valid == ["a", "b"]
    assert result.invalid == ["x"]
    assert result.rate == 2 / 3


def test_build_evidence_one_row_per_pair():
    papers = {"a": make_paper("a"), "b": make_paper("b"), "c": make_paper("c")}
    claims = ["first cites [a] and [b]", "second cites [c]"]
    rows = build_evidence("path_gen", claims, {"a", "b", "c"}, papers, confidence=0.7)
    assert [(row.claim, row.paper_id) for row in rows] == [
        (claims[0], "a"),
        (claims[0], "b"),
        (claims[1], "c"),
    ]
    assert all(row.stage == "path_gen" for row in rows)
    assert all(row.confidence == 0.7 for row in rows)
    assert all(row.verification_status == "verified" for row in rows)


def test_build_evidence_marks_unverified_and_quote():
    papers = {"good": make_paper("good", source_tier="B")}
    good, ghost = build_evidence("compare", ["see [good] and [ghost]"], {"good"}, papers)
    assert good.verification_status == "verified"
    assert good.quote == LONG_ABSTRACT[:280]
    assert len(good.quote) == 280
    assert good.source_tier == "B"
    assert ghost.verification_status == "unverified"
    assert ghost.quote is None
    assert ghost.source_tier is None
    assert ghost.confidence is None


def test_build_evidence_skips_claim_without_citation():
    rows = build_evidence("report", ["no citation", "has [a]", "also none"], {"a"}, {"a": make_paper("a")})
    assert [(row.claim, row.paper_id) for row in rows] == [("has [a]", "a")]


def test_build_evidence_dedupes_repeated_citation_in_claim():
    claim = "[a] is key, as [a] shows"
    rows = build_evidence("path_gen", [claim], {"a"}, {"a": make_paper("a")})
    assert [(row.claim, row.paper_id) for row in rows] == [(claim, "a")]


def test_build_evidence_logs_verify_event(memory_handler: MemoryHandler):
    build_evidence("path_gen", ["[a] [b]", "[b] [ghost]"], {"a"}, {"a": make_paper("a")})
    verify_events = [event for event in memory_handler.events if event["event"] == "verify"]
    assert len(verify_events) == 1
    event = verify_events[0]
    assert event["stage"] == "path_gen"
    assert event["n_citations"] == 4
    assert event["n_valid"] == 1
    assert event["n_invalid"] == 3
    assert event["invalid_ids"] == ["b", "ghost"]
