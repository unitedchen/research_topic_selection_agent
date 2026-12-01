"""数据源选择与会话级 fallback（DESIGN.md §8.1）：有 key 用 S2 主源 + OpenAlex 备份，无 key 直接 OpenAlex。"""

from __future__ import annotations

import logging

import pytest

from tests.fakes import FakeEmbedder, make_paper
from topic_agent.config import KNOWN_DATA_SOURCES, Settings, SettingsError
from topic_agent.graph.nodes.retrieval import build_retrieval_node
from topic_agent.logging_setup import LOGGER_NAME
from topic_agent.repository import InMemoryRepository
from topic_agent.schemas import IntentCard, UserInput
from topic_agent.sources import FallbackPaperSource, OpenAlexClient, PaperSource, S2Client, SourceError, get_paper_source
from topic_agent.sources.s2 import S2Error

PAPERS = [make_paper(f"p{i:02d}", year=2024, abstract=f"Abstract {i} about hallucination detection") for i in range(12)]
CARD = IntentCard(core_question="q", key_concepts=["k"], search_query="q", time_window=(2021, 2026))


class FlakySource:
    """search 前 n 次抛给定异常；之后正常返回。"""

    def __init__(self, fail_times: int, exc: BaseException | None = None) -> None:
        self.fail_times = fail_times
        self.exc = exc or S2Error("S2 /paper/search 返回 429，已重试 8 次")
        self.search_calls = 0
        self.reference_calls = 0
        self.closed = False

    def search(self, query: str, limit: int = 150):
        self.search_calls += 1
        if self.search_calls <= self.fail_times:
            raise self.exc
        return PAPERS

    def references(self, paper_ids: list[str]) -> dict[str, list[str]]:
        self.reference_calls += 1
        return {}

    def close(self) -> None:
        self.closed = True


@pytest.fixture
def memory_handler():
    class Collect(logging.Handler):
        def __init__(self) -> None:
            super().__init__()
            self.events: list[dict] = []

        def emit(self, record: logging.LogRecord) -> None:
            self.events.append(getattr(record, "event_fields", {}))

    handler = Collect()
    logger = logging.getLogger(LOGGER_NAME)
    saved = list(logger.handlers)
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    yield handler
    for existing in list(logger.handlers):
        if existing not in saved:
            logger.removeHandler(existing)
            existing.close()


# ---------- 选源 ----------


def test_get_paper_source_openalex_when_explicit_or_no_key():
    explicit = get_paper_source(Settings(_env_file=None, data_source="openalex", openalex_mailto="a@b.c", s2_api_key="k"))
    assert isinstance(explicit, OpenAlexClient) and explicit.mailto == "a@b.c"

    no_key = get_paper_source(Settings(_env_file=None))
    assert isinstance(no_key, OpenAlexClient) and no_key.mailto is None


def test_get_paper_source_s2_primary_with_openalex_fallback_when_key_present():
    wrapped = get_paper_source(Settings(_env_file=None, s2_api_key="k-s2"))
    assert isinstance(wrapped, FallbackPaperSource)
    assert isinstance(wrapped._primary, S2Client) and isinstance(wrapped._fallback, OpenAlexClient)
    assert wrapped.primary_name == "s2" and wrapped.fallback_name == "openalex" and wrapped.active_name == "s2"

    forced = get_paper_source(Settings(_env_file=None, data_source="s2"))
    assert isinstance(forced, FallbackPaperSource)


def test_data_source_validation():
    assert KNOWN_DATA_SOURCES == {"s2", "openalex"}
    with pytest.raises(SettingsError, match="DATA_SOURCE=crossref"):
        Settings(_env_file=None, data_source="crossref").validate_for_run()
    Settings(_env_file=None, data_source="openalex", llm_provider="glm", glm_api_key="k", embedding_provider="local").validate_for_run()


def test_paper_source_protocol_is_structural():
    assert isinstance(FlakySource(0), PaperSource)
    assert isinstance(S2Client(), PaperSource) and isinstance(OpenAlexClient(), PaperSource)


# ---------- 会话级 fallback ----------


def test_fallback_switches_for_the_rest_of_session(memory_handler):
    primary, fallback = FlakySource(fail_times=1), FlakySource(fail_times=0)
    source = FallbackPaperSource(primary, fallback, primary_name="s2", fallback_name="openalex")

    assert source.search("q") is PAPERS and source.switched is True and source.active_name == "openalex"
    assert source.search("q") is PAPERS  # 已切换：直接走备份源，不再碰主源
    assert source.references(["W1"]) == {}
    assert primary.search_calls == 1 and fallback.search_calls == 2 and fallback.reference_calls == 1

    (event,) = [e for e in memory_handler.events if e.get("event") == "source_fallback"]
    assert event["from"] == "s2" and event["to"] == "openalex" and "429" in event["error"]

    source.close()
    assert primary.closed and fallback.closed


def test_fallback_stays_on_primary_when_healthy():
    primary, fallback = FlakySource(fail_times=0), FlakySource(fail_times=0)
    source = FallbackPaperSource(primary, fallback, primary_name="s2", fallback_name="openalex")
    source.search("q")
    source.references(["p00"])
    assert source.switched is False and fallback.search_calls == 0 and fallback.reference_calls == 0


def test_fallback_only_reacts_to_source_errors():
    primary = FlakySource(fail_times=1, exc=RuntimeError("bug in parser"))
    source = FallbackPaperSource(primary, FlakySource(0), primary_name="s2", fallback_name="openalex")
    with pytest.raises(RuntimeError):
        source.search("q")
    assert source.switched is False


def test_retrieval_node_warns_when_switched_to_backup():
    repo = InMemoryRepository()
    repo.create_session("s1", UserInput(research_idea="x", field="NLP"))
    source = FallbackPaperSource(FlakySource(fail_times=1), FlakySource(0), primary_name="s2", fallback_name="openalex")

    result = build_retrieval_node(source, FakeEmbedder(), repo)(
        {"session_id": "s1", "intent_card": CARD, "warnings": [], "llm_calls": []}
    )

    assert len(result["retrieved_paper_ids"]) == 12
    assert result["warnings"] == ["s2 不可用，已切换到 openalex 备份源"]


def test_retrieval_node_no_warning_on_healthy_source():
    repo = InMemoryRepository()
    repo.create_session("s1", UserInput(research_idea="x", field="NLP"))
    result = build_retrieval_node(FlakySource(0), FakeEmbedder(), repo)(
        {"session_id": "s1", "intent_card": CARD, "warnings": [], "llm_calls": []}
    )
    assert result["warnings"] == []
