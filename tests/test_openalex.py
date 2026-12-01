"""OpenAlex 客户端测试：字段解析（倒排摘要 / ids.arxiv / venue / 引用）、cursor 分页、批量 OR 过滤、退避重试。"""

from __future__ import annotations

import contextlib
import logging

import httpx
import pytest

from topic_agent.logging_setup import LOGGER_NAME
from topic_agent.sources.errors import SourceError
from topic_agent.sources.openalex import (
    BATCH_SIZE,
    PAGE_SIZE,
    OpenAlexClient,
    OpenAlexError,
    parse_work,
    reconstruct_abstract,
)
from topic_agent.sources.s2 import S2Error


class FakeClock:
    def __init__(self) -> None:
        self.now = 0.0
        self.sleeps: list[float] = []

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


@pytest.fixture
def mock_clock() -> FakeClock:
    return FakeClock()


class Recorder:
    def __init__(self, responder) -> None:
        self.requests: list[httpx.Request] = []
        self._responder = responder

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        return self._responder(request)


@contextlib.contextmanager
def make_client(responder, mock_clock: FakeClock, **kwargs):
    recorder = Recorder(responder)
    client = OpenAlexClient(transport=httpx.MockTransport(recorder), clock=mock_clock, sleep=mock_clock.sleep, **kwargs)
    try:
        yield client, recorder
    finally:
        client.close()


def params_of(request: httpx.Request) -> dict[str, str]:
    return {key: value for key, value in request.url.params.items()}


def work(wid: str, **overrides) -> dict:
    base = {
        "id": f"https://openalex.org/{wid}",
        "title": f"Title {wid}",
        "abstract_inverted_index": {"We": [0], "study": [1], "hallucinations": [2]},
        "authorships": [
            {"author": {"display_name": "Alice"}, "raw_author_name": "Alice", "author_position": "first"},
            {"author": {"display_name": None}, "raw_author_name": "Bob", "author_position": "middle"},
            {"author": {"display_name": ""}, "author_position": "last"},
        ],
        "publication_year": 2024,
        "primary_location": {"source": {"display_name": "ACL"}, "landing_page_url": "https://doi.org/10.1/x"},
        "doi": "https://doi.org/10.18653/x",
        "ids": {
            "openalex": f"https://openalex.org/{wid}",
            "doi": "https://doi.org/10.18653/x",
            "arxiv": "https://arxiv.org/abs/2403.06448",
        },
        "cited_by_count": 295,
        "type": "conference-paper",
    }
    base.update(overrides)
    return base


def page(results: list[dict], next_cursor: str | None = None) -> httpx.Response:
    return httpx.Response(200, json={"results": results, "meta": {"count": len(results), "next_cursor": next_cursor}})


# ---------- 纯函数 ----------


def test_reconstruct_abstract_orders_by_position():
    assert reconstruct_abstract({"b": [1], "a": [0], "c": [2, 3]}) == "a b c c"
    assert reconstruct_abstract({}) == "" and reconstruct_abstract(None) == ""


def test_parse_work_maps_fields_and_tiers():
    paper = parse_work(work("W1"))
    assert paper.paper_id == "W1" and paper.title == "Title W1"
    assert paper.abstract == "We study hallucinations"
    assert paper.authors == ["Alice", "Bob"]  # 空显示名回落 raw_author_name，全空的剔除
    assert paper.year == 2024 and paper.venue == "ACL" and paper.citations == 295
    assert paper.doi == "10.18653/x" and paper.arxiv_id == "2403.06448" and paper.tldr is None
    assert paper.source_tier == "D"  # 有 arXiv → D，即使同时有 DOI（与 S2 规则一致）

    doi_only = work("W2")
    doi_only["ids"].pop("arxiv")
    assert parse_work(doi_only).source_tier == "B"

    bare = work("W3")
    bare["ids"] = {"openalex": "https://openalex.org/W3"}
    bare["doi"] = None
    assert parse_work(bare).source_tier == "C"

    # 无摘要 / 无标题 / 无 id 的行跳过，而不是崩
    assert parse_work(work("W4", abstract_inverted_index=None)) is None
    assert parse_work(work("W5", abstract_inverted_index={})) is None
    assert parse_work(work("W6", title=None)) is None
    assert parse_work({"title": "x", "abstract_inverted_index": {"a": [0]}}) is None


# ---------- search ----------


def test_search_sends_filters_and_parses_results(mock_clock):
    rows = [work("W1"), work("W2", abstract_inverted_index=None), work("W3", publication_year=1999)]
    with make_client(lambda request: page(rows), mock_clock, mailto="me@example.com") as (client, recorder):
        papers = client.search("hallucination detection", limit=2)

    assert [p.paper_id for p in papers] == ["W1", "W3"]  # 无摘要的被跳过
    (request,) = recorder.requests
    params = params_of(request)
    assert request.url.path == "/works"
    assert params["search"] == "hallucination detection"
    assert params["filter"] == "has_abstract:true"
    assert params["per-page"] == "2" and params["cursor"] == "*"
    assert params["mailto"] == "me@example.com"
    assert "abstract_inverted_index" in params["select"] and "referenced_works" not in params["select"]


def test_search_follows_cursor_until_limit(mock_clock):
    first = [work(f"W{i}") for i in range(3)]
    second = [work(f"W{i}") for i in range(3, 5)]
    responses = iter([page(first, "cursor-1"), page(second, None)])

    with make_client(lambda request: next(responses), mock_clock) as (client, recorder):
        papers = client.search("q", limit=5)

    assert [p.paper_id for p in papers] == ["W0", "W1", "W2", "W3", "W4"]
    assert [params_of(r)["cursor"] for r in recorder.requests] == ["*", "cursor-1"]


def test_search_caps_per_page_at_200(mock_clock):
    responses = iter([page([work(f"W{i}") for i in range(200)], "c2"), page([work("W200")], None)])
    with make_client(lambda request: next(responses), mock_clock) as (client, recorder):
        assert len(client.search("q", limit=150)) == 150  # 一页 150 条就够，不再翻页
    (request,) = recorder.requests
    assert params_of(request)["per-page"] == "150"


def test_search_dedupes_across_pages(mock_clock):
    responses = iter([page([work("W1")], "c2"), page([work("W1"), work("W2")], None)])
    with make_client(lambda request: next(responses), mock_clock) as (client, _):
        assert [p.paper_id for p in client.search("q", limit=3)] == ["W1", "W2"]


# ---------- references ----------


def test_references_batches_by_50_and_strips_prefix(mock_clock):
    ids = [f"W{i:03d}" for i in range(120)]
    seen_chunks: list[str] = []

    def responder(request: httpx.Request) -> httpx.Response:
        chunk = params_of(request)["filter"].split(":", 1)[1].split("|")
        seen_chunks.append(len(chunk))
        return page([{"id": f"https://openalex.org/{w}", "referenced_works": ["https://openalex.org/R1", "https://openalex.org/R1", "https://openalex.org/R2"]} for w in chunk])

    with make_client(responder, mock_clock) as (client, recorder):
        refs = client.references(ids)

    assert len(recorder.requests) == 3 and seen_chunks == [50, 50, 20]
    assert refs["W000"] == ["R1", "R2"] and len(refs) == 120
    assert params_of(recorder.requests[0])["select"] == "id,referenced_works"


def test_references_dedupes_input_and_skips_unknown(mock_clock):
    def responder(request: httpx.Request) -> httpx.Response:
        chunk = params_of(request)["filter"].split(":", 1)[1].split("|")
        return page([{"id": f"https://openalex.org/{chunk[0]}", "referenced_works": []}])

    with make_client(responder, mock_clock) as (client, recorder):
        refs = client.references(["W1", "W1", "W2"])

    assert refs == {"W1": []} and len(recorder.requests) == 1
    assert client.references([]) == {}


# ---------- 限速 / 重试 ----------


def test_mailto_selects_polite_pool_interval():
    assert OpenAlexClient(mailto="a@b.c").min_interval == 0.1
    assert OpenAlexClient().min_interval == 1.0
    assert OpenAlexClient(mailto="a@b.c", min_interval=0.5).min_interval == 0.5


def test_retry_on_429_then_success(mock_clock):
    outcomes = iter([429, 200])

    def responder(request: httpx.Request) -> httpx.Response:
        return page([work("W1")]) if next(outcomes) == 200 else httpx.Response(429, json={"error": "slow"})

    with make_client(responder, mock_clock, rng=lambda: 0.0) as (client, recorder):
        papers = client.search("q", limit=1)

    assert [p.paper_id for p in papers] == ["W1"]
    assert len(recorder.requests) == 2 and mock_clock.sleeps == [1.0]


def test_retry_after_header_is_honored(mock_clock):
    def responder(request: httpx.Request) -> httpx.Response:
        return httpx.Response(429, headers={"Retry-After": "2"}, json={})

    with make_client(responder, mock_clock, max_retries=2, rng=lambda: 0.9) as (client, _):
        with pytest.raises(OpenAlexError, match="429"):
            client.search("q", limit=1)
    assert mock_clock.sleeps == [2.0, 2.0]


def test_retry_exhausted_on_5xx_and_transport(mock_clock):
    with make_client(lambda request: httpx.Response(503, json={}), mock_clock, max_retries=1, rng=lambda: 0.0) as (client, recorder):
        with pytest.raises(OpenAlexError, match="503"):
            client.search("q", limit=1)
    assert len(recorder.requests) == 2 and mock_clock.sleeps == [1.0]

    def boom(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("down", request=request)

    with make_client(boom, mock_clock, max_retries=1) as (client, _):
        with pytest.raises(OpenAlexError, match="网络错误"):
            client.search("q", limit=1)


def test_non_retryable_4xx_raises_immediately(mock_clock):
    with make_client(lambda request: httpx.Response(400, json={"error": "bad"}), mock_clock) as (client, recorder):
        with pytest.raises(OpenAlexError, match="400"):
            client.search("q", limit=1)
    assert len(recorder.requests) == 1 and mock_clock.sleeps == []


def test_source_errors_share_base_class():
    assert issubclass(OpenAlexError, SourceError) and issubclass(S2Error, SourceError)


def test_openalex_call_event_logged(mock_clock):
    class Collect(logging.Handler):
        def __init__(self) -> None:
            super().__init__()
            self.events: list[dict] = []

        def emit(self, record: logging.LogRecord) -> None:
            self.events.append(getattr(record, "event_fields", {}))

    handler = Collect()
    logger = logging.getLogger(LOGGER_NAME)
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    try:
        with make_client(lambda request: page([work("W1")]), mock_clock) as (client, _):
            client.search("q", limit=1)
    finally:
        logger.removeHandler(handler)

    (event,) = [e for e in handler.events if e.get("event") == "openalex_call"]
    assert event["endpoint"] == "/works" and event["status"] == 200 and event["n_results"] == 1
    assert event["attempt"] == 1 and isinstance(event["latency_ms"], int)
    assert PAGE_SIZE == 200 and BATCH_SIZE == 50
