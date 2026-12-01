"""s2 单元测试：全部请求经 httpx.MockTransport 注入假响应，时钟与 sleep 用假函数，不访问网络、不真的等待。"""

from __future__ import annotations

import contextlib
import json
import logging

import httpx
import pytest

from topic_agent.schemas import Paper
from topic_agent.sources.s2 import (
    BATCH_SIZE,
    SEARCH_FIELDS,
    SEARCH_PAGE_SIZE,
    S2Client,
    S2Error,
    compute_source_tier,
)

SEARCH_ENDPOINT = "/paper/search"
BATCH_ENDPOINT = "/paper/batch"
SEARCH_PATH = "/graph/v1" + SEARCH_ENDPOINT
BATCH_PATH = "/graph/v1" + BATCH_ENDPOINT


class FakeClock:
    """可注入的 clock / sleep：sleep 推进虚拟时间并记录每次等待秒数。"""

    def __init__(self) -> None:
        self.now = 0.0
        self.sleeps: list[float] = []

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


@pytest.fixture(autouse=True)
def mock_clock() -> FakeClock:
    return FakeClock()


class Recorder:
    """包一层 MockTransport handler，记录收到的每个 request。"""

    def __init__(self, responder) -> None:
        self.requests: list[httpx.Request] = []
        self._responder = responder

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        return self._responder(request)


@contextlib.contextmanager
def make_client(responder, mock_clock: FakeClock, **kwargs):
    """构造挂了 MockTransport 的 S2Client，同时 yield 记录器；退出时关闭客户端。"""
    recorder = Recorder(responder)
    transport = httpx.MockTransport(recorder)
    client = S2Client(transport=transport, clock=mock_clock, sleep=mock_clock.sleep, **kwargs)
    try:
        yield client, recorder
    finally:
        client.close()


def s2_row(paper_id, title, **overrides) -> dict:
    row = {
        "paperId": paper_id,
        "title": title,
        "abstract": None,
        "authors": [],
        "year": None,
        "venue": None,
        "citationCount": None,
        "externalIds": None,
        "tldr": None,
    }
    row.update(overrides)
    return row


def paged_search(rows: list[dict]):
    """模拟 S2 分页语义：按 offset / limit 切片返回。"""

    def responder(request: httpx.Request) -> httpx.Response:
        offset = int(request.url.params["offset"])
        limit = int(request.url.params["limit"])
        return httpx.Response(
            200, json={"total": len(rows), "offset": offset, "data": rows[offset : offset + limit]}
        )

    return responder


class MemoryHandler(logging.Handler):
    """把 LogRecord 原样存进 list，供测试直接读 record.event_fields。"""

    def __init__(self) -> None:
        super().__init__()
        self.records: list[logging.LogRecord] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(record)


@pytest.fixture
def memory_handler():
    logger = logging.getLogger("topic_agent")
    handler = MemoryHandler()
    saved_level = logger.level
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    yield handler
    logger.removeHandler(handler)
    handler.close()
    logger.setLevel(saved_level)


def s2_events(handler: MemoryHandler) -> list[dict]:
    return [
        r.event_fields
        for r in handler.records
        if getattr(r, "event_fields", None) and r.event_fields["event"] == "s2_call"
    ]


def test_compute_source_tier_rules():
    assert compute_source_tier("10.1038/aaa", None) == "B"
    assert compute_source_tier(None, "2201.00001") == "D"
    assert compute_source_tier("10.48550/bbb", "2201.00002") == "D"
    assert compute_source_tier(None, None) == "C"


def test_search_parses_fields_and_tier(mock_clock):
    rows = [
        s2_row(
            "aaa1",
            "Journal Paper",
            abstract="正式发表的摘要",
            authors=[{"authorId": "1", "name": "Alice"}, {"name": "Bob"}, {"authorId": "3"}],
            venue="Nature",
            year=2021,
            citationCount=42,
            externalIds={"DOI": "10.1038/aaa"},
            tldr={"model": "tldr-v1", "text": "TLDR of A"},
        ),
        s2_row(
            "bbb2",
            "Preprint",
            authors=[{"name": "Carol"}],
            year=2022,
            citationCount=3,
            externalIds={"DOI": "10.48550/bbb", "ArXiv": "2201.00002"},
        ),
        s2_row("ccc3", "Workshop Note", citationCount=None, externalIds=None),
    ]
    with make_client(paged_search(rows), mock_clock) as (client, recorder):
        papers = client.search("retrieval augmented generation", limit=3)

    assert [p.paper_id for p in papers] == ["aaa1", "bbb2", "ccc3"]
    assert [p.source_tier for p in papers] == ["B", "D", "C"]
    a, b, c = papers
    assert a.abstract == "正式发表的摘要"
    assert a.authors == ["Alice", "Bob"]
    assert a.venue == "Nature" and a.year == 2021 and a.citations == 42
    assert a.doi == "10.1038/aaa" and a.arxiv_id is None and a.tldr == "TLDR of A"
    assert b.doi == "10.48550/bbb" and b.arxiv_id == "2201.00002" and b.citations == 3
    assert c.abstract == "" and c.authors == [] and c.venue is None and c.year is None
    assert c.doi is None and c.arxiv_id is None and c.citations == 0 and c.tldr is None

    request = recorder.requests[0]
    assert request.method == "GET" and request.url.path == SEARCH_PATH
    assert str(request.url).startswith("https://api.semanticscholar.org/graph/v1/")
    assert request.url.params["query"] == "retrieval augmented generation"
    assert request.url.params["fields"] == SEARCH_FIELDS
    assert request.url.params["limit"] == "3" and request.url.params["offset"] == "0"


def test_search_skips_rows_missing_title(mock_clock):
    rows = [
        s2_row("aaa1", "Kept"),
        {"title": "No paperId"},
        s2_row("bbb2", None),
        s2_row("ccc3", "Also kept"),
    ]
    with make_client(paged_search(rows), mock_clock) as (client, _):
        papers = client.search("q", limit=10)

    assert [p.paper_id for p in papers] == ["aaa1", "ccc3"]


def test_search_paginates_over_100(mock_clock):
    rows = [s2_row(f"p{i:03d}", f"Paper {i}") for i in range(150)]
    with make_client(paged_search(rows), mock_clock) as (client, recorder):
        papers = client.search("q", limit=150)

    assert len(papers) == 150
    assert [p.paper_id for p in papers] == [f"p{i:03d}" for i in range(150)]
    assert len(recorder.requests) == 2
    offsets = [int(r.url.params["offset"]) for r in recorder.requests]
    limits = [int(r.url.params["limit"]) for r in recorder.requests]
    assert offsets == [0, 100]
    assert limits == [SEARCH_PAGE_SIZE, 150 - SEARCH_PAGE_SIZE]


def test_search_null_metadata_fields(mock_clock):
    rows = [
        s2_row("aaa1", "All null"),
        s2_row("bbb2", "Tldr without text", externalIds={}, tldr={"model": "tldr-v1", "text": None}, citationCount=0),
    ]
    with make_client(paged_search(rows), mock_clock) as (client, _):
        papers = client.search("q")

    assert papers == [
        Paper(paper_id="aaa1", title="All null", abstract="", source_tier="C"),
        Paper(paper_id="bbb2", title="Tldr without text", abstract="", citations=0, source_tier="C"),
    ]


def test_references_batch_filters_null(mock_clock):
    ids = [f"id{i:04d}" for i in range(BATCH_SIZE + 100)]
    batches: list[list[str]] = []

    def responder(request: httpx.Request) -> httpx.Response:
        assert request.method == "POST" and request.url.path == BATCH_PATH
        assert request.url.params["fields"] == "references.paperId"
        body = json.loads(request.content)
        assert set(body) == {"ids"}
        batches.append(body["ids"])
        items = [
            {"paperId": pid, "references": [{"paperId": "ref_a", "title": "x"}, {"paperId": None}, {"paperId": "ref_b"}]}
            for pid in body["ids"]
        ]
        items[0] = None  # S2 对找不到的 id 返回 null
        return httpx.Response(200, json=items)

    with make_client(responder, mock_clock) as (client, _):
        refs = client.references(ids)

    assert [len(b) for b in batches] == [BATCH_SIZE, 100]
    assert batches[0] == ids[:BATCH_SIZE] and batches[1] == ids[BATCH_SIZE:]
    assert len(refs) == len(ids) - 2
    assert ids[0] not in refs and ids[BATCH_SIZE] not in refs
    assert refs[ids[1]] == ["ref_a", "ref_b"]
    assert refs[ids[BATCH_SIZE + 1]] == ["ref_a", "ref_b"]
    assert refs[ids[-1]] == ["ref_a", "ref_b"]


def test_references_dedupes_ids_and_handles_empty_input(mock_clock):
    ids = [f"id{i:04d}" for i in range(BATCH_SIZE + 1)]
    batches: list[list[str]] = []

    def responder(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        batches.append(body["ids"])
        return httpx.Response(
            200, json=[{"paperId": pid, "references": [{"paperId": "ref_a"}]} for pid in body["ids"]]
        )

    with make_client(responder, mock_clock) as (client, recorder):
        assert client.references([]) == {}
        assert recorder.requests == []

        refs = client.references(ids + ["id0000"])

    assert [len(b) for b in batches] == [BATCH_SIZE, 1]
    assert len(refs) == len(ids)
    assert refs["id0000"] == ["ref_a"]


def test_rate_limit_spacing(mock_clock):
    rows = [s2_row(f"p{i:03d}", f"Paper {i}") for i in range(150)]
    request_times: list[float] = []

    def responder(request: httpx.Request) -> httpx.Response:
        request_times.append(mock_clock.now)
        return paged_search(rows)(request)

    with make_client(responder, mock_clock, min_interval=0.5) as (client, _):
        client.search("q", limit=150)

    assert len(request_times) == 2
    assert request_times[1] - request_times[0] >= 0.5
    assert len(mock_clock.sleeps) == 1 and mock_clock.sleeps[0] >= 0.5


@pytest.mark.parametrize("failure", ["429", "503", "transport"])
def test_retry_on_429_then_success(mock_clock, failure):
    outcomes = iter([failure, "ok"])

    def responder(request: httpx.Request) -> httpx.Response:
        outcome = next(outcomes)
        if outcome == "transport":
            raise httpx.ConnectError("connection refused", request=request)
        if outcome == "ok":
            return httpx.Response(200, json={"total": 1, "offset": 0, "data": [s2_row("aaa1", "Recovered")]})
        return httpx.Response(int(outcome), json={"message": "try again"})

    with make_client(responder, mock_clock) as (client, recorder):
        papers = client.search("q", limit=1)

    assert [p.paper_id for p in papers] == ["aaa1"]
    assert len(recorder.requests) == 2
    assert len(mock_clock.sleeps) == 1 and mock_clock.sleeps[0] >= 1.0


@pytest.mark.parametrize("failure", ["500", "transport"])
def test_retry_exhausted_raises_s2error(mock_clock, memory_handler, failure):
    def responder(request: httpx.Request) -> httpx.Response:
        if failure == "transport":
            raise httpx.ConnectError("down", request=request)
        return httpx.Response(500, json={"message": "server error"})

    with make_client(responder, mock_clock, max_retries=2) as (client, recorder):
        with pytest.raises(S2Error) as exc_info:
            client.search("q", limit=1)

    assert len(recorder.requests) == 3
    assert len(mock_clock.sleeps) == 2
    assert mock_clock.sleeps == sorted(mock_clock.sleeps)
    message = str(exc_info.value)
    assert SEARCH_ENDPOINT in message
    if failure == "500":
        assert "500" in message

    events = s2_events(memory_handler)
    assert len(events) == 3
    assert all(ev["endpoint"] == SEARCH_ENDPOINT and ev["n_results"] == 0 for ev in events)
    if failure == "transport":
        assert all(ev["status"] == 0 and ev["error"] == "ConnectError" for ev in events)
    else:
        assert all(ev["status"] == 500 for ev in events)


def test_non_retryable_4xx_raises_immediately(mock_clock):
    with make_client(lambda req: httpx.Response(400, json={"error": "bad query"}), mock_clock) as (
        client,
        recorder,
    ):
        with pytest.raises(S2Error) as exc_info:
            client.search("q")

    assert len(recorder.requests) == 1
    assert mock_clock.sleeps == []
    assert "400" in str(exc_info.value) and SEARCH_ENDPOINT in str(exc_info.value)


def test_api_key_header_sent(mock_clock, memory_handler):
    with make_client(paged_search([]), mock_clock, api_key="secret-key") as (client, recorder):
        client.search("q")
    with make_client(paged_search([]), mock_clock) as (anon, anon_recorder):
        anon.search("q")

    assert recorder.requests[0].headers["x-api-key"] == "secret-key"
    assert "x-api-key" not in anon_recorder.requests[0].headers
    logged = json.dumps([r.event_fields for r in memory_handler.records], ensure_ascii=False, default=str)
    assert "secret-key" not in logged


def test_s2_call_event_logged(mock_clock, memory_handler):
    def responder(request: httpx.Request) -> httpx.Response:
        if request.url.path == SEARCH_PATH:
            return httpx.Response(200, json={"total": 1, "offset": 0, "data": [s2_row("aaa1", "Logged")]})
        return httpx.Response(200, json=[{"paperId": "aaa1", "references": [{"paperId": "r1"}]}, None])

    with make_client(responder, mock_clock) as (client, _):
        client.search("q", limit=1)
        client.references(["aaa1", "missing"])

    search_ev, batch_ev = s2_events(memory_handler)
    assert search_ev["endpoint"] == SEARCH_ENDPOINT
    assert search_ev["query"] == "q"
    assert search_ev["n_results"] == 1
    assert isinstance(search_ev["latency_ms"], int)
    assert search_ev["rate_limit_wait_s"] == 0.0
    assert search_ev["status"] == 200

    assert batch_ev["endpoint"] == BATCH_ENDPOINT
    assert "query" not in batch_ev
    assert batch_ev["n_results"] == 1
    assert isinstance(batch_ev["latency_ms"], int)
    assert batch_ev["rate_limit_wait_s"] == 1.0
    assert batch_ev["status"] == 200


# ---------- 匿名共享池的耐心重试（2026-11-30 实测无 key 单次成功率约 40%） ----------


def _always(status: int, headers: dict | None = None):
    return lambda request: httpx.Response(status, headers=headers or {}, json={"message": "try again"})


def test_429_is_retried_more_patiently_than_5xx(mock_clock):
    """rate_limit_retries 与 max_retries 是两个独立档位：429 给更多机会，5xx 不变。"""
    with make_client(_always(429), mock_clock, max_retries=2, rate_limit_retries=5, rng=lambda: 0.0) as (client, recorder):
        with pytest.raises(S2Error, match="429"):
            client.search("q", limit=1)
    assert len(recorder.requests) == 6 and len(mock_clock.sleeps) == 5

    mock_clock.sleeps.clear()
    with make_client(_always(503), mock_clock, max_retries=2, rate_limit_retries=5, rng=lambda: 0.0) as (client, recorder):
        with pytest.raises(S2Error, match="503"):
            client.search("q", limit=1)
    assert len(recorder.requests) == 3 and len(mock_clock.sleeps) == 2


def test_backoff_grows_with_jitter_and_caps(mock_clock):
    """等待 = 基数 × (1 + rng)；基数翻倍并封顶 max_backoff_s。rng 固定 0.5 时序列可精确断言。"""
    with make_client(_always(429), mock_clock, rate_limit_retries=5, max_backoff_s=3.0, rng=lambda: 0.5) as (client, _):
        with pytest.raises(S2Error):
            client.search("q", limit=1)
    # 基数 1, 2, 3(封顶), 3, 3 → 等待 1.5, 3.0, 4.5, 4.5, 4.5
    assert mock_clock.sleeps == pytest.approx([1.5, 3.0, 4.5, 4.5, 4.5])


def test_retry_after_header_is_honored(mock_clock):
    """服务端给了 Retry-After 就照做（不加抖动），不受 rng 影响。"""
    with make_client(_always(429, {"Retry-After": "3"}), mock_clock, rate_limit_retries=2, rng=lambda: 0.99) as (client, _):
        with pytest.raises(S2Error):
            client.search("q", limit=1)
    assert mock_clock.sleeps == [3.0, 3.0]


def test_429_without_key_error_mentions_shared_pool(mock_clock):
    with make_client(_always(429), mock_clock, rate_limit_retries=1, rng=lambda: 0.0) as (client, _):
        with pytest.raises(S2Error) as exc_info:
            client.search("q", limit=1)
    assert "未配置 S2_API_KEY" in str(exc_info.value) and "共享限流池" in str(exc_info.value)

    # 有 key 时 429 只是偶发，不要误导用户去申请
    with make_client(_always(429), mock_clock, api_key="k", rate_limit_retries=1, rng=lambda: 0.0) as (client, _):
        with pytest.raises(S2Error) as exc_info:
            client.search("q", limit=1)
    assert "S2_API_KEY" not in str(exc_info.value)


def test_s2_call_log_records_attempt_and_next_retry(mock_clock, memory_handler):
    outcomes = iter([429, 200])

    def responder(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"total": 1, "offset": 0, "data": [s2_row("aaa1", "Ok")]}) if next(outcomes) == 200 else httpx.Response(429, json={})

    with make_client(responder, mock_clock, rng=lambda: 0.0) as (client, _):
        client.search("q", limit=1)

    events = s2_events(memory_handler)
    assert [ev["attempt"] for ev in events] == [1, 2]
    assert events[0]["next_retry_in_s"] == 1.0 and "next_retry_in_s" not in events[1]
