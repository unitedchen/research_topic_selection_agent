"""Semantic Scholar Academic Graph API 客户端（spec §4.5 Stage 2 检索、§4.10 ``s2_call`` 日志）。

只覆盖 MVP 用到的两个端点：``/paper/search``（关键词检索，分页）与 ``/paper/batch``（批量取 references）。
S2 元数据常见缺失（abstract / year / tldr / externalIds 为 null），解析时一律降级而不是抛错；
无 key 时 S2 限 1 req/s，故每次请求前强制与上次请求间隔 ``min_interval``。
429 / 5xx / 网络错误按指数退避重试，``max_retries`` 次重试（共 ``max_retries + 1`` 次请求）仍失败则抛 ``S2Error``。
"""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

import httpx
from pydantic import ValidationError

from topic_agent.logging_setup import log_event
from topic_agent.schemas import Paper

__all__ = [
    "BATCH_SIZE",
    "S2_BASE_URL",
    "SEARCH_FIELDS",
    "SEARCH_PAGE_SIZE",
    "S2Client",
    "S2Error",
    "compute_source_tier",
]

S2_BASE_URL = "https://api.semanticscholar.org/graph/v1"
SEARCH_FIELDS = "paperId,title,abstract,authors,year,venue,citationCount,externalIds,tldr"
SEARCH_PAGE_SIZE = 100  # S2 /paper/search 单次 limit 上限为 100，更大 limit 要分页
BATCH_SIZE = 500  # /paper/batch 单次最多 500 个 id

_SEARCH_ENDPOINT = "/paper/search"
_BATCH_ENDPOINT = "/paper/batch"
_BATCH_FIELDS = "references.paperId"
_INITIAL_BACKOFF_S = 1.0
_NO_RESPONSE_STATUS = 0  # 网络错误时没有 HTTP 状态码，日志里用 0 占位以保持字段一致


class S2Error(Exception):
    """S2 请求失败：重试耗尽，或收到不可重试的 4xx。"""


def compute_source_tier(doi: str | None, arxiv_id: str | None) -> str:
    """来源分级：有 arXiv → D；有 DOI 且无 arXiv → B；其余 C（spec §4.5）。"""
    if arxiv_id:
        return "D"
    if doi:
        return "B"
    return "C"


def _parse_paper(row: dict[str, Any]) -> Paper | None:
    """把一行 S2 记录解析为 Paper；paperId / title 缺失或字段类型非法时返回 None（调用方跳过）。"""
    paper_id = row.get("paperId")
    title = row.get("title")
    if not paper_id or not title:
        return None
    external_ids = row.get("externalIds") or {}
    doi = external_ids.get("DOI")
    arxiv_id = external_ids.get("ArXiv")
    tldr = row.get("tldr") or {}
    try:
        return Paper(
            paper_id=paper_id,
            title=title,
            abstract=row.get("abstract") or "",
            authors=[a["name"] for a in (row.get("authors") or []) if isinstance(a, dict) and a.get("name")],
            venue=row.get("venue"),
            year=row.get("year"),
            doi=doi,
            arxiv_id=arxiv_id,
            citations=row.get("citationCount") or 0,
            tldr=tldr.get("text") or None,
            source_tier=compute_source_tier(doi, arxiv_id),
        )
    except ValidationError:
        return None


def _count_search_results(body: Any) -> int:
    return len(body.get("data") or []) if isinstance(body, dict) else 0


def _count_batch_results(body: Any) -> int:
    return sum(1 for item in body if item is not None) if isinstance(body, list) else 0


class S2Client:
    """S2 Academic Graph 客户端：限速、退避重试、结构化日志；``clock`` / ``sleep`` 可注入便于测试。"""

    def __init__(
        self,
        api_key: str | None = None,
        transport: httpx.BaseTransport | None = None,
        min_interval: float = 1.0,
        max_retries: int = 3,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        headers = {"x-api-key": api_key} if api_key else None
        self._client = httpx.Client(base_url=S2_BASE_URL, transport=transport, timeout=30.0, headers=headers)
        self.min_interval = min_interval
        self.max_retries = max_retries
        self._clock = clock
        self._sleep = sleep
        self._last_request_at: float | None = None

    def search(self, query: str, limit: int = 150) -> list[Paper]:
        """关键词检索，按 offset 分页直到凑够 limit、data 为空或一页没有任何新文献。"""
        papers: list[Paper] = []
        seen: set[str] = set()
        offset = 0
        while len(papers) < limit:
            page_size = min(SEARCH_PAGE_SIZE, limit - len(papers))
            body = self._request(
                "GET",
                _SEARCH_ENDPOINT,
                params={"query": query, "limit": page_size, "offset": offset, "fields": SEARCH_FIELDS},
                query=query,
                count_results=_count_search_results,
            )
            rows = body.get("data") or []
            if not rows:
                break
            added = 0
            for row in rows:
                paper = _parse_paper(row)
                if paper is None or paper.paper_id in seen:
                    continue
                seen.add(paper.paper_id)
                papers.append(paper)
                added += 1
            offset += len(rows)
            if added == 0:
                break
        return papers[:limit]

    def references(self, paper_ids: list[str]) -> dict[str, list[str]]:
        """批量拉取每篇文献的参考文献 paperId；找不到的 id 不出现在返回值中。"""
        unique_ids = list(dict.fromkeys(paper_ids))
        result: dict[str, list[str]] = {}
        for start in range(0, len(unique_ids), BATCH_SIZE):
            chunk = unique_ids[start : start + BATCH_SIZE]
            body = self._request(
                "POST",
                _BATCH_ENDPOINT,
                params={"fields": _BATCH_FIELDS},
                json={"ids": chunk},
                count_results=_count_batch_results,
            )
            for paper_id, item in zip(chunk, body):
                if item is None:
                    continue
                refs = [ref["paperId"] for ref in (item.get("references") or []) if ref.get("paperId")]
                result[paper_id] = list(dict.fromkeys(refs))
        return result

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> S2Client:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def _throttle(self) -> float:
        """阻塞到与上次请求间隔 >= min_interval，返回实际等待秒数。"""
        if self._last_request_at is None:
            return 0.0
        wait = self.min_interval - (self._clock() - self._last_request_at)
        if wait > 0:
            self._sleep(wait)
            return wait
        return 0.0

    def _request(
        self,
        method: str,
        endpoint: str,
        *,
        params: dict[str, Any] | None,
        json: dict[str, Any] | None = None,
        query: str | None = None,
        count_results: Callable[[Any], int] = lambda body: 0,
    ) -> Any:
        """发一次请求（含重试）；成功返回解析后的 JSON，每次尝试都记一条 s2_call 日志。"""
        backoff = _INITIAL_BACKOFF_S
        for attempt in range(self.max_retries + 1):
            wait_s = self._throttle()
            started = self._clock()
            self._last_request_at = started
            try:
                response = self._client.request(method, endpoint, params=params, json=json)
            except httpx.TransportError as exc:
                self._log_call(endpoint, started, wait_s, query=query, status=_NO_RESPONSE_STATUS, error=type(exc).__name__)
                if attempt == self.max_retries:
                    raise S2Error(f"S2 {endpoint} 网络错误，已重试 {attempt} 次：{exc!r}") from exc
                self._sleep(backoff)
                backoff *= 2
                continue

            status = response.status_code
            try:
                body = response.json()
            except ValueError as exc:
                raise S2Error(f"S2 {endpoint} 返回 {status} 但响应不是合法 JSON") from exc
            n_results = count_results(body) if status == 200 else 0
            self._log_call(endpoint, started, wait_s, query=query, n_results=n_results, status=status)

            if status == 200:
                return body
            if status == 429 or status >= 500:
                if attempt == self.max_retries:
                    raise S2Error(f"S2 {endpoint} 返回 {status}，已重试 {attempt} 次")
                self._sleep(backoff)
                backoff *= 2
                continue
            raise S2Error(f"S2 {endpoint} 返回 {status}：{response.text[:200]}")

        raise AssertionError("unreachable")

    def _log_call(
        self,
        endpoint: str,
        started: float,
        wait_s: float,
        *,
        query: str | None,
        n_results: int = 0,
        **extra: Any,
    ) -> None:
        fields: dict[str, Any] = {
            "endpoint": endpoint,
            "n_results": n_results,
            "latency_ms": int((self._clock() - started) * 1000),
            "rate_limit_wait_s": float(wait_s),
            **extra,
        }
        if query is not None:
            fields["query"] = query
        log_event("s2_call", **fields)
