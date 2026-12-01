"""OpenAlex 客户端（DESIGN.md §8.1 的 S2 备份源）：与 ``S2Client`` 同接口，按会话注入 retrieval 节点。

OpenAlex（OurResearch，CC0 开放数据）无需 key；带 ``mailto`` 进礼貌池（约 10 req/s），否则走公共池。
与 S2 的差异：没有 TLDR；摘要是倒排索引要重组，且覆盖低于 S2（服务端用 ``has_abstract:true`` 过滤）；
检索是通用相关性，略粗于 S2。ID 形如 ``W3000100278``，``[paper_id]`` 正则天然兼容。
"""

from __future__ import annotations

import random
import time
from collections.abc import Callable
from typing import Any

import httpx
from pydantic import ValidationError

from topic_agent.logging_setup import log_event
from topic_agent.schemas import Paper
from topic_agent.sources.errors import SourceError
from topic_agent.sources.tier import compute_source_tier

__all__ = ["BATCH_SIZE", "OPENALEX_BASE_URL", "PAGE_SIZE", "OpenAlexClient", "OpenAlexError"]

OPENALEX_BASE_URL = "https://api.openalex.org"
PAGE_SIZE = 200  # per-page 上限 200，更大 limit 用 cursor 翻页
BATCH_SIZE = 50  # OR 过滤（openalex_id:W1|W2|…）最多 50 个值
_SELECT = "id,title,abstract_inverted_index,authorships,publication_year,primary_location,doi,ids,cited_by_count,type"
_WORKS = "/works"
_ID_PREFIX = "https://openalex.org/"
_DOI_PREFIX = "https://doi.org/"
_ARXIV_PREFIX = "https://arxiv.org/abs/"
_INITIAL_BACKOFF_S = 1.0
_MAX_BACKOFF_S = 8.0


class OpenAlexError(SourceError):
    """OpenAlex 请求失败：重试耗尽，或收到不可重试的响应。"""


def reconstruct_abstract(inverted_index: dict[str, list[int]] | None) -> str:
    """把 {词: [位置…]} 倒排索引还原成按位置顺序的摘要文本。"""
    if not inverted_index:
        return ""
    positions: list[tuple[int, str]] = []
    for word, offsets in inverted_index.items():
        for offset in offsets:
            positions.append((int(offset), str(word)))
    positions.sort()
    return " ".join(word for _, word in positions)


def _strip_prefix(value: str | None, prefix: str) -> str | None:
    if not value:
        return None
    return value[len(prefix) :] if value.startswith(prefix) else value


def parse_work(work: dict[str, Any]) -> Paper | None:
    """把一条 OpenAlex work 解析为 Paper；id / title 缺失、无摘要或字段类型非法时返回 None（调用方跳过）。"""
    paper_id = _strip_prefix(work.get("id"), _ID_PREFIX)
    title = work.get("title")
    if not paper_id or not title:
        return None
    abstract = reconstruct_abstract(work.get("abstract_inverted_index"))
    if not abstract.strip():
        return None
    ids = work.get("ids") or {}
    doi = _strip_prefix(ids.get("doi") or work.get("doi"), _DOI_PREFIX)
    arxiv_id = _strip_prefix(ids.get("arxiv"), _ARXIV_PREFIX)
    primary_location = work.get("primary_location") or {}
    source = primary_location.get("source") or {}
    try:
        return Paper(
            paper_id=paper_id,
            title=title,
            abstract=abstract,
            authors=[
                name
                for name in (
                    (item.get("author") or {}).get("display_name") or item.get("raw_author_name")
                    for item in (work.get("authorships") or [])
                    if isinstance(item, dict)
                )
                if name
            ],
            venue=source.get("display_name"),
            year=work.get("publication_year"),
            doi=doi,
            arxiv_id=arxiv_id,
            citations=work.get("cited_by_count") or 0,
            tldr=None,
            source_tier=compute_source_tier(doi, arxiv_id),
        )
    except ValidationError:
        return None


class OpenAlexClient:
    """OpenAlex Works API 客户端：限速、退避重试、结构化日志；``clock`` / ``sleep`` 可注入便于测试。"""

    def __init__(
        self,
        mailto: str | None = None,
        transport: httpx.BaseTransport | None = None,
        min_interval: float | None = None,
        max_retries: int = 3,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
        rng: Callable[[], float] = random.random,
    ) -> None:
        self._client = httpx.Client(base_url=OPENALEX_BASE_URL, transport=transport, timeout=30.0)
        self.mailto = mailto or None
        # 礼貌池约 10 req/s；公共池保守按 1 req/s
        self.min_interval = min_interval if min_interval is not None else (0.1 if mailto else 1.0)
        self.max_retries = max_retries
        self._clock = clock
        self._sleep = sleep
        self._rng = rng
        self._last_request_at: float | None = None

    def search(self, query: str, limit: int = 150) -> list[Paper]:
        """关键词相关性检索，按 cursor 翻页直到凑够 limit；服务端只返回有摘要的作品。"""
        papers: list[Paper] = []
        seen: set[str] = set()
        cursor = "*"
        while len(papers) < limit and cursor:
            body = self._get(
                _WORKS,
                {
                    "search": query,
                    "filter": "has_abstract:true",
                    "select": _SELECT,
                    "per-page": min(PAGE_SIZE, limit - len(papers)),
                    "cursor": cursor,
                },
                query=query,
                count_results=lambda b: len((b or {}).get("results") or []),
            )
            results = (body or {}).get("results") or []
            if not results:
                break
            for work in results:
                paper = parse_work(work)
                if paper is None or paper.paper_id in seen:
                    continue
                seen.add(paper.paper_id)
                papers.append(paper)
            cursor = (body or {}).get("meta", {}).get("next_cursor")
        return papers[:limit]

    def references(self, paper_ids: list[str]) -> dict[str, list[str]]:
        """批量取每篇作品的参考文献（OpenAlex ID，去前缀）；找不到的 id 不出现在返回值中。"""
        unique_ids = list(dict.fromkeys(paper_ids))
        result: dict[str, list[str]] = {}
        for start in range(0, len(unique_ids), BATCH_SIZE):
            chunk = unique_ids[start : start + BATCH_SIZE]
            body = self._get(
                _WORKS,
                {"filter": "openalex_id:" + "|".join(chunk), "select": "id,referenced_works", "per-page": BATCH_SIZE},
                count_results=lambda b: len((b or {}).get("results") or []),
            )
            for work in (body or {}).get("results") or []:
                paper_id = _strip_prefix(work.get("id"), _ID_PREFIX)
                if paper_id in chunk:
                    refs = [_strip_prefix(ref, _ID_PREFIX) for ref in (work.get("referenced_works") or [])]
                    result[paper_id] = [ref for ref in dict.fromkeys(refs) if ref]
        return result

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> OpenAlexClient:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def _throttle(self) -> float:
        if self._last_request_at is None:
            return 0.0
        wait = self.min_interval - (self._clock() - self._last_request_at)
        if wait > 0:
            self._sleep(wait)
            return wait
        return 0.0

    def _get(
        self,
        path: str,
        params: dict[str, Any],
        *,
        query: str | None = None,
        count_results: Callable[[Any], int] = lambda body: 0,
    ) -> Any:
        """GET 并重试（429 / 5xx / 网络错误，指数退避带抖动）；成功返回 JSON，每次尝试记一条 openalex_call 日志。"""
        if self.mailto:
            params = {**params, "mailto": self.mailto}
        backoff = _INITIAL_BACKOFF_S
        attempt = 0
        while True:
            wait_s = self._throttle()
            started = self._clock()
            self._last_request_at = started
            error = ""
            retry_after = None
            error_text = ""
            try:
                response = self._client.get(path, params=params)
            except httpx.TransportError as exc:
                status = 0
                error = type(exc).__name__
            else:
                status = response.status_code
                if status == 200:
                    body = response.json()
                    self._log(path, started, wait_s, query=query, n_results=count_results(body), status=status, attempt=attempt + 1)
                    return body
                retry_after = _parse_retry_after(response)
                error = f"HTTP {status}"
                error_text = response.text[:200]

            retryable = status == 0 or status == 429 or status >= 500
            retry, delay, backoff = self._retry_plan(status, attempt, backoff, retry_after) if retryable else (False, 0.0, backoff)
            self._log(
                path, started, wait_s, query=query, status=status, attempt=attempt + 1, error=error,
                **({"next_retry_in_s": round(delay, 2)} if retry else {}),
            )
            if retry:
                self._sleep(delay)
                attempt += 1
                continue
            if status == 0:
                raise OpenAlexError(f"OpenAlex {path} 网络错误，已重试 {attempt} 次")
            if retryable:
                raise OpenAlexError(f"OpenAlex {path} 返回 {status}，已重试 {attempt} 次")
            raise OpenAlexError(f"OpenAlex {path} 返回 {status}：{error_text}")

    def _retry_plan(self, status: int, attempt: int, backoff: float, retry_after: float | None) -> tuple[bool, float, float]:
        if attempt >= self.max_retries:
            return False, 0.0, backoff
        delay = min(retry_after, 30.0) if retry_after is not None else backoff * (1.0 + self._rng())
        return True, delay, min(backoff * 2, _MAX_BACKOFF_S)

    def _log(self, path: str, started: float, wait_s: float, **fields: Any) -> None:
        log_event(
            "openalex_call",
            endpoint=path,
            latency_ms=int((self._clock() - started) * 1000),
            rate_limit_wait_s=float(wait_s),
            **fields,
        )


def _parse_retry_after(response: httpx.Response) -> float | None:
    raw = response.headers.get("Retry-After")
    try:
        return float(raw) if raw is not None else None
    except ValueError:
        return None
