"""文献数据源：``PaperSource`` 协议 + 按配置选择主源 / 备份源（DESIGN.md §8.1）。

retrieval 节点只依赖 ``PaperSource``，不感知具体是 S2 还是 OpenAlex。
S2 与 OpenAlex 的 paper_id 体系不同（40 位十六进制 vs ``W…``），引用验证与去重都要求同一会话内 ID 同源，
所以 fallback 的粒度是**会话**：主源 search 一旦失败，本会话后续 search / references 都走备份源。
"""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

from topic_agent.config import Settings
from topic_agent.logging_setup import log_event
from topic_agent.sources.errors import SourceError
from topic_agent.sources.openalex import OpenAlexClient
from topic_agent.sources.s2 import S2Client
from topic_agent.schemas import Paper

__all__ = [
    "FallbackPaperSource",
    "OpenAlexClient",
    "PaperSource",
    "S2Client",
    "SourceError",
    "get_paper_source",
]


@runtime_checkable
class PaperSource(Protocol):
    """文献数据源的最小接口：检索 + 批量取参考文献。"""

    def search(self, query: str, limit: int = 150) -> list[Paper]: ...

    def references(self, paper_ids: list[str]) -> dict[str, list[str]]: ...

    def close(self) -> None: ...


class FallbackPaperSource:
    """主源失败时整会话切到备份源；``switched`` 供 retrieval 节点写入 warning、报告向用户声明数据来源。"""

    def __init__(self, primary: Any, fallback: Any, *, primary_name: str, fallback_name: str) -> None:
        self._primary = primary
        self._fallback = fallback
        self.primary_name = primary_name
        self.fallback_name = fallback_name
        self._active = primary
        self.switched = False

    @property
    def active_name(self) -> str:
        return self.fallback_name if self.switched else self.primary_name

    def search(self, query: str, limit: int = 150) -> list[Paper]:
        if self.switched:
            return self._fallback.search(query, limit)
        try:
            return self._primary.search(query, limit)
        except SourceError as exc:
            log_event("source_fallback", **{"from": self.primary_name}, to=self.fallback_name, error=repr(exc))
            self._active = self._fallback
            self.switched = True
            return self._fallback.search(query, limit)

    def references(self, paper_ids: list[str]) -> dict[str, list[str]]:
        return self._active.references(paper_ids)

    def close(self) -> None:
        for client in (self._primary, self._fallback):
            closer = getattr(client, "close", None)
            if callable(closer):
                closer()


def get_paper_source(settings: Settings) -> Any:
    """按配置选源：

    - ``DATA_SOURCE=openalex``：只用 OpenAlex
    - ``DATA_SOURCE=s2`` 或留空且有 ``S2_API_KEY``：S2 主源 + OpenAlex 备份
    - 留空且无 ``S2_API_KEY``：直接用 OpenAlex——匿名 S2 走全局共享池，实测饱和时持续 429，
      每次会话先白等一轮重试再回退不划算
    """
    mailto = settings.openalex_mailto or None
    if settings.data_source == "openalex" or (not settings.data_source and not settings.s2_api_key):
        return OpenAlexClient(mailto=mailto)
    return FallbackPaperSource(
        S2Client(api_key=settings.s2_api_key or None),
        OpenAlexClient(mailto=mailto),
        primary_name="s2",
        fallback_name="openalex",
    )
