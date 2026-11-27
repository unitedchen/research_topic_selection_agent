"""引用提取与验证（spec §4.6）：LLM 输出中每个 ``[paper_id]`` 是否在本次会话检索集内，由程序而非 LLM 判定。

纯函数、无 IO（仅 ``verify`` 日志事件），供 path_gen / compare / report 节点与评估脚本共用。
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from topic_agent.logging_setup import log_event
from topic_agent.schemas import EvidenceItem, Paper

CITATION_RE = re.compile(r"\[([A-Za-z0-9]+)\]")
QUOTE_MAX_CHARS = 280

__all__ = [
    "CITATION_RE",
    "QUOTE_MAX_CHARS",
    "VerificationResult",
    "build_evidence",
    "check_citations",
    "extract_citations",
]


def _dedupe(items: list[str]) -> list[str]:
    return list(dict.fromkeys(items))


def extract_citations(text: str) -> list[str]:
    """按出现顺序返回去重后的 ``[paper_id]``；无引用时为空列表。"""
    return _dedupe(CITATION_RE.findall(text))


@dataclass
class VerificationResult:
    valid: list[str]
    invalid: list[str]
    rate: float


def check_citations(ids: list[str], valid_ids: set[str]) -> VerificationResult:
    """把 ids 去重（保序）后按是否属于 valid_ids 分流；rate = valid / 总数，总数为 0 时为 1.0。"""
    unique = _dedupe(ids)
    valid = [paper_id for paper_id in unique if paper_id in valid_ids]
    invalid = [paper_id for paper_id in unique if paper_id not in valid_ids]
    total = len(valid) + len(invalid)
    return VerificationResult(valid=valid, invalid=invalid, rate=len(valid) / total if total else 1.0)


def build_evidence(
    stage: str,
    claims: list[str],
    valid_ids: set[str],
    papers: dict[str, Paper],
    confidence: float | None = None,
) -> list[EvidenceItem]:
    """每个 (claim, paper_id) 对生成一行 EvidenceItem，按 claims 顺序、claim 内按出现顺序排列。

    verification_status 只看 valid_ids；quote / source_tier 只看 papers（id 不在 papers 中则为 None）。
    不含引用的 claim 不产生行；结束时记录一条 ``verify`` 事件。
    """
    rows: list[EvidenceItem] = []
    invalid_ids: list[str] = []
    for claim in claims:
        for paper_id in extract_citations(claim):
            paper = papers.get(paper_id)
            verified = paper_id in valid_ids
            if not verified:
                invalid_ids.append(paper_id)
            rows.append(
                EvidenceItem(
                    stage=stage,
                    claim=claim,
                    paper_id=paper_id,
                    verification_status="verified" if verified else "unverified",
                    quote=paper.abstract[:QUOTE_MAX_CHARS] if paper else None,
                    source_tier=paper.source_tier if paper else None,
                    confidence=confidence,
                )
            )
    n_valid = sum(row.verification_status == "verified" for row in rows)
    log_event(
        "verify",
        stage=stage,
        n_citations=len(rows),
        n_valid=n_valid,
        n_invalid=len(rows) - n_valid,
        invalid_ids=_dedupe(invalid_ids),
    )
    return rows
