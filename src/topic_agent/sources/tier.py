"""来源分级（spec §4.5 Stage 2 的简化规则），S2 / OpenAlex 共用：有 arXiv → D；有 DOI 且无 arXiv → B；其余 C。"""

from __future__ import annotations


def compute_source_tier(doi: str | None, arxiv_id: str | None) -> str:
    if arxiv_id:
        return "D"
    if doi:
        return "B"
    return "C"
