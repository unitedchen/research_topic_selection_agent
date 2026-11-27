"""Markdown 报告渲染（spec §4.5 Stage 6）：``TopicReport`` → Jinja2 → ``reports/<session_id>.md``。

证据表里 unverified 行带可见标记 ``⚠️ unverified``（DoD 5）；文本统一压成单行并转义竖线，保证 Markdown 表格不被撑破。
"""

from __future__ import annotations

import functools
from pathlib import Path

from jinja2 import Environment, PackageLoader

from topic_agent.schemas import TopicReport

LIMITATION_STATEMENTS = (
    "本报告仅基于文献摘要与元数据生成，未阅读全文；结论的可靠程度受摘要信息量限制。",
    "来源分级（source_tier）为 MVP 简化规则：有 DOI 且无 arXiv → B，有 arXiv → D，其余 C，不代表完整的 venue 评级。",
    "标注为 ⚠️ unverified 的引用不在本次检索到的文献集合内，属于模型编造或记忆偏差，不可作为依据。",
    "新颖度 / 可行性 / 影响 / 风险的评分由 LLM 给出，是主观判断而非客观度量，请结合领域知识自行权衡。",
)
SATURATION_LABELS = {"low": "低", "medium": "中", "high": "高"}
CELL_MAX_CHARS = 80
UNVERIFIED_MARK = "⚠️ unverified"


def _oneline(value: object, max_chars: int = CELL_MAX_CHARS) -> str:
    """压缩空白为单行、转义竖线，超过 ``max_chars`` 截断并加省略号。"""
    text = " ".join(str(value).split()).replace("|", "\\|")
    return text if len(text) <= max_chars else text[: max_chars - 1] + "…"


@functools.cache
def _environment() -> Environment:
    environment = Environment(loader=PackageLoader("topic_agent", "templates"), autoescape=False, trim_blocks=True, lstrip_blocks=True)
    environment.filters["oneline"] = _oneline
    return environment


def render_report(tr: TopicReport) -> str:
    """渲染完整 Markdown 报告，章节顺序：意图卡、方向全景、候选路径对比、选中路径深度分析、证据表、局限性说明。

    "已选中"以 ``analyses`` 的 path_id 为准；``paths`` 里有而未被分析的路径仍出现在对比表中，缺的字段显示 "—"。
    """
    statuses = [item.verification_status for item in tr.evidence]
    markdown = _environment().get_template("report.md.j2").render(
        report=tr,
        selected_ids=[analysis.path_id for analysis in tr.analyses],
        paths_by_id={path.path_id: path for path in tr.paths},
        n_verified=statuses.count("verified"),
        n_unverified=statuses.count("unverified"),
        limitations=LIMITATION_STATEMENTS,
        saturation_labels=SATURATION_LABELS,
        unverified_mark=UNVERIFIED_MARK,
        warnings=list(dict.fromkeys([*tr.landscape.warnings, *tr.warnings])),
    )
    return markdown.rstrip("\n") + "\n"


def write_report(tr: TopicReport, out_dir: Path = Path("reports")) -> Path:
    """写 ``out_dir/<session_id>.md``（目录不存在则创建），UTF-8 编码，返回文件路径。"""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{tr.session_id}.md"
    path.write_text(render_report(tr), encoding="utf-8")
    return path


__all__ = ["LIMITATION_STATEMENTS", "UNVERIFIED_MARK", "render_report", "write_report"]
