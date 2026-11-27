"""报告渲染单元测试（spec §4.5 Stage 6 / DoD 5）：固定 TopicReport → Markdown，验证章节完整、unverified 可见标注、证据表行数、文件写出。"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from topic_agent.report import render_report, write_report
from topic_agent.schemas import (
    CandidatePath,
    ComparisonMatrix,
    Conflict,
    DeepAnalysis,
    EvidenceItem,
    IntentCard,
    LandscapeView,
    PathComparison,
    ScoredDimension,
    TopicCluster,
    TopicReport,
    UserInput,
)

SECTION_HEADINGS = (
    "## 意图卡",
    "## 方向全景",
    "## 候选路径对比",
    "## 选中路径深度分析",
    "## 证据表",
    "## 局限性说明",
)
UNVERIFIED_MARK = "⚠️ unverified"
EVIDENCE_COLUMNS = ("#", "stage", "paper_id", "验证状态", "claim 摘要", "quote 摘要")
WEIGHTS = {"novelty": 0.25, "feasibility": 0.30, "impact": 0.25, "risk": 0.20}


def _dim(score: float, reasoning: str) -> ScoredDimension:
    return ScoredDimension(score=score, reasoning=reasoning)


def _path(index: int, cite: str) -> CandidatePath:
    return CandidatePath(
        path_id=f"P{index}",
        title=f"路径 {index}：方法变体 {index}",
        research_question=f"变体 {index} 能否降低错误率？[{cite}]",
        approach=f"在公开基准上训练变体 {index} [{cite}]",
        novelty=_dim(3.0 + 0.5 * index, f"角度新颖 [{cite}]"),
        feasibility=_dim(4.0, f"4xA100 可跑 [bbb222]"),
    )


def _comparison(index: int, weighted: float) -> PathComparison:
    return PathComparison(
        path_id=f"P{index}",
        impact=_dim(4.0, "影响大"),
        risk=_dim(2.0, "风险低"),
        weighted_score=weighted,
        dimension_confidence={"novelty": 0.9, "feasibility": 0.8, "impact": 0.9, "risk": 0.8},
    )


@pytest.fixture(scope="module")
def sample_report() -> TopicReport:
    paths = [_path(1, "aaa111"), _path(2, "bbb222"), _path(3, "ccc333")]
    analyses = [
        DeepAnalysis(
            path_id="P1",
            recommended_approach="先复现基线，\n再搭建自检流程 | 逐步替换 [aaa111]",
            timeline_estimate="约 1 个学期 [bbb222]",
            potential_risks=["弱基线覆盖不足 [bbb222]", "算力不足"],
        ),
        DeepAnalysis(
            path_id="P2",
            recommended_approach="使用合成数据训练 [zzz999]",
            timeline_estimate="约 8 周",
            potential_risks=["合成数据分布偏移 [zzz999]"],
        ),
    ]
    evidence = [
        EvidenceItem(stage="path_gen", claim="角度新颖 [aaa111]", paper_id="aaa111", quote="Abstract of aaa111", source_tier="B", verification_status="verified"),
        EvidenceItem(stage="path_gen", claim="4xA100 可跑 [bbb222]", paper_id="bbb222", quote="Abstract of bbb222", source_tier="B", verification_status="verified"),
        EvidenceItem(stage="compare", claim="两条路径在评测集上矛盾 [aaa111]", paper_id="aaa111", quote="Abstract of aaa111", source_tier="B", verification_status="verified"),
        EvidenceItem(stage="report", claim="先复现基线，\n再搭建自检流程 | 逐步替换 [aaa111]", paper_id="aaa111", quote="Abstract of aaa111", source_tier="B", verification_status="verified"),
        EvidenceItem(stage="report", claim="使用合成数据训练 [zzz999]", paper_id="zzz999", quote=None, source_tier=None, verification_status="unverified"),
        EvidenceItem(stage="report", claim="合成数据分布偏移 [zzz999]", paper_id="zzz999", quote=None, source_tier=None, verification_status="unverified"),
    ]
    return TopicReport(
        session_id="s-report",
        user_input=UserInput(research_idea="做大模型幻觉检测，不想依赖标注", field="NLP", timeframe="1 semester", resource_constraints=["4xA100"]),
        intent_card=IntentCard(
            core_question="如何无标注地检测大模型幻觉？",
            key_concepts=["hallucination", "detection", "unsupervised"],
            search_query="LLM hallucination detection unsupervised",
            time_window=(2021, 2026),
            ambiguity_notes=["“幻觉”可能指事实性或忠实性"],
        ),
        landscape=LandscapeView(
            clusters=[
                TopicCluster(cluster_id=0, name="簇 A", description="自检与一致性方法", paper_ids=["aaa111", "bbb222"], representative_ids=["aaa111", "bbb222"]),
                TopicCluster(cluster_id=1, name="簇 B", description="合成数据方法", paper_ids=["ccc333"], representative_ids=["ccc333"]),
            ],
            landmarks=["aaa111", "ccc333"],
            timeline={2023: 5, 2021: 3},
            saturation_level="medium",
        ),
        matrix=ComparisonMatrix(
            paths=[_comparison(1, 4.10), _comparison(2, 3.60), _comparison(3, 3.10)],
            conflicts=[Conflict(path_a="P1", path_b="P2", description="评测集选择互相矛盾 [aaa111]")],
            weights=WEIGHTS,
        ),
        paths=paths,
        analyses=analyses,
        evidence=evidence,
        warnings=["文献覆盖不足"],
    )


def _section(markdown: str, heading: str) -> str:
    """取 ``heading`` 到下一个二级标题之间的文本。"""
    start = markdown.index(heading)
    rest = markdown[start + len(heading) :]
    end = rest.find("\n## ")
    return rest if end < 0 else rest[:end]


def _table_rows(section: str) -> list[list[str]]:
    """解析 Markdown 表体（跳过表头与分隔行）；``\\|`` 是单元格里转义的竖线。"""
    lines = [line for line in section.splitlines() if line.startswith("|")]
    return [[cell.strip() for cell in re.split(r"(?<!\\)\|", line)[1:-1]] for line in lines[2:]]


def test_render_contains_all_sections(sample_report: TopicReport):
    markdown = render_report(sample_report)

    positions = [markdown.index(heading) for heading in SECTION_HEADINGS]
    assert positions == sorted(positions)
    assert "核心问题" in _section(markdown, "## 意图卡")
    assert "簇 A" in _section(markdown, "## 方向全景")
    assert "饱和度" in _section(markdown, "## 方向全景")


def test_render_marks_unverified(sample_report: TopicReport):
    rows = _table_rows(_section(render_report(sample_report), "## 证据表"))

    by_status = {(row[2], row[3]) for row in rows}
    assert ("zzz999", UNVERIFIED_MARK) in by_status
    assert ("aaa111", "verified") in by_status
    marked = [row for row in rows if UNVERIFIED_MARK in row]
    assert {row[2] for row in marked} == {"zzz999"}
    for row in marked:
        paper_index, status_index = row.index(row[2]), row.index(UNVERIFIED_MARK)
        assert status_index == paper_index + 1


def test_render_evidence_table_rows(sample_report: TopicReport):
    section = _section(render_report(sample_report), "## 证据表")

    header = next(line for line in section.splitlines() if line.startswith("|"))
    assert tuple(cell.strip() for cell in header.strip("|").split("|")) == EVIDENCE_COLUMNS
    rows = _table_rows(section)
    assert len(rows) == len(sample_report.evidence)
    assert [(row[1], row[2]) for row in rows] == [(e.stage, e.paper_id) for e in sample_report.evidence]
    assert all(row[4] and "\n" not in row[4] for row in rows)
    assert rows[4][5] == "—"


def test_render_all_paths_in_matrix(sample_report: TopicReport):
    rows = _table_rows(_section(render_report(sample_report), "## 候选路径对比"))

    assert [row[1] for row in rows] == ["P1", "P2", "P3"]
    assert "已选中" in rows[0][-1] and "已选中" in rows[1][-1] and "已选中" not in rows[2][-1]
    assert rows[0][3] == "3.50" and rows[0][7] == "4.10"
    assert rows[2][2] == "路径 3：方法变体 3" and rows[2][3] == "4.50"


def test_render_matrix_tolerates_missing_candidate(sample_report: TopicReport):
    truncated = sample_report.model_copy(update={"paths": sample_report.paths[:1]})

    rows = _table_rows(_section(render_report(truncated), "## 候选路径对比"))

    assert rows[1][1] == "P2"
    assert rows[1][2] == "—" and rows[1][3] == "—" and rows[1][7] == "3.60"
    assert "已选中" in rows[1][-1]


def test_write_report_creates_file(tmp_path: Path, sample_report: TopicReport):
    path = write_report(sample_report, tmp_path)

    assert path == tmp_path / f"{sample_report.session_id}.md"
    assert path.exists()
    content = path.read_text(encoding="utf-8")
    assert content.strip()
    assert content == render_report(sample_report)
