"""Stage 6 报告节点（spec §4.5 Stage 6）：对选中路径做 LLM 深度分析、验证引用、组装 TopicReport 并渲染 Markdown。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from topic_agent.graph.nodes import NodeFn
from topic_agent.llm import structured
from topic_agent.logging_setup import logged_node
from topic_agent.report import write_report
from topic_agent.repository import Repository
from topic_agent.schemas import CandidatePath, DeepAnalysis, Paper, TopicReport, UserInput
from topic_agent.verify import build_evidence, extract_citations

REPORT_SYSTEM_PROMPT = """你是科研选题助手，负责对用户选中的一条候选研究路径做深度分析，输出 DeepAnalysis。

字段要求：
- path_id：原样返回用户消息中给出的路径 id，不要改写、不要换成别的路径。
- recommended_approach：具体可执行的研究做法，说明步骤与依据；依据处用 [paper_id] 标注。
- timeline_estimate：结合用户的时间与资源约束给出周期估计（如"约 1 个学期（4-5 个月）"）。
- potential_risks：2-4 条潜在风险，每条一句话；能对应到文献的用 [paper_id] 标出。

引用规则：recommended_approach、timeline_estimate、potential_risks 三处合计至少出现一个 [paper_id]；只能使用用户消息"可引用的论文"里列出的 id，禁止编造或使用记忆中的其他文献。"""

ABSTRACT_CHARS = 300


def _select_paths(state: dict) -> list[CandidatePath]:
    """按 selected_path_ids 的顺序取候选路径；一个都没选中时退回加权分最高的那条。"""
    by_id = {path.path_id: path for path in state["paths"]}
    selected_ids = list(dict.fromkeys(state.get("selected_path_ids") or []))
    selected = [by_id[path_id] for path_id in selected_ids if path_id in by_id]
    if not selected and state["matrix"].paths:
        top = by_id.get(state["matrix"].paths[0].path_id)
        selected = [top] if top else []
    return selected


def _format_path(path: CandidatePath) -> str:
    return "\n".join(
        [
            f"路径 {path.path_id}：{path.title}",
            f"研究问题：{path.research_question}",
            f"研究做法：{path.approach}",
            f"新颖度：{path.novelty.score:g}/5，理由：{path.novelty.reasoning}",
            f"可行性：{path.feasibility.score:g}/5，理由：{path.feasibility.reasoning}",
        ]
    )


def _format_user_constraints(user_input: UserInput) -> str:
    constraints = "、".join(user_input.resource_constraints)
    return "\n".join(
        [
            f"研究想法：{user_input.research_idea}",
            f"领域：{user_input.field}",
            f"时间约束：{user_input.timeframe or '未给出'}",
            f"资源约束：{constraints or '无'}",
        ]
    )


def _format_papers(papers: list[Paper]) -> str:
    if not papers:
        return "可引用的论文：该路径的描述中没有引用任何论文；如需引用只能使用下列 id，否则不要编造。\n（无）"
    lines = ["可引用的论文（只能引用以下 id，格式 [paper_id]）："]
    for paper in papers:
        lines.append(f"[{paper.paper_id}] {paper.title}")
        lines.append(f"摘要：{paper.abstract[:ABSTRACT_CHARS]}")
    return "\n".join(lines)


def build_user_prompt(path: CandidatePath, user_input: UserInput, papers: list[Paper]) -> str:
    return "\n\n".join(
        [
            _format_path(path),
            "用户约束：\n" + _format_user_constraints(user_input),
            _format_papers(papers),
            f'请输出路径 {path.path_id} 的深度分析，path_id 填 "{path.path_id}"。',
        ]
    )


def _path_citations(path: CandidatePath) -> list[str]:
    return extract_citations("\n".join([path.research_question, path.approach, path.novelty.reasoning, path.feasibility.reasoning]))


def analysis_claims(analysis: DeepAnalysis) -> list[str]:
    """一条深度分析拆成的 claim 集合：推荐做法、时间估计、每条潜在风险。"""
    return [analysis.recommended_approach, analysis.timeline_estimate, *analysis.potential_risks]


def _papers_by_id(repo: Repository, paper_ids: list[str]) -> dict[str, Paper]:
    return {paper.paper_id: paper for paper in repo.get_papers(paper_ids)}


def build_report_node(repo: Repository, chat: Any, out_dir: Path = Path("reports")) -> NodeFn:
    """输入 state 需要 session_id / user_input / intent_card / landscape / matrix / paths / selected_path_ids / warnings。"""

    @logged_node
    def report_node(state: dict) -> dict:
        session_id = state["session_id"]
        user_input: UserInput = state["user_input"]
        valid_ids = set(repo.get_session_paper_ids(session_id))

        paths = _select_paths(state)
        analyses: list[DeepAnalysis] = []
        records = []
        for path in paths:
            context = _papers_by_id(repo, [pid for pid in _path_citations(path) if pid in valid_ids])
            analysis, record = structured(
                chat, DeepAnalysis, REPORT_SYSTEM_PROMPT, build_user_prompt(path, user_input, list(context.values())), node="report"
            )
            # 问的就是这条路径，回答必然属于它：LLM 回传的 path_id 不一致时以请求为准
            analysis = analysis.model_copy(update={"path_id": path.path_id})
            analyses.append(analysis)
            records.append(record)

            claims = analysis_claims(analysis)
            cited = [pid for pid in extract_citations("\n".join(claims)) if pid not in context]
            papers = {**context, **_papers_by_id(repo, cited)}
            repo.save_evidence(session_id, build_evidence("report", claims, valid_ids, papers))

        # paths 放全部候选路径：对比表要展示每条路径的新颖度 / 可行性；选中的由 analyses 的 path_id 体现
        report = TopicReport(
            session_id=session_id,
            user_input=user_input,
            intent_card=state["intent_card"],
            landscape=state["landscape"],
            matrix=state["matrix"],
            paths=list(state["paths"]),
            analyses=analyses,
            evidence=repo.get_evidence(session_id),
            warnings=list(state.get("warnings") or []),
        )
        report_path = write_report(report, out_dir)
        repo.set_session_status(session_id, "completed", str(report_path))
        return {"analyses": analyses, "report_path": str(report_path), "llm_calls": records}

    return report_node


__all__ = ["ABSTRACT_CHARS", "REPORT_SYSTEM_PROMPT", "analysis_claims", "build_report_node", "build_user_prompt"]
