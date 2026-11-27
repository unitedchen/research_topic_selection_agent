"""用共享 fakes 组装整张图，供 build_graph 端到端、CLI、eval 三组测试复用。"""

from __future__ import annotations

from pathlib import Path

from langgraph.checkpoint.memory import MemorySaver

from tests.fakes import FakeChat, FakeEmbedder, FakeS2, make_paper
from topic_agent.db import make_serde
from topic_agent.graph.build import build_graph
from topic_agent.graph.nodes.compare import build_compare_node
from topic_agent.graph.nodes.hil import build_hil_intent_node, build_hil_path_node
from topic_agent.graph.nodes.intent import build_intent_node
from topic_agent.graph.nodes.landscape import build_landscape_node
from topic_agent.graph.nodes.path_gen import build_path_gen_node
from topic_agent.graph.nodes.report import build_report_node
from topic_agent.graph.nodes.retrieval import build_retrieval_node
from topic_agent.repository import InMemoryRepository
from topic_agent.schemas import UserInput

HUB_PAPER_ID = "p08"

# 三组词汇互不重叠的文献，KMeans 在 n<50 时 k=3，正好把三组分开
_GROUPS = {
    "A": ("Hallucination Detection Benchmark {i}", "We benchmark hallucination detection methods on annotated error datasets, measuring precision of each detector. "),
    "B": ("Self-Consistency Sampling for Reliability {i}", "Sampling diverse reasoning paths and measuring their agreement improves reliability without supervision signals. "),
    "C": ("Retrieval Augmented Fact Verification {i}", "Grounding generated answers in retrieved evidence sources reduces unsupported statements via entailment checks. "),
}


def make_fake_papers(n_per_group: int = 8) -> list:
    papers = []
    for group_index, (group, (title, abstract)) in enumerate(_GROUPS.items()):
        for i in range(n_per_group):
            paper_id = f"p{group_index * n_per_group + i:02d}"
            papers.append(
                make_paper(
                    paper_id,
                    title=title.format(i=i),
                    abstract=(abstract * 4) + f"Experiment {i} on corpus {paper_id}.",
                    year=2022 + (i % 4),
                    citations=100 - group_index * n_per_group - i,
                    doi=f"10.1000/{paper_id}",
                )
            )
    return papers


def make_fake_s2() -> FakeS2:
    s2 = FakeS2(default=make_fake_papers())
    # 链式引用 + 汇聚到 hub，让 PageRank 有明确的 Top-1
    for i in range(5):
        s2.refs[f"p{i:02d}"] = [f"p{i + 1:02d}", HUB_PAPER_ID]
    return s2


def build_fake_app(
    reports_dir: Path | None = None,
    *,
    chat: FakeChat | None = None,
    embedder: FakeEmbedder | None = None,
    s2: FakeS2 | None = None,
    repo: InMemoryRepository | None = None,
) -> tuple:
    """返回 (graph, repo, chat, embedder, s2)；checkpointer 用 MemorySaver + make_serde()。"""
    repo = repo or InMemoryRepository()
    chat = chat or FakeChat()
    embedder = embedder or FakeEmbedder()
    s2 = s2 or make_fake_s2()
    graph = build_graph(
        intent=build_intent_node(chat),
        hil_intent=build_hil_intent_node(repo),
        retrieval=build_retrieval_node(s2, embedder, repo),
        landscape=build_landscape_node(repo, chat),
        path_gen=build_path_gen_node(repo, chat, embedder),
        compare=build_compare_node(repo, chat),
        hil_path=build_hil_path_node(repo),
        report=build_report_node(repo, chat, reports_dir or Path("reports")),
        checkpointer=MemorySaver(serde=make_serde()),
    )
    return graph, repo, chat, embedder, s2


def initial_state(session_id: str = "s1") -> dict:
    return {
        "session_id": session_id,
        "user_input": UserInput(
            research_idea="想做大模型的幻觉检测，但不想做需要标注数据的方法",
            field="NLP",
            timeframe="1 semester",
            resource_constraints=["4xA100"],
        ),
        "warnings": [],
        "llm_calls": [],
    }
