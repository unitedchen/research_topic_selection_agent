"""Repository 协议与两个实现（spec §4.3）：节点只依赖协议，单测用 ``InMemoryRepository``，生产用 ``PostgresRepository``。

两个实现的语义必须一致：``tests/repository_cases.py`` 用同一组断言函数覆盖两者。
"""

from __future__ import annotations

import math
import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Protocol

from sqlalchemy import Engine, or_, select, text, update
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session

from topic_agent.models import CitationRow, EvidenceRow, PaperRow, SessionPaperRow, SessionRow
from topic_agent.schemas import EvidenceItem, Paper, SessionInfo, UserInput

__all__ = ["InMemoryRepository", "PostgresRepository", "Repository"]


class Repository(Protocol):
    """节点的数据访问入口；``session_id`` 一律是 UUID 字符串。"""

    def create_session(self, session_id: str, user_input: UserInput) -> None:
        """插入会话（status=running）；同 id 已存在则不重复插入、不重置 status。"""

    def set_session_status(self, session_id: str, status: str, report_path: str | None = None) -> None:
        """更新 status；report_path 为 None 时不改动该列；会话不存在则静默。"""

    def get_session(self, session_id: str) -> SessionInfo | None: ...

    def list_sessions(self) -> list[SessionInfo]:
        """按 created_at 降序。"""

    def save_papers(
        self, session_id: str, papers: list[Paper], ranks: dict[str, int], embedding_model: str
    ) -> list[str]:
        """upsert papers 非向量列 + session_papers(rank)。

        返回仍缺当前 ``embedding_model`` 向量的 paper_id（保持输入顺序）：新行、embedding 为空
        或 embedding_model 不匹配，调用方需对它们重新 embed 后调用 save_embeddings。
        """

    def save_embeddings(self, embeddings: dict[str, list[float]], embedding_model: str) -> None: ...

    def save_citations(self, edges: list[tuple[str, str]]) -> None:
        """(citing_id, cited_id) 列表，全局去重。"""

    def get_papers(self, paper_ids: list[str]) -> list[Paper]:
        """保持输入顺序，缺失的跳过。"""

    def get_session_paper_ids(self, session_id: str) -> list[str]:
        """按 rank 升序。"""

    def get_embeddings(self, session_id: str) -> list[tuple[str, list[float]]]:
        """只含 embedding 非空的论文，按 rank 升序。"""

    def nearest_papers(self, session_id: str, query_vec: list[float], k: int = 5) -> list[tuple[str, float, str]]:
        """(paper_id, cosine_sim, title)，相似度降序，只在该会话的论文中找。"""

    def get_citations(self, session_id: str) -> list[tuple[str, str]]:
        """citations 是全局表，只返回两端都在该会话 session_papers 中的边。"""

    def set_clusters(self, session_id: str, cluster_ids: dict[str, int], landmarks: list[str]) -> None:
        """cluster_id 取自字典（缺席置空）；is_landmark = paper_id ∈ landmarks，本会话全部行都重算。"""

    def save_evidence(self, session_id: str, items: list[EvidenceItem]) -> None: ...

    def get_evidence(self, session_id: str) -> list[EvidenceItem]:
        """按 stage, id 升序（同 stage 内保持插入顺序）。"""


# ---- 内存实现 ----


@dataclass
class _MemorySession:
    user_input: UserInput
    status: str = "running"
    report_path: str | None = None
    created_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat())


@dataclass
class _MemorySessionPaper:
    rank: int
    cluster_id: int | None = None
    is_landmark: bool = False


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(x * x for x in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


class InMemoryRepository:
    """纯 dict / set 实现，供节点单测使用；不校验 session_id 是否为 UUID。"""

    def __init__(self) -> None:
        self._sessions: dict[str, _MemorySession] = {}
        self._papers: dict[str, Paper] = {}
        self._embeddings: dict[str, tuple[list[float], str]] = {}
        self._session_papers: dict[str, dict[str, _MemorySessionPaper]] = {}
        self._citations: set[tuple[str, str]] = set()
        self._evidence: dict[str, list[EvidenceItem]] = {}

    def create_session(self, session_id: str, user_input: UserInput) -> None:
        if session_id not in self._sessions:
            self._sessions[session_id] = _MemorySession(user_input=user_input.model_copy())

    def set_session_status(self, session_id: str, status: str, report_path: str | None = None) -> None:
        session = self._sessions.get(session_id)
        if session is None:
            return
        session.status = status
        if report_path is not None:
            session.report_path = report_path

    @staticmethod
    def _to_info(session_id: str, session: _MemorySession) -> SessionInfo:
        return SessionInfo(
            session_id=session_id,
            status=session.status,
            user_input=session.user_input.model_copy(),
            report_path=session.report_path,
            created_at=session.created_at,
        )

    def get_session(self, session_id: str) -> SessionInfo | None:
        session = self._sessions.get(session_id)
        return None if session is None else self._to_info(session_id, session)

    def list_sessions(self) -> list[SessionInfo]:
        ordered = sorted(self._sessions.items(), key=lambda kv: kv[1].created_at, reverse=True)
        return [self._to_info(session_id, session) for session_id, session in ordered]

    def save_papers(
        self, session_id: str, papers: list[Paper], ranks: dict[str, int], embedding_model: str
    ) -> list[str]:
        rows = self._session_papers.setdefault(session_id, {})
        stale: list[str] = []
        for paper in papers:
            paper_id = paper.paper_id
            self._papers[paper_id] = paper.model_copy()
            rank = ranks[paper_id]
            if paper_id in rows:
                rows[paper_id].rank = rank
            else:
                rows[paper_id] = _MemorySessionPaper(rank=rank)
            embedding = self._embeddings.get(paper_id)
            if embedding is None or embedding[1] != embedding_model:
                stale.append(paper_id)
        return stale

    def save_embeddings(self, embeddings: dict[str, list[float]], embedding_model: str) -> None:
        for paper_id, vec in embeddings.items():
            if paper_id in self._papers:
                self._embeddings[paper_id] = (list(vec), embedding_model)

    def save_citations(self, edges: list[tuple[str, str]]) -> None:
        self._citations.update(edges)

    def get_papers(self, paper_ids: list[str]) -> list[Paper]:
        return [self._papers[paper_id].model_copy() for paper_id in paper_ids if paper_id in self._papers]

    def get_session_paper_ids(self, session_id: str) -> list[str]:
        rows = self._session_papers.get(session_id, {})
        return [paper_id for paper_id, row in sorted(rows.items(), key=lambda kv: kv[1].rank)]

    def get_embeddings(self, session_id: str) -> list[tuple[str, list[float]]]:
        embeddings = self._embeddings
        return [
            (paper_id, list(embeddings[paper_id][0]))
            for paper_id in self.get_session_paper_ids(session_id)
            if paper_id in embeddings
        ]

    def nearest_papers(self, session_id: str, query_vec: list[float], k: int = 5) -> list[tuple[str, float, str]]:
        scored = [
            (paper_id, _cosine(vec, query_vec), self._papers[paper_id].title)
            for paper_id, vec in self.get_embeddings(session_id)
        ]
        scored.sort(key=lambda item: item[1], reverse=True)
        return scored[:k]

    def get_citations(self, session_id: str) -> list[tuple[str, str]]:
        rows = self._session_papers.get(session_id, {})
        return sorted(edge for edge in self._citations if edge[0] in rows and edge[1] in rows)

    def set_clusters(self, session_id: str, cluster_ids: dict[str, int], landmarks: list[str]) -> None:
        landmark_set = set(landmarks)
        for paper_id, row in self._session_papers.get(session_id, {}).items():
            row.cluster_id = cluster_ids.get(paper_id)
            row.is_landmark = paper_id in landmark_set

    def save_evidence(self, session_id: str, items: list[EvidenceItem]) -> None:
        self._evidence.setdefault(session_id, []).extend(item.model_copy() for item in items)

    def get_evidence(self, session_id: str) -> list[EvidenceItem]:
        items = self._evidence.get(session_id, [])
        ordered = sorted(enumerate(items), key=lambda pair: (pair[1].stage, pair[0]))
        return [item.model_copy() for _, item in ordered]


# ---- PostgreSQL 实现 ----

_PAPER_FIELDS = set(Paper.model_fields) - {"paper_id"}
_PAPER_COLUMNS = tuple(getattr(PaperRow, name) for name in Paper.model_fields)

# spec §4.3 的新颖度查询；IS NOT NULL 是因为空向量的距离为 NULL，会被 ORDER BY 排到最后却仍落进 LIMIT
_NEAREST_SQL = text(
    """
    SELECT p.paper_id, p.title, 1 - (p.embedding <=> CAST(:vec AS vector)) AS cosine_sim
    FROM papers p
    WHERE p.paper_id IN (SELECT paper_id FROM session_papers WHERE session_id = :sid)
      AND p.embedding IS NOT NULL
    ORDER BY p.embedding <=> CAST(:vec AS vector)
    LIMIT :k
    """
)


def _as_uuid(session_id: str) -> uuid.UUID | None:
    """读路径把非法 UUID 当作"会话不存在"，而不是抛 traceback。"""
    try:
        return uuid.UUID(session_id)
    except ValueError:
        return None


def _vector_literal(vec: list[float]) -> str:
    # 以文本绑定再 CAST，免得为一条查询给 psycopg 注册 pgvector 适配器
    return "[" + ",".join(str(float(x)) for x in vec) + "]"


class PostgresRepository:
    """每个方法一个 Session 作用域；``engine`` 由 ``db.get_engine`` 提供。"""

    def __init__(self, engine: Engine) -> None:
        self._engine = engine

    def create_session(self, session_id: str, user_input: UserInput) -> None:
        sid = uuid.UUID(session_id)
        with Session(self._engine) as s, s.begin():
            if s.get(SessionRow, sid) is None:
                s.add(SessionRow(id=sid, user_input=user_input.model_dump(mode="json"), status="running"))

    def set_session_status(self, session_id: str, status: str, report_path: str | None = None) -> None:
        sid = _as_uuid(session_id)
        if sid is None:
            return
        with Session(self._engine) as s, s.begin():
            row = s.get(SessionRow, sid)
            if row is None:
                return
            row.status = status
            if report_path is not None:
                row.report_path = report_path

    @staticmethod
    def _to_info(row: SessionRow) -> SessionInfo:
        return SessionInfo(
            session_id=str(row.id),
            status=row.status,
            user_input=UserInput.model_validate(row.user_input),
            report_path=row.report_path,
            created_at=row.created_at.isoformat(),
        )

    def get_session(self, session_id: str) -> SessionInfo | None:
        sid = _as_uuid(session_id)
        if sid is None:
            return None
        with Session(self._engine) as s:
            row = s.get(SessionRow, sid)
            return None if row is None else self._to_info(row)

    def list_sessions(self) -> list[SessionInfo]:
        with Session(self._engine) as s:
            rows = s.execute(select(SessionRow).order_by(SessionRow.created_at.desc())).scalars().all()
            return [self._to_info(row) for row in rows]

    def save_papers(
        self, session_id: str, papers: list[Paper], ranks: dict[str, int], embedding_model: str
    ) -> list[str]:
        sid = uuid.UUID(session_id)
        stale_expr = or_(PaperRow.embedding.is_(None), PaperRow.embedding_model.is_distinct_from(embedding_model))
        stale: list[str] = []
        with Session(self._engine) as s, s.begin():
            for paper in papers:
                values = paper.model_dump(include=_PAPER_FIELDS)
                upsert = (
                    insert(PaperRow)
                    .values(paper_id=paper.paper_id, **values)
                    .on_conflict_do_update(index_elements=[PaperRow.paper_id], set_=values)
                    # RETURNING 看到的是 upsert 之后的行，据此判断该行是否需要重新 embed
                    .returning(stale_expr.label("stale"))
                )
                if s.execute(upsert).scalar_one():
                    stale.append(paper.paper_id)
                rank = ranks[paper.paper_id]
                s.execute(
                    insert(SessionPaperRow)
                    .values(session_id=sid, paper_id=paper.paper_id, rank=rank)
                    .on_conflict_do_update(
                        index_elements=[SessionPaperRow.session_id, SessionPaperRow.paper_id],
                        set_={"rank": rank},
                    )
                )
        return stale

    def save_embeddings(self, embeddings: dict[str, list[float]], embedding_model: str) -> None:
        if not embeddings:
            return
        with Session(self._engine) as s, s.begin():
            for paper_id, vec in embeddings.items():
                s.execute(
                    update(PaperRow)
                    .where(PaperRow.paper_id == paper_id)
                    .values(embedding=vec, embedding_model=embedding_model)
                )

    def save_citations(self, edges: list[tuple[str, str]]) -> None:
        if not edges:
            return
        rows = [{"citing_id": citing, "cited_id": cited} for citing, cited in edges]
        with Session(self._engine) as s, s.begin():
            s.execute(insert(CitationRow).values(rows).on_conflict_do_nothing())

    def get_papers(self, paper_ids: list[str]) -> list[Paper]:
        if not paper_ids:
            return []
        with Session(self._engine) as s:
            rows = s.execute(select(*_PAPER_COLUMNS).where(PaperRow.paper_id.in_(paper_ids))).mappings().all()
        by_id = {row["paper_id"]: Paper(**row) for row in rows}
        return [by_id[paper_id] for paper_id in paper_ids if paper_id in by_id]

    def get_session_paper_ids(self, session_id: str) -> list[str]:
        sid = _as_uuid(session_id)
        if sid is None:
            return []
        stmt = (
            select(SessionPaperRow.paper_id)
            .where(SessionPaperRow.session_id == sid)
            .order_by(SessionPaperRow.rank)
        )
        with Session(self._engine) as s:
            return list(s.execute(stmt).scalars())

    def get_embeddings(self, session_id: str) -> list[tuple[str, list[float]]]:
        sid = _as_uuid(session_id)
        if sid is None:
            return []
        stmt = (
            select(SessionPaperRow.paper_id, PaperRow.embedding)
            .join(PaperRow, PaperRow.paper_id == SessionPaperRow.paper_id)
            .where(SessionPaperRow.session_id == sid, PaperRow.embedding.isnot(None))
            .order_by(SessionPaperRow.rank)
        )
        with Session(self._engine) as s:
            return [(paper_id, list(vec)) for paper_id, vec in s.execute(stmt).all()]

    def nearest_papers(self, session_id: str, query_vec: list[float], k: int = 5) -> list[tuple[str, float, str]]:
        sid = _as_uuid(session_id)
        if sid is None:
            return []
        params = {"vec": _vector_literal(query_vec), "sid": sid, "k": k}
        with Session(self._engine) as s:
            rows = s.execute(_NEAREST_SQL, params).mappings().all()
        return [(row["paper_id"], float(row["cosine_sim"]), row["title"]) for row in rows]

    def get_citations(self, session_id: str) -> list[tuple[str, str]]:
        sid = _as_uuid(session_id)
        if sid is None:
            return []
        in_session = select(SessionPaperRow.paper_id).where(SessionPaperRow.session_id == sid)
        stmt = (
            select(CitationRow.citing_id, CitationRow.cited_id)
            .where(CitationRow.citing_id.in_(in_session), CitationRow.cited_id.in_(in_session))
            .order_by(CitationRow.citing_id, CitationRow.cited_id)
        )
        with Session(self._engine) as s:
            return [(citing, cited) for citing, cited in s.execute(stmt).all()]

    def set_clusters(self, session_id: str, cluster_ids: dict[str, int], landmarks: list[str]) -> None:
        sid = _as_uuid(session_id)
        if sid is None:
            return
        landmark_set = set(landmarks)
        with Session(self._engine) as s, s.begin():
            rows = s.execute(select(SessionPaperRow).where(SessionPaperRow.session_id == sid)).scalars().all()
            for row in rows:
                row.cluster_id = cluster_ids.get(row.paper_id)
                row.is_landmark = row.paper_id in landmark_set

    def save_evidence(self, session_id: str, items: list[EvidenceItem]) -> None:
        if not items:
            return
        sid = uuid.UUID(session_id)
        with Session(self._engine) as s, s.begin():
            s.add_all([EvidenceRow(session_id=sid, **item.model_dump()) for item in items])

    def get_evidence(self, session_id: str) -> list[EvidenceItem]:
        sid = _as_uuid(session_id)
        if sid is None:
            return []
        stmt = select(EvidenceRow).where(EvidenceRow.session_id == sid).order_by(EvidenceRow.stage, EvidenceRow.id)
        with Session(self._engine) as s:
            rows = s.execute(stmt).scalars().all()
        return [
            EvidenceItem(
                stage=row.stage,
                claim=row.claim,
                paper_id=row.paper_id,
                quote=row.quote,
                source_tier=row.source_tier,
                confidence=row.confidence,
                verification_status=row.verification_status,
            )
            for row in rows
        ]
