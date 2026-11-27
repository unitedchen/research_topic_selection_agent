"""SQLAlchemy ORM 模型：五张业务表（spec §4.3）。

表名与列定义是 Repository、CLI 与 init_db 的共同契约。LangGraph 的 checkpoint 表
不在这里声明，由 PostgresSaver.setup() 自行建表（见 db.init_db）。
"""

from __future__ import annotations

import uuid
from datetime import datetime

from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    CHAR,
    BigInteger,
    Boolean,
    Float,
    ForeignKey,
    Identity,
    Integer,
    Text,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB, TIMESTAMP, UUID
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class Base(DeclarativeBase):
    """业务表的声明式基类；init_db 用 Base.metadata.create_all 建表。"""


class SessionRow(Base):
    """一次完整运行，是其他表的锚点；id 同时作为 LangGraph 的 thread_id。"""

    __tablename__ = "sessions"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    user_input: Mapped[dict] = mapped_column(JSONB)
    status: Mapped[str] = mapped_column(Text, default="running", server_default=text("'running'"))
    report_path: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(TIMESTAMP(timezone=True), server_default=func.now())


class PaperRow(Base):
    """一篇论文的元数据 + 向量，跨会话全局共享；paper_id 即 S2 paperId。

    同一 embedding 列的所有向量必须来自同一模型，embedding_model 记录产生向量的 provider，
    切换 provider 时据此判断是否重算。
    """

    __tablename__ = "papers"

    paper_id: Mapped[str] = mapped_column(Text, primary_key=True)
    title: Mapped[str] = mapped_column(Text)
    abstract: Mapped[str] = mapped_column(Text)
    authors: Mapped[list[str]] = mapped_column(JSONB)
    venue: Mapped[str | None] = mapped_column(Text)
    year: Mapped[int | None] = mapped_column(Integer)
    doi: Mapped[str | None] = mapped_column(Text)
    arxiv_id: Mapped[str | None] = mapped_column(Text)
    citations: Mapped[int] = mapped_column(Integer, default=0, server_default=text("0"))
    tldr: Mapped[str | None] = mapped_column(Text)
    source_tier: Mapped[str] = mapped_column(CHAR(1))
    embedding: Mapped[list[float] | None] = mapped_column(Vector(1024))
    embedding_model: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(TIMESTAMP(timezone=True), server_default=func.now())


class SessionPaperRow(Base):
    """(会话, 论文) 关联，存只对这次会话成立的事实：排序位置、所属主题簇、是否里程碑。"""

    __tablename__ = "session_papers"

    session_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("sessions.id"), primary_key=True
    )
    paper_id: Mapped[str] = mapped_column(Text, ForeignKey("papers.paper_id"), primary_key=True)
    rank: Mapped[int] = mapped_column(Integer)
    cluster_id: Mapped[int | None] = mapped_column(Integer)
    is_landmark: Mapped[bool] = mapped_column(Boolean, default=False, server_default=text("false"))


class CitationRow(Base):
    """引用边：citing_id 引用了 cited_id，只保留两端都在检索集内的边。"""

    __tablename__ = "citations"

    citing_id: Mapped[str] = mapped_column(Text, primary_key=True)
    cited_id: Mapped[str] = mapped_column(Text, primary_key=True)


class EvidenceRow(Base):
    """证据链：每条 (claim, paper_id) 一行；verification_status 由程序而非 LLM 决定。"""

    __tablename__ = "evidence"

    id: Mapped[int] = mapped_column(BigInteger, Identity(always=True), primary_key=True)
    session_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True))
    stage: Mapped[str] = mapped_column(Text)
    claim: Mapped[str] = mapped_column(Text)
    paper_id: Mapped[str] = mapped_column(Text)
    quote: Mapped[str | None] = mapped_column(Text)
    source_tier: Mapped[str | None] = mapped_column(CHAR(1))
    confidence: Mapped[float | None] = mapped_column(Float)
    verification_status: Mapped[str] = mapped_column(Text)
