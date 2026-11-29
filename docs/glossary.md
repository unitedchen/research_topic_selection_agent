# 术语表

> 项目里出现的所有概念，忘了先查这里。按类别分组，每条一两句话，"本项目"标注它在选题 Agent 里的具体角色。

---

## 数据源与学术

| 术语 | 含义 | 本项目 |
|---|---|---|
| **S2 (Semantic Scholar)** | Allen AI 的免费学术 API，`api.semanticscholar.org`。论文 ID 是 40 位十六进制，字段里叫 `paperId`，我们存为 `s2_id` | **唯一数据源**。元数据、摘要、TLDR、作者、venue、引用关系全从它来。无 key 限 1 req/s，可选 `S2_API_KEY` |
| arXiv | 预印本平台，有 API 但无引用数据 | MVP 不接，Beta 可选 |
| OpenAlex | 开放学术图谱，覆盖广，有机构信息 | MVP 不接 |
| Crossref | DOI 注册机构，提供元数据校验 | MVP 不接 |
| DOI | 论文的数字对象唯一标识符 | 存在 `papers.doi`，用于来源分级 |
| TLDR | S2 用 AI 生成的论文一句话摘要 | 拼进 embedding 输入 |
| Venue | 发表处（会议或期刊），如 NeurIPS、ACL | `papers.venue`；分级依据 |
| source_tier | 来源分级 A/B/C/D，可信度权重 | MVP 简化规则：有 DOI 无 arXiv → B，有 arXiv → D，其余 C |
| Golden case | 专家标注的标准答案，用于算评估指标 | `eval/golden/` 下 3 个 JSON |

## 存储

| 术语 | 含义 | 本项目 |
|---|---|---|
| **PostgreSQL** | 关系型数据库 | 唯一真源。所有表都在一个库里 |
| **pgvector** | PostgreSQL 扩展，加一种 `vector` 列类型，让 PG 能存向量并做近邻搜索 | 向量存在 `papers.embedding vector(1024)` 列，**不是单独的向量库** |
| HNSW | 近似最近邻索引算法 | `papers.embedding` 列上建 HNSW 索引 |
| `<=>` | pgvector 的余弦距离运算符 | `ORDER BY embedding <=> :vec` 就是按相似度排 |
| Qdrant | 独立向量数据库 | DESIGN.md 原选型，MVP 不用（pgvector 够了） |
| Neo4j | 图数据库 | DESIGN.md 原选型存引用图，MVP 用 NetworkX 在内存算 |
| NetworkX | Python 内存图计算库 | 跑 PageRank 找里程碑文献 |
| PageRank | 节点重要性算法 | 在 `citations` 边上跑，Top-10 标 `is_landmark` |
| KMeans | 聚类算法 | 把论文向量分成 5-12 个主题簇 |
| HDBSCAN / UMAP | 另一套聚类方案 | DESIGN.md 原选型，MVP 换 KMeans（依赖轻） |
| Redis | 内存缓存 / 队列 | MVP 不用 |
| Repository 协议 | 数据访问接口 | 生产 `PostgresRepository`，测试 `InMemoryRepository`，节点不直接碰 SQL |

## LangGraph

| 术语 | 含义 | 本项目 |
|---|---|---|
| **StateGraph** | LangGraph 的核心抽象：节点 + 边 + 状态组成的控制流图 | 整个流程就是一张 StateGraph |
| 节点 (node) | 一个 Python 函数，`(state) → 部分新 state` | 6 个 Stage 节点 + 2 个 HIL 节点 |
| 边 (edge) | 节点执行顺序 | MVP 是一条直线 |
| State | 节点间传递的字典 | `TopicAgentState`，只放 ID 和结构化产出，不放论文正文 |
| 图拓扑 | 图的形状：哪些节点、怎么连、哪里停 | 就是流程图，不是知识图谱 |
| `interrupt()` | 节点内调用，暂停整个图、state 存 PG、等人工输入 | HIL-1 和 HIL-3 靠它 |
| HIL (Human-in-the-Loop) | 人工确认点 | HIL-1 意图确认、HIL-3 选方向，真阻塞 |
| Checkpointer | 保存 state 的组件 | 用 `PostgresSaver`，存到 PG |
| `PostgresSaver` | LangGraph 的 PG checkpointer 实现 | 建 3 张表：`checkpoints` / `checkpoint_writes` / `checkpoint_blobs` |
| `setup()` | 建那 3 张表的方法 | 在 `init_db()` 里**运行时**调，幂等，不是安装时 |
| `thread_id` | 会话标识 | 等于 `sessions.id`，checkpoint 按它区分 |
| `Command(resume=...)` | 恢复中断的调用方式 | CLI 拿到用户输入后用它继续 |
| `--resume` | CLI 命令 | 从最后一个 checkpoint 恢复会话 |

## LLM 与 Embedding

| 术语 | 含义 | 本项目 |
|---|---|---|
| **Provider** | 模型服务方 | GLM（智谱）、DeepSeek、SiliconFlow（硅基流动），通过 `.env` 切换 |
| OpenAI 兼容协议 | 统一 API 格式 | 三家都支持，所以一套 `ChatOpenAI` 代码通吃 |
| `ChatOpenAI` | langchain-openai 的客户端类 | 指定 `base_url` + `api_key` 就能连任何兼容服务 |
| 结构化输出 | 让 LLM 输出符合 Pydantic schema 的 JSON | `with_structured_output()`，失败重试 3 次 |
| function calling | LLM 按 schema 返回结构化结果的方式 | 首选；不支持时退化 json_mode |
| reasoning 档 | 深度推理用的模型档位 | Stage 4/5 单独指定，可跨 provider（如 DeepSeek R1） |
| **Embedding** | 把文本变成向量 | 只在 Stage 2（论文）和 Stage 4（路径描述）触发，一个会话 4-5 次请求 |
| BGE-M3 | 开源 embedding 模型，1024 维 | DESIGN.md 原选型；`EMBEDDING_PROVIDER=local` 时的默认 |
| Qwen3-Embedding | 另一开源 embedding | 0.6B 版比 BGE-M3 小一半，local 模式可换 |
| 硅基流动 (SiliconFlow) | 模型托管平台 | **免费托管 bge-m3**，也托管 DeepSeek chat；`.env.example` 的默认 embedding |
| GLM embedding-3 | 智谱的 embedding API | `EMBEDDING_PROVIDER=glm` 时用 |
| token | LLM 计费和长度单位 | 约 0.75 个英文词 |
| 幻觉 (hallucination) | LLM 编造不存在的内容 | 本项目专指引用了检索集里没有的 `paper_id` |

## 项目流程与数据模型

| 术语 | 含义 |
|---|---|
| **Stage 1-6** | 意图理解 → 检索 → 全景梳理 → 路径生成 → 比较收敛 → 报告生成 |
| IntentCard | 结构化研究意图：核心问题、关键概念、检索式、范围、歧义标记 |
| Paper | 一篇论文：元数据 + 向量，存在 `papers` 表 |
| LandscapeView | 领域全景：主题簇、里程碑文献、时间线、饱和度 |
| CandidatePath | 一条候选研究方向，带新颖度、可行性、证据链 |
| ComparisonMatrix | 候选路径的四维对比：novelty 25% / feasibility 30% / impact 25% / risk 20% |
| TopicReport | 最终报告，渲染成 Markdown |
| claim | LLM 输出的一段含 `[paper_id]` 引用的自由文本 |
| EvidenceItem / `evidence` 表 | 一条 (claim, paper_id) 对，证据链的最小单元 |
| 引用验证 | 检查 `[paper_id]` 是否在本次会话的 `session_papers` 里；不在 → `unverified` |

## 评估指标

| 术语 | 含义 |
|---|---|
| citation_verify_rate | 合法引用数 / 全部引用数，目标 ≥ 0.95 |
| hallucination_rate | 含 ≥ 1 个非法引用的 claim / 全部 claim，目标 ≤ 0.05 |
| claim_support_rate | 含 ≥ 1 个 `[paper_id]` 的 claim / 全部 claim，目标 ≥ 0.90 |
| json_schema_validity | LLM 一次通过 schema 的调用 / 总调用，目标 ≥ 0.90 |
| path_distinctness | 路径间最小 embedding 余弦距离，目标 ≥ 0.3 |

## 工程工具

| 术语 | 含义 |
|---|---|
| **uv** | Python 包管理器，替代 pip + venv，锁依赖 |
| TDD | 测试驱动开发：先写失败测试 → 再写代码让它通过 |
| JSONL | 一行一个 JSON 的文件格式，日志用 |
| MoSCoW | 优先级分类：Must / Should / Could / Won't |
| DoD (Definition of Done) | 验收标准清单 |
| Superpowers | Claude Code 的开发流程插件：brainstorm → spec → plan → TDD 执行 |
| spec / plan | spec 是设计文档（做什么、为什么），plan 是实施计划（拆成 TDD 任务） |
