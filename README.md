# 科研选题 Agent（MVP）

从一句研究想法出发，经 **意图理解 → 文献检索 → 方向全景 → 候选路径 → 比较收敛 → 深度分析报告** 六个固定阶段，输出带证据链的选题建议。

这是 ASCI 项目 AI 高级开发岗位评估作业的 MVP：用一个真实跑通的端到端流程证明 `DESIGN.md` 的三条核心主张成立——

1. **范围收敛**：6 个固定 Stage，不做大而全的平台
2. **证据链**：LLM 每条 claim 里的 `[paper_id]` 都经程序验证，编造的引用会被拦下并在报告里标注 `⚠️ unverified`
3. **工程化**：LangGraph 状态机 + 真实阻塞的人工中断（HIL）+ PostgreSQL checkpoint 续跑 + 每会话 JSONL 结构化日志 + 程序化评估

- 完整设计：[`DESIGN.md`](DESIGN.md)；MVP spec：[`docs/superpowers/specs/2026-11-26-mvp-design.md`](docs/superpowers/specs/2026-11-26-mvp-design.md)
- 真实运行样例：[`docs/sample/report_example.md`](docs/sample/report_example.md)、[`docs/sample/eval_results.md`](docs/sample/eval_results.md)

## 一次会话长什么样

```
$ uv run topic-agent
研究想法: 想做大模型的幻觉检测，但不想做需要标注数据的方法
领域 [NLP]:
时间约束 [可选]: 1 semester
资源约束 [可选，逗号分隔]: 4xA100

── 意图卡 ──────────────────────────────
核心问题: ...
关键概念: hallucination, detection, LLM, unsupervised
检索式: "LLM hallucination detection unsupervised"
年份范围: 2021-2026
────────────────────────────────────────
[a] 确认  [e] 修改  [r] 重新输入: e      ← HIL-1：可逐字段修改检索式
...
         新颖度  可行性  影响  风险  加权
路径 1     4.2    3.8    4.0   2.1   4.0
...
选择 1-2 条深入 [如 1,3]: 1,3          ← HIL-3：真阻塞等待输入
报告已生成：reports/<session_id>.md
```

## 前置条件

- macOS + [Homebrew](https://brew.sh/)
- Python 3.12 由 [uv](https://docs.astral.sh/uv/) 自动管理，不需要系统里有 3.12
- PostgreSQL 18 + pgvector（首次运行 `init_db()` 会自动建扩展、建表、建 HNSW 索引和 LangGraph checkpoint 表，无需迁移步骤）：

```bash
brew install postgresql@18 pgvector
brew services start postgresql@18
"$(brew --prefix postgresql@18)/bin/createdb" topic_agent
"$(brew --prefix postgresql@18)/bin/createdb" topic_agent_test
```

> `postgresql@18` 是 keg-only，`createdb` / `psql` 不在 PATH 中，所以用 `$(brew --prefix postgresql@18)/bin/` 前缀。
> 为什么是 18 而不是 17：Homebrew 的 `pgvector` 0.8.7 只为 `postgresql@18` / `@19` 提供预编译版本，在 `@17` 下 `CREATE EXTENSION vector` 会报 "extension is not available"。
> `topic_agent` 是业务库，`topic_agent_test` 只给集成测试用。

## 安装

```bash
uv sync
cp .env.example .env
```

## 配置 `.env`

启动时只校验**激活的** provider，未激活的不要求填 key。两种最小配置任选其一：

**方案 A — GLM 一把 key 全包（chat + embedding）**

```
LLM_PROVIDER=glm
GLM_API_KEY=<你的 key>
EMBEDDING_PROVIDER=glm
```

**方案 B — DeepSeek chat + 硅基流动 embedding**（DeepSeek 官方 API 没有 embedding 接口）

```
LLM_PROVIDER=deepseek
DEEPSEEK_API_KEY=<你的 key>
EMBEDDING_PROVIDER=siliconflow
SILICONFLOW_API_KEY=<你的 key>
```

可选项：

| 变量 | 作用 |
|---|---|
| `LLM_REASONING_PROVIDER` / `LLM_MODEL_REASONING` | Stage 4/5 深度推理档；留空则同 `LLM_PROVIDER` / 该 provider 默认 model |
| `DATA_SOURCE` | 文献数据源：留空自动——有 `S2_API_KEY` 则 S2 主源 + OpenAlex 自动备份，没有则直接用 OpenAlex（无需 key）；也可显式 `s2` / `openalex`。两者 paper_id 体系不同，切换粒度是会话，不混用 |
| `OPENALEX_MAILTO` | OpenAlex 礼貌池邮箱（约 10 req/s），留空走公共池 |
| `S2_API_KEY` | Semantic Scholar 可选 key。无 key 时走全局共享限流池（1 req/s，饱和时 429 是常态）——客户端会以带抖动的指数退避耐心重试（429 最多 8 次、单请求最长约 1 分钟），日志 `s2_call` 的 `attempt` / `next_retry_in_s` 可见进度；有 key 则独立配额 |
| `EMBEDDING_PROVIDER=local` | 本地 sentence-transformers（默认 `BAAI/bge-m3`），需 `uv sync --extra local-embedding`，离线免费 |
| `PATH_MIN_DISTANCE` | Stage 4 路径去重阈值（描述 embedding 余弦距离低于此值的后者被丢弃），默认 0.3 |
| `LOG_LEVEL=DEBUG` | 额外记录完整 prompt / 响应（各截断至 4000 字符） |

所有选项都输出 1024 维向量，共用同一个 `vector(1024)` 列，切换只改 env；切换后旧向量会按 `embedding_model` 自动重算。

## 三步验证

每一步**怎么判断结果是对的**（可直接复制的核对命令、预期输出、与 spec DoD 的逐条对应、日志核对、常见问题）见 [`docs/verification.md`](docs/verification.md)。

### 1. 跑一个真实会话

```bash
uv run topic-agent
```

- 意图卡处：`a` 确认 / `e` 逐字段修改（直接回车保留当前值）/ `r` 重新输入
- 对比矩阵处：输入 `1` 或 `1,3` 选 1-2 条路径深入；序号非法会重新提示
- 结束后报告在 `reports/<session_id>.md`，日志在 `logs/<session_id>.jsonl`

### 2. 中断后续跑（checkpoint 持久化）

在任一 HIL 提示符处 `Ctrl-C` 退出进程，然后：

```bash
uv run topic-agent --list                    # 列出所有会话与状态
uv run topic-agent --resume <session_id>     # 从中断点继续，不重新提问
```

对已完成的会话 `--resume` 只打印报告路径，不会重跑。

### 3. 测试

```bash
uv run pytest
```

- 单元测试不依赖 PostgreSQL / 网络 / API key：LLM、embedding、S2、仓储全部走可注入的 fake
- 集成测试（`tests/integration/`）需要 PG；连不上时 **skip 而非 fail**，所以没有 PG 的机器上也是全绿
- 真实 PG + pgvector 下的端到端（含 `interrupt()` → `Command(resume)` 经 PostgresSaver 往返）由 `tests/integration/` 覆盖

### 4. 评估（需真实 key）

```bash
uv run eval
```

对 `src/topic_agent/eval/golden/` 的 3 个 golden case 自动跑完整流程（HIL 自动通过、自动选加权分最高的 1 条），输出程序化指标表到终端和 `eval/results/<UTC 时间戳>.md`。指标定义与目标见 spec §4.8，核心两条：`citation_verify_rate ≥ 0.95`、`hallucination_rate ≤ 0.05`。

## 产物

| 路径 | 内容 |
|---|---|
| `reports/<session_id>.md` | Markdown 报告：意图卡、方向全景、全部候选路径对比矩阵、选中路径深度分析、证据表（含 `⚠️ unverified` 标注）、局限性说明 |
| `logs/<session_id>.jsonl` | 一行一个 JSON 事件：`session_start/end`、`node_start/end`（含 state 变化摘要）、`hil_interrupt/resume`、`llm_call_start/end`（含 token 与延迟）、`embedding_call`、`s2_call`、`verify`、`eval_case_start/end`。永不记录 API key |
| `eval/results/<ts>.md` | 评估指标表，表头含 provider / model |

三者都在 `.gitignore` 中；`docs/sample/` 提交了一份真实运行的样例。

## 项目结构

```
src/topic_agent/
  cli.py               # 入口：驱动 graph.stream、处理 __interrupt__、--resume、--list、build_app()
  config.py            # pydantic-settings；validate_for_run() 只校验激活的 provider
  schemas.py           # 全部 Pydantic 模型（state 产出、证据链、审计记录）
  llm.py               # provider 注册表、ChatOpenAI 统一构造、带 schema 重试的 structured()
  embedding.py         # OpenAI 兼容 / 本地 sentence-transformers，可插拔
  verify.py            # [paper_id] 提取、验证、EvidenceItem 构建
  report.py            # Jinja2 渲染 Markdown
  db.py / models.py    # engine、幂等 init_db()、checkpoint serde、ORM 五张表
  repository.py        # Repository 协议 + InMemoryRepository + PostgresRepository
  logging_setup.py     # JSONL 日志、log_event()、@logged_node
  sources/             # PaperSource 协议 + 按配置选源：s2.py（Semantic Scholar）、openalex.py（备份源）、tier.py（来源分级）
  analytics/           # KMeans（轮廓系数选 k）+ NetworkX PageRank
  graph/
    state.py           # TopicAgentState：只放 ID 与结构化产出
    build.py           # 拓扑：intent → hil_intent → retrieval → landscape → path_gen → compare → hil_path → report
    nodes/             # 6 个 Stage 节点 + 2 个 HIL 中断节点
  eval/                # golden cases、程序化指标、run_eval
tests/                 # 镜像 src；fakes.py / fake_app.py 提供全 fake 依赖；integration/ 需 PG
```

## 已知边界（MVP 有意不做）

Neo4j（引用图用 NetworkX 内存计算）、arXiv 多源（OpenAlex 仅作为 S2 的备份源，见 `DATA_SOURCE`）、全文 PDF 解析（仅用摘要，`quote` 从摘要取）、Web 层、Celery / Redis、L1 静态知识库（`source_tier` 用简化规则：有 DOI 无 arXiv → B，arXiv → D，其余 C）、LLM-as-Judge。完整记录见 spec §2 与 §6。
