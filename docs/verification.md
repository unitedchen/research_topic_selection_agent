# 验证指南：怎么确认这个 MVP 真的成立

> 配套文档：[`README.md`](../README.md)（怎么跑）、[spec §7](superpowers/specs/2026-11-26-mvp-design.md)（DoD 定义）。
> 本文回答的是另一个问题：**跑完之后，怎么判断它是对的**。每条核对都给出可直接复制的命令、预期输出，以及它对应 spec 的哪条主张。

## 0. 一分钟总览

```bash
# 前置：brew PG + uv sync + .env 填 key（见 README），以下全部在仓库根目录执行
uv run pytest -q                                        # 270 passed（无 PG 时 17 skipped，不是 failed）
uv run topic-agent                                      # 真实会话：意图卡处输 e 改检索式，再 a 确认；矩阵处输 1,3 选两条
uv run topic-agent --list                               # 刚才的会话 status 为 completed
uv run eval                                             # 3 个 golden case 的指标表
jq -r '.event' logs/<session_id>.jsonl | sort | uniq -c  # 日志事件类型齐全
```

四条命令分别证明：**代码正确**（测试）、**端到端可跑且 HIL 真阻塞**（demo）、**checkpoint 持久化可用**（list / resume）、**证据链指标达标**（eval）。细节与判定标准见下文。

## 1. 验证体系：三层测试 + 一个真实会话

| 层 | 命令 | 依赖 | 证明什么 | 对应 DoD |
|---|---|---|---|---|
| 单元测试 | `uv run pytest -m "not integration"` | 无（LLM / embedding / S2 / 仓储全部是 fake） | 每个节点、每条规则的逻辑正确；反目标有单元级拦截 | 3、5 |
| 集成测试 | `uv run pytest -m integration` | PostgreSQL + pgvector | ORM、`vector(1024)` 列、最近邻 SQL、**真 PostgresSaver 的 interrupt → resume 往返** | 1、3 |
| 真实会话 | `uv run topic-agent` | PG + 真实 API key | 真实 S2 数据 + 真实 LLM 下端到端跑通；两个 HIL 点真阻塞；`--resume` 续跑 | 1、2、6、7、8 |
| 评估 | `uv run eval` | PG + 真实 API key | 3 个 golden case 的程序化指标，重点是引用验证率与幻觉率 | 4 |

设计原则（spec §3"测试分层"）：**单元测试不依赖 PG、网络、API key**，所以评估者在任何机器上 `uv run pytest` 都能立刻得到反馈；集成测试**连不上 PG 时 skip 而非 fail**；真实 key 只在最后两步需要。

## 2. 第一层：自动化测试

### 2.1 跑法与预期

```bash
uv run pytest -q                       # 全部：270 passed（PG 运行中）
uv run pytest -m "not integration" -q  # 只跑单元：253 passed, 17 deselected
uv run pytest -m integration -v        # 只跑集成：17 passed，能看到每条用例名
uv run pytest tests/test_cli.py -q     # 单独跑一个文件：19 passed
```

**验证"无 PG 时 skip 而非 fail"**（DoD 6 原文要求）：

```bash
brew services stop postgresql@18
uv run pytest -q                       # 预期：253 passed, 17 skipped，退出码 0
brew services start postgresql@18
```

不想动服务也可以用一个不可达的 DSN 模拟：`TEST_DATABASE_URL=postgresql://localhost:5999/nope uv run pytest tests/integration -q` → `17 skipped`。

**测试是封闭的**：`tests/conftest.py` 的 autouse fixture 让所有用例不读仓库根目录的 `.env`、也不受 shell 里 `LLM_PROVIDER` / `*_API_KEY` 等变量的影响。所以"先配好 key 再跑 pytest"和"没配 key 就跑 pytest"结果一样。需要 `.env` 行为的用例（`tests/test_config.py`）自己写临时文件并显式传入路径。

### 2.2 每个测试文件证明了什么

| 文件 | 用例数 | 覆盖的主张 |
|---|---|---|
| `test_config.py` | 21 | 只校验激活的 provider；`.env` 空值回落默认；reasoning 档回退；未知 provider 报错；import 不报错 |
| `test_schemas.py` | 13 | `ScoredDimension.score ∈ [1,5]`、`verification_status` 只能是 verified / unverified、JSON list → tuple、str key → int |
| `test_logging_setup.py` | 13 | JSONL 一行一个 JSON；**字段名含 key 的永不写日志**；`state_changes` 列表只记长度；`GraphInterrupt` 不记为错误；重复配置幂等且不碰外部 handler |
| `test_llm.py` | 20 | 三家 provider 统一构造；default / reasoning 分档与回退；`LLM_THINKING` 只对声明了 `thinking_toggle` 的 provider 的 default 档生效；schema 失败重试到第 3 次；非 `ValidationError` 不重试；token 跨尝试累计 |
| `test_embedding.py` | 9 | 64 条分批；glm 传 `dimensions=1024`、siliconflow 不传；输出非 1024 维报错；本地模型缺依赖时提示 `--extra local-embedding` |
| `test_verify.py` | 11 | `[paper_id]` 提取按序去重；`rate` 分母约定；每个 (claim, paper_id) 一行；`quote` 取摘要前 280 字符；无效 id → `unverified`、quote 为 None |
| `test_s2.py` | 21 | `source_tier` 规则（DOI 无 arXiv → B，arXiv → D，其余 C）；缺字段行跳过；`/paper/search` 按 100 条分页；1 req/s 限速；**429 单独 8 次带抖动的指数退避（可精确断言序列）、尊重 `Retry-After`**；5xx / 网络错误 3 次；其他 4xx 不重试；无 key 耗尽时错误附申请提示；日志带 `attempt` / `next_retry_in_s` |
| `test_pagerank.py` / `test_cluster.py` | 6 / 12 | 边方向（citing → cited）影响分数；Top-k 稳定排序；k 公式 `max(3, n//8)` 与 `min(k, n)` 钳制；轮廓系数选 k；`random_state=42` 确定性；**n=0 / n=1 / n=2 不抛异常** |
| `test_repository_memory.py` | 10 | `save_papers` 返回缺当前模型向量的 id（切换 provider 后重算）；跨会话 upsert 只存一份；最近邻按余弦排序 |
| `integration/test_db.py` | 4 | `init_db` 幂等（调两次不报错）；五张业务表 + `checkpoints` 存在；`vector(1024)` 写读往返；UUID 主键 |
| `integration/test_repository_pg.py` | 11 | **同一组断言函数跑在 PostgresRepository 上**，并与内存实现的最近邻结果一致（容差 1e-5） |
| `test_intent_node.py` / `test_hil_nodes.py` | 3 / 4 | 意图节点返回卡 + 审计记录；prompt 明确禁止布尔检索语法；**真 LangGraph + MemorySaver**：`interrupt()` 后 `get_state().tasks[0].interrupts` 存在，`Command(resume={"decision": "edit", ...})` 后卡被替换；approve 保持原卡 |
| `test_retrieval_node.py` | 9 | **`year=None` 与空摘要被剔除**；`embedding_model` 不匹配的旧行被重新 embed；引用边只保留两端都在集内的；< 10 篇放宽年份重搜；**S2 返回空列表 → 0 篇 + warning，不抛异常** |
| `test_landscape_node.py` | 13 | 聚类命名写回 repo；PageRank hub 进 landmarks；饱和度三档；**2 篇文献不抛异常**；0 篇返回空视图 + warning |
| `test_path_gen_node.py` | 10 | **先验证再裁剪**（被去重 / 截断的路径也留下证据行）；不在检索集的 id → `unverified`；LLM 给的 novelty 被最近邻公式覆盖；近似去重；不足补一批；超 5 取前 5；id 重编号 |
| `test_compare_node.py` | 7 | 加权公式精确到 `0.25·n + 0.30·f + 0.25·i + 0.20·(6−r)`；按加权降序；冲突路径四维 confidence × 0.7；冲突说明里的引用经验证写 evidence；LLM 漏评的路径补默认值不崩 |
| `test_report_render.py` / `test_report_node.py` | 6 / 5 | 六个章节齐全；**unverified 行带可见标记 `⚠️ unverified`**；证据表行数 == evidence 条数；落盘 `<sid>.md`；节点结束时 status = completed |
| `test_build_graph.py` | 4 | **全 fake 端到端**：两个 HIL 点都走 `Command(resume)`，终态 paths 3–5 条、evidence 覆盖三个 stage、报告文件存在；edit 改检索式后 S2 收到新 query；checkpoint 历史有且仅有一个根；**state 里只有 ID，没有论文正文** |
| `test_cli.py` | 19 | 输入校验（空想法重问；`0` / `1,2,3` / `9` / `1,1` / 非数字全部拒绝并重新提示）；`hil_interrupt` / `hil_resume` 成对；**`--resume` 从中断点续跑且 `intent_node` 只执行一次**；restart → failed；`LLMSchemaError` → status failed、退出码 1、无 traceback；`--list`；配置错误在连 PG 之前返回 1 |
| `test_metrics.py` / `test_run_eval.py` | 9 / 3 | 每个指标的精确值（含分母为空的约定）；3 个 case 全跑完并落盘；**单 case 异常 → `task_completion=0` 并继续**；注入 graph_factory 时不 import cli |
| `integration/test_graph_pg.py` | 2 | **真 PostgresSaver：跑到 HIL-1 中断 → 关闭连接 → 新开连接 → resume 到完成**；真 pgvector 最近邻（自身向量相似度 ≈ 1.0） |
| `test_openalex.py` / `test_paper_source.py` | 15 / 9 | OpenAlex 倒排摘要重组、`ids.arxiv` / DOI / venue 映射、tier 规则与 S2 一致、cursor 分页、50 个一批的 OR 过滤、429 退避 / `Retry-After` / 4xx 不重试；**选源三分支与 fallback 粒度是会话**（主源失败后后续 search / references 都走备份源，非 SourceError 不切换）；retrieval 节点切换时写 warning |

### 2.3 如果只看五个测试

| 想确认… | 看这个 |
|---|---|
| checkpoint 持久化是真的（DoD 1 的 `--resume` 主张） | `integration/test_graph_pg.py::test_pg_checkpoint_survives_reconnect_and_resumes` |
| 编造的引用会被拦下并标注（反目标 1） | `test_path_gen_node.py::test_path_gen_marks_unverified_citation`、`test_report_render.py::test_render_marks_unverified` |
| S2 空结果不会让流程崩溃（反目标 2） | `test_retrieval_node.py::test_retrieval_s2_empty_result` |
| HIL 是真阻塞且能改意图（反目标 3） | `test_hil_nodes.py::test_hil_intent_interrupts_and_applies_edit` |
| 路径数一定在 3–5（反目标 4） | `test_build_graph.py::test_e2e_happy_path_with_fakes`、`test_path_gen_node.py::test_path_gen_top5_by_novelty` |

## 3. 第二层：真实 demo 会话（DoD 1、2）

需要 `.env` 里激活的 provider 有真实 key（见 README "配置 .env"）。

```bash
uv run topic-agent
```

按下面走一遍，每步都有可观察的结果：

| 步骤 | 你输入 | 你应看到 | 证明 |
|---|---|---|---|
| 启动 | — | `会话 ID：<32 位 hex>`，然后依次问研究想法 / 领域 / 时间约束 / 资源约束 | 会话行已写入 `sessions` 表 |
| 意图卡 | `e` | 五个字段逐个提示，方括号里是当前值，直接回车保留 | HIL-1 可修改 |
| 修改检索式 | 把 `检索式` 改成别的英文串，其余回车，最后 `a` | 打印修改后的意图卡（检索式已变），流程继续 | **DoD 2：流程按修改后的检索式执行** |
| 检索与全景 | — | `检索到 N 篇`、`全景：K 个主题簇` | S2 真实返回；N 通常在 30–150 |
| 对比矩阵 | — | 按加权分降序的 3–5 条路径，含新颖度 / 可行性 / 影响 / 风险 | 反目标 4 |
| 选择路径 | `1,3` | 报告生成 | **DoD 2：HIL-3 选 2 条** |
| 结束 | — | `报告已生成：reports/<sid>.md` | 退出码 0 |

可以故意输错看校验：矩阵处输 `9` 或 `1,2,3` 会被拒绝并重新提示，不会放行也不会崩。

**会话结束后核对：**

```bash
SID=<上面打印的会话 ID>
uv run topic-agent --list                                   # 该会话 status 为 completed
ls reports/$SID.md logs/$SID.jsonl                          # 两个文件都存在
grep "^## " reports/$SID.md                                 # 六个章节：意图卡 / 方向全景 / 候选路径对比 / 选中路径深度分析 / 证据表 / 局限性说明
grep -c "^### [0-9]\. " reports/$SID.md                     # == 2（选了两条路径）
grep -c '^| [0-9] | P' reports/$SID.md                      # 候选路径数，3–5
grep "共 .* 条 (claim, paper_id)" reports/$SID.md           # 证据汇总：verified X 条，unverified Y 条
grep -c '| ⚠️ unverified |' reports/$SID.md                 # unverified 证据行数；> 0 时每行都应有可见标记（DoD 5）
```

> `grep -c "⚠️ unverified"` 会把图例和局限性声明里的两处说明文字也数进去，数**行**要用上面的表格单元格模式 `| ⚠️ unverified |`。

## 4. 第三层：中断与续跑（DoD 1 的 checkpoint 主张）

这是最容易被"做假"的一条——只有真的把 state 写进 PostgreSQL 并在另一个进程里读回来，才算成立。

```bash
uv run topic-agent                              # 输完研究想法，在意图卡的 [a/e/r] 提示符处按 Ctrl-C
# 预期：stderr 提示 "已中断，稍后可用 uv run topic-agent --resume <sid> 继续"，退出码 130
uv run topic-agent --list                       # 该会话 status 为 awaiting_intent，不是 failed、也不是 completed
uv run topic-agent --resume $SID                # 不再问研究想法，直接回到意图卡提示符 → 输 a → 矩阵处输 1
uv run topic-agent --list                       # status 变为 completed
uv run topic-agent --resume $SID                # 输出 "会话已完成，报告：…"，不重跑
```

**证明"续跑没有从头重来"**：意图节点只在第一次进程里跑过一次。

```bash
jq -r 'select(.event=="node_start" and .node=="intent_node") | .event' logs/$SID.jsonl | wc -l   # 预期 1
jq -c 'select(.event=="session_resume")' logs/$SID.jsonl                                         # 恰好 1 条，status 为 awaiting_intent
```

对应自动化测试：`test_cli.py::test_main_resume_after_interrupt_completes`（fake 图 + MemorySaver）和 `integration/test_graph_pg.py`（真 PostgresSaver，连接关闭重开）。

## 5. 第四层：评估（DoD 4）

```bash
uv run eval
```

对 `src/topic_agent/eval/golden/` 的 3 个 case（幻觉检测 / 参数高效微调 / 多模态幻觉）各跑一遍完整流程：HIL 自动 approve、自动选加权分最高的 1 条。输出 Markdown 表格到终端，并写入 `eval/results/<UTC 时间戳>.md`（文件头含 provider / model / reasoning model）。

**怎么读指标表**（定义见 spec §4.8）：

| 指标 | 含义 | 门槛 |
|---|---|---|
| `task_completion` | 6 个 Stage 产出齐全 | 3 个 case 都为 1.0 |
| `citation_verify_rate` | verified 的 (claim, paper_id) 对 / 全部对 | **≥ 0.95** |
| `hallucination_rate` | 含 ≥ 1 个无效引用的 claim / 全部 claim | **≤ 0.05** |
| `claim_support_rate` | 含 ≥ 1 个 `[paper_id]` 的 claim / 全部 claim | ≥ 0.90 |
| `json_schema_validity` | 一次通过 schema 的 LLM 调用比例 | ≥ 0.90 |
| `path_count` / `path_distinctness` | 候选路径数 / 路径间最小余弦距离 | 3–5 / ≥ 0.3 |
| `concept_coverage` / `must_find_recall` | 意图卡覆盖 golden 关键概念 / 检索集命中必找标题关键词 | ≥ 0.75 / ≥ 0.5 |
| `retrieved_paper_count`、`latency_total_s`、`llm_call_count`、`provider`、`model` | 记录项 | — |

**判定**：只看加粗的两条硬门槛；其余指标如实记录。某个 case 中途抛异常不会中断评估，该行会是 `task_completion = 0.0` 并带 `error` 字段——看到这种行先查 `logs/eval-<case_id>-*.jsonl` 里的 `node_error` / `session_failed`。

不达标时按 spec §4.8 处理：**如实保留结果，不改门槛**；允许一轮 prompt 措辞调整后重跑一次，两次结果都保留在 `eval/results/`。

## 6. 日志核对（DoD 8）

每个会话一个 `logs/<sid>.jsonl`，一行一个 JSON 事件。通用字段：`ts`、`level`、`session_id`、`event`。

```bash
# 全部事件类型及次数
jq -r '.event' logs/$SID.jsonl | sort | uniq -c | sort -rn

# 一次完整会话应出现的类型（spec §4.10）
# session_start  node_start  node_end  hil_interrupt  hil_resume
# llm_call_start  llm_call_end  embedding_call  s2_call  verify  session_end
# （--resume 的会话多一条 session_resume；评估会话有 eval_case_start / eval_case_end）

# node_end 带 state 变化摘要（列表只记长度）
jq -c 'select(.event=="node_end" and .node=="retrieval_node") | {node, duration_ms, state_changes}' logs/$SID.jsonl
# → {"node":"retrieval_node","duration_ms":1234,"state_changes":{"retrieved_paper_ids":{"from":"None","to":143},...}}

# 每次 LLM 调用有延迟与 token 用量
jq -c 'select(.event=="llm_call_end") | {node, latency_ms, usage, schema_valid}' logs/$SID.jsonl

# 每个阶段的引用验证结果
jq -c 'select(.event=="verify") | {stage, n_citations, n_valid, n_invalid, invalid_ids}' logs/$SID.jsonl

# 日志里不得出现 API key（字段名含 key 的一律不写）
grep -c '"api_key"' logs/$SID.jsonl        # 预期 0
grep -c '<你 key 的前 8 位>' logs/$SID.jsonl  # 预期 0
```

两个容易误判的地方：

- **`node_start` 比 `node_end` 多 2 条是正常的**。LangGraph 在 resume 时会从头重新执行 HIL 节点，到 `interrupt()` 处直接返回，所以 `hil_intent_node` / `hil_path_node` 各多一次 `node_start`。
- **HIL 中断不是错误**。`interrupt()` 以 `GraphInterrupt` 异常穿出节点，`@logged_node` 对它放行不记 `node_error`；中断与恢复由 CLI 记为 `hil_interrupt` / `hil_resume`。看到 `node_error` 就是真的出错了。

控制台同时输出人类可读的单行摘要（`[INFO] retrieval_node node_end (1234ms) ...`）；`LOG_LEVEL=DEBUG` 会额外记录完整 prompt 与响应（各截断至 4000 字符）。

## 7. DoD 逐条核对表

| # | spec §7 的要求 | 怎么验证 | 自动化证据 | 真实运行 |
|---|---|---|---|---|
| 1 | `uv run topic-agent` 在本机 PG 上跑通，产出 `reports/<id>.md` | §3 走一遍；`ls reports/$SID.md` | `test_cli.py::test_main_full_run_with_fakes`、`integration/test_graph_pg.py` | 待填 |
| 2 | HIL-1 选 `e` 修改后按修改后检索式执行；HIL-3 选 2 条后报告含 2 条 | §3；`grep -c "^### [0-9]\. " reports/$SID.md` == 2 | `test_build_graph.py::test_e2e_intent_edit_changes_search_query`、`test_hil_nodes.py` | 待填 |
| 3 | `uv run pytest` 全绿，不依赖网络与 API key | §2.1；停 PG 再跑一次 | 270 passed / 17 skipped | — |
| 4 | `uv run eval` 输出指标表，`citation_verify_rate ≥ 0.95`、`hallucination_rate ≤ 0.05` | §5 | `test_metrics.py`、`test_run_eval.py`（fake 下指标计算正确） | 待填 |
| 5 | 报告中每个 `unverified` 引用都有可见标注 | `grep -c '\| ⚠️ unverified \|' reports/$SID.md` 与证据汇总行的 unverified 数一致 | `test_report_render.py::test_render_marks_unverified` | 待填 |
| 6 | 评估者按 README 从 clone 到跑通三步无需额外说明；无 PG 时集成测试 skip | 换一台机器按 README 走；§2.1 停 PG | `tests/conftest.py::pg_dsn` | 待填 |
| 7 | `docs/sample/` 含真实运行的报告样例与评估指标表 | `ls docs/sample/` | — | 待填 |
| 8 | 每个会话产生 `logs/<sid>.jsonl`，含 §4.10 全部事件；`node_end` 有 state 变化；`llm_call_end` 有 token 与延迟 | §6 | `test_logging_setup.py`、`test_cli.py::test_run_graph_logs_hil_events` | 待填 |

"待填"列在真实运行后补上实际观察结果与 `docs/sample/` 的文件名。

## 8. 反目标核对

spec §2 列了五条"技术上跑通也算失败"的反目标，每条都有对应的拦截点：

| 反目标 | 拦截点 | 怎么验证 |
|---|---|---|
| 报告里出现未标注的无效 `paper_id` | `verify.build_evidence`：每个 `[paper_id]` 对照本次会话 `session_papers`，不在其中即 `unverified`；`path_gen` 先验证再裁剪；模板对 unverified 行输出 `⚠️ unverified` | `test_path_gen_node.py::test_path_gen_marks_unverified_citation`、`test_report_render.py::test_render_marks_unverified`；真实报告里 `grep '\| ⚠️ unverified \|'` 的行数 == 汇总行的 unverified 数 |
| S2 空结果或超时时崩溃 | `S2Client` 429 / 5xx / 网络错误指数退避，重试耗尽抛 `S2Error`；`retrieval` 对空结果返回 0 篇 + warning 继续；`run_graph` 捕获异常置 `failed` 并以退出码 1 结束，不吐 traceback | `test_retrieval_node.py::test_retrieval_s2_empty_result`、`test_retrieval_warns_when_still_too_few`、`test_cli.py::test_main_marks_session_failed_on_llm_schema_error` |
| HIL 不是真阻塞 | `hil_intent` / `hil_path` 用 LangGraph `interrupt()`，CLI 在 `get_state().tasks[*].interrupts` 处真的停下来等 `input()` | §3 在提示符处不输入，流程不会前进；§4 Ctrl-C 后状态停在 `awaiting_*` |
| 路径少于 3 条或多于 5 条 | `path_gen`：不足补一批、仍不足带 warning 继续、超 5 按新颖度取前 5 | `test_path_gen_node.py` 的 `refills_when_under_three` / `top5_by_novelty`；`compute_metrics` 的 `path_count` |
| 加回 Web 层 / Neo4j / 多源检索 | 代码里没有：引用图用 NetworkX，文献只从 S2，交互只有 CLI | `grep -rn "import neo4j\|from neo4j\|fastapi\|openalex\|arxiv.org" src/` 为空（`arxiv_id` 只是 S2 的元数据字段，不算数据源） |

## 9. 常见问题

| 现象 | 原因 | 处理 |
|---|---|---|
| `createdb: command not found` | `postgresql@18` 是 keg-only，不在 PATH | 用 `"$(brew --prefix postgresql@18)/bin/createdb"`（README 用的是这种写法） |
| `CREATE EXTENSION vector` 报 "extension is not available" | 装的是 `postgresql@17`，而 Homebrew 的 pgvector 只编译 @18 / @19 | `brew install postgresql@18 pgvector`，详见 spec §8 |
| `uv run topic-agent` 报 `配置校验失败：…未配置 …_API_KEY` | `.env` 没填激活 provider 的 key | 按 README "配置 .env" 填；只校验激活的那一家 |
| `psycopg.OperationalError: connection refused` | PG 服务没启动 | `brew services start postgresql@18`；`pytest` 不受影响（集成测试会 skip） |
| `relation "sessions" does not exist` | 库建了但从未初始化 | 不需要手动建表：任何入口（`topic-agent` / `--resume` / `--list` / `eval` / 集成测试）启动时都会调 `init_db()` 幂等建表 |
| 检索很慢 / 日志里一串 `status=429` | S2 无 key 时走全局共享限流池，饱和时 429 是常态（实测单次成功率约 40%） | 正常：客户端对 429 单独给 8 次带抖动的指数退避（1s→6s，单请求最长约 1 分钟），实测常在第 2–5 次成功；`s2_call` 的 `attempt` / `next_retry_in_s` 可看进度。配 `S2_API_KEY` 可获独立配额 |
| 日志出现 `source_fallback`，报告 warnings 含"已切换到 openalex 备份源" | 有 S2 key 时 S2 主源失败，整会话切到 OpenAlex | 正常的降级路径；拿到 key 后 S2 恢复则自动用回主源。两者 ID 体系不同，同一会话不会混用 |
| `会话失败：S2Error('S2 /paper/search 返回 429，已重试 8 次')` | 只在 `DATA_SOURCE=s2` 显式指定时出现（该模式下没有备份源） | 去掉 `DATA_SOURCE=s2` 让它自动回退；或申请免费 S2 key。这是设计好的干净失败（会话标 failed、无半成品报告），`--resume` 可续跑 |
| 评估表某行 `task_completion = 0.0` 且有 `error` | 该 case 中途异常，评估未中断 | 查 `logs/eval-<case_id>-*.jsonl` 里的 `node_error` / `session_failed`，修 prompt 后按 spec §4.8 重跑一次 |
| `--resume` 提示会话不存在 | id 复制错，或用了另一个数据库 | `uv run topic-agent --list` 核对；`DATABASE_URL` 要和创建会话时一致 |
