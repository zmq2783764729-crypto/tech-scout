# 个人技术研究助手：项目设计大纲

版本：v0.1 · 2026-12-08

## 1. 项目定位与规模

面向个人开发者的多 Agent + RAG 研究助手。用户提供一个技术问题，系统从本地技术资料中查找证据，分头研究、审核并生成带引用的 Markdown 报告。

典型问题：

> 我准备做一个个人 API 项目，请根据上传的技术资料，比较 FastAPI 与 Django 在开发效率、异步任务和部署维护方面的取舍，并说明哪些结论取决于版本或项目条件。

规模约束：

- 1 名开发者、1 个用户、1 个本地知识库，先准备 10～30 份技术资料。
- 4 种 Agent 角色；Researcher 按子任务运行多个实例，不为每项技术新增一类 Agent。
- 默认拆成 3 个子任务，最多 5 个；研究并发数固定不超过 3。
- 审核后默认最多补查 1 轮，配置上限 2 轮；到达上限后必须结束并说明缺口。
- 一个模型服务、一个 Embedding 服务；通过 API 使用，不要求训练模型或购买 GPU。
- 整个项目的自写代码控制在 **2000 行以内**，包含 Agent、RAG、后端、测试和配置；依赖、虚拟环境及设计文档不计入。
- 先用 CLI / Python 脚本调试 Agent，再接入最小 HTTP 接口。

第一版完成标准：输入问题 → 读取本地资料 → 规划 → 并行研究 → 审核 → 输出报告。第一版不接实时网页搜索，不需要前端、账号系统、消息队列或独立数据库服务。

## 2. 分工

| 范围 | 主要负责人 | 当前交付 |
| --- | --- | --- |
| Agent 角色、提示词、编排 | 你 | 接口与 TODO，后续由你实现 |
| RAG 各步骤、引用与证据 | 你 | 分步骤目录、统一数据结构与接口 |
| 后端、后续页面与任务接口 | Codex 协助 | 最小 FastAPI 骨架 |
| 评估数据、效果比较、文档 | 共同 | 本文规定评估方法与验收点 |

第一轮优先实现 Agent。后端只负责接收请求、校验参数和调用统一入口。

## 3. 技术方案

| 部分 | 选择 | 范围 |
| --- | --- | --- |
| 语言 | Python 3.11+ | 前后端调用层与 Agent 统一语言 |
| 数据结构 | Pydantic | 校验计划、证据、审核意见和报告 |
| Agent 编排 | LangGraph | 只用小型状态图、条件分支；研究节点内用 asyncio 并发 |
| 模型调用 | 一个 LLM API 适配器 | 先做结构化输出和有限重试 |
| Embedding | 一个 Embedding API 适配器 | 文档、查询使用相同模型与维度 |
| 向量索引 | Chroma 本地持久化 | 本地目录保存索引，省去单独部署向量数据库 |
| 文档格式 | 第一版 TXT / Markdown | 第二阶段才加入 PDF |
| 后端 | FastAPI + Uvicorn | 健康检查与研究入口 |
| 输出 | Markdown | 引用、来源、适用条件、限制说明 |

当前安装配置只包含后端所需的 FastAPI、Pydantic、Uvicorn 和测试用 httpx。LangGraph、Chroma 等依赖在对应模块开始实现时加入，骨架启动不依赖这些模块。

## 4. 目录设计

按“后端 / Agent”分层，再按 Agent 角色分文件夹。

**RAG 拆成共享实现和角色策略两层：** 文档解析、分块、Embedding、索引和召回共用一份；研究员与审核员的 `rag/` 保存自己的查询策略。规划者消费用户问题，作者消费已核验结果，第一版无需独立 RAG 目录。

```text
Mult_Agent/
├── docs/
│   └── project_design.md         # 本设计文档
├── backend/                      # 后端简单骨架
│   ├── main.py                   # FastAPI 应用入口
│   ├── router/                   # 研究、认证、会话、知识库与论文接口
│   └── services.py               # 调用 Agent 的连接层
├── agent/                        # Agent 与共享 RAG
│   ├── schemas.py                # 跨 Agent 数据协议
│   ├── llm.py                    # 一个模型适配接口
│   ├── orchestrator.py           # 编排入口、状态流转和轮次限制
│   ├── planner/
│   │   ├── agent.py              # 研究目标、子任务、提纲
│   │   └── prompts.py
│   ├── researcher/
│   │   ├── agent.py              # 检索、证据整理、研究发现
│   │   ├── prompts.py
│   │   └── rag/query.py           # 查询改写与去重
│   ├── reviewer/
│   │   ├── agent.py              # 证据、引用、覆盖度核验
│   │   ├── prompts.py
│   │   └── rag/query.py           # 独立核验查询
│   ├── writer/
│   │   ├── agent.py              # 生成带引用的 Markdown
│   │   └── prompts.py
│   ├── rag/                      # 共享 RAG 流水线
│   │   ├── pipeline.py           # ingest / retrieve 统一入口
│   │   ├── loading/loader.py      # 资料加载和来源定位
│   │   ├── chunking/splitter.py   # 文本分块
│   │   ├── embedding/embedder.py  # 向量化
│   │   ├── storage/vector_store.py # 本地索引存取
│   │   ├── retrieval/retriever.py # 召回、去重、后续融合
│   │   └── reranking/reranker.py  # 第二阶段可选重排
│   └── tools/web_search.py        # 第二阶段可选网页搜索
├── data/
│   ├── raw/                      # 本地技术资料
│   ├── index/                    # 生成的索引
│   └── reports/                  # 生成的报告
├── tests/test_backend.py         # 骨架 API 检查
├── pyproject.toml
└── README.md
```

每个 Agent 保留 `agent.py + prompts.py` 即可。先不为它们分别增加 model、service、repository 等重复分层。

## 5. 整体流程

```mermaid
flowchart TD
    U[用户问题和知识库] --> P[Planner：拆解研究任务]
    P --> R[Researcher：最多 3 路并行]
    K[(共享 RAG 索引)] --> R
    R --> V[Reviewer：核验证据和覆盖度]
    K --> V
    V -->|通过| W[Writer：生成报告]
    V -->|有缺口且未达上限| R
    V -->|达到上限或无法补足| W
    W --> O[带引用的报告与限制说明]
```

导入资料与研究请求分开：

```text
导入：资料 → 加载 → 分块 → Embedding → 本地索引
研究：问题 → 多 Agent → 查询现有索引 → 证据 → 报告
```

资料只需在导入或更新时建立索引。每个 Agent 调用、每次研究请求都复用同一知识库。

## 6. Agent 详细设计

### 6.1 Planner：研究规划者

输入：`ResearchRequest`。

输出：`ResearchPlan`，包含 objective、tasks、outline。

职责与实现顺序：

1. 提取技术对象、研究目的、版本条件和比较维度。
2. 将问题拆成 2～3 个可独立调查的任务，受请求中的任务上限约束。
3. 每个任务给出唯一 `task_id`、调查问题与初始查询词。
4. 给出简短报告提纲。
5. 使用结构化输出，解析失败最多重试 1 次。

示例任务：

| task_id | topic | 调查内容 |
| --- | --- | --- |
| T1 | 开发效率 | 项目结构、常见能力与需要补充的组件 |
| T2 | 异步与后台任务 | 请求处理、后台任务边界与额外依赖 |
| T3 | 部署维护 | 部署方式、运行条件和个人维护成本 |

验收：任务数量受限、ID 唯一、覆盖用户问题；规划阶段不提前编造技术结论。

### 6.2 Researcher：研究员

输入：单个 `ResearchTask`，以及绑定当前知识库的 `RAGPipeline`。

输出：`ResearchResult`，包含 findings、evidence、missing_information。

一次调用的流程：

1. 在 `researcher/rag/query.py` 中整理 1～3 条查询。
2. 调用共享 RAG，第一版每条查询取 Top-5。
3. 按 `chunk_id` 去重，只将相关原文与来源交给模型。
4. 生成结构化发现，每条 claim 绑定实际存在的 evidence_id。
5. 对无资料、版本不明、资料冲突的维度记录缺口。
6. 后续补查时围绕 Reviewer 指出的具体缺口重新检索。

同一个 `ResearcherAgent` 类处理不同技术或维度。并行时每个任务使用独立输入与局部结果，通过返回值汇总，避免多个任务同时修改共享列表。

验收：引用均来自本次结果；空检索可返回“无发现 + 缺口”；返回值包含原文，便于审核和展示。

### 6.3 Reviewer：审核员

输入：`ResearchPlan + list[ResearchResult]`。

输出：`ReviewFeedback`。

先用代码检查：

- task_id 是否属于计划，有无失败或缺失的任务。
- finding 引用的 evidence_id 是否在证据表中。
- 证据有没有 source、locator、原文。
- retry_task_ids 是否都是已知任务；未知 ID 不直接执行。

再用模型检查：

- 证据是否支持对应结论，是否遗漏限定条件。
- 比较是否混用了不同版本、运行条件或统计口径。
- 用户关注的维度是否覆盖。
- 对关键争议可构造独立核验查询，复用共享索引。

输出含义：

| decision | 含义 | 后续动作 |
| --- | --- | --- |
| pass | 当前证据足以生成报告 | 进入 Writer |
| research_again | 存在可通过补查解决的缺口 | 未达上限则重做指定任务 |
| insufficient | 当前资料无法支撑完整结论 | 生成明确说明缺口的报告 |

验收：审核意见能落实到具体问题和 task_id；补查有硬上限，不能无限循环。

### 6.4 Writer：报告作者

输入：用户请求、研究计划、最新研究结果、审核意见。

输出：`ResearchReport`。

固定报告结构：

1. 研究问题和资料范围。
2. 主要结论与适用条件。
3. 技术对比表。
4. 各维度的证据与解释。
5. 分歧、证据不足和待验证问题。
6. 引用清单：证据 ID、文件名 / URL、章节 / 行号 / 页码。

实现要求：模型负责组织表达，代码校验引用标记是否都能映射到证据。第一版可以采用约定的 `[证据ID]` 格式，使用简单解析器即可。

如果审核要求补查，但轮次已用完，报告状态为 `insufficient_evidence`，并保留未解决问题。作者消费现有证据，不在写作阶段自行增加未经审核的技术事实。

验收：引用可追溯、结构完整、不会将不确定结论改写成确定结论。

## 7. 共享 RAG 详细设计

逐步实现方法、代码示例和每一步的验收方式见 [RAG 实现教程](rag_implementation.md)。

### 7.1 加载：loading/loader.py

- 第一版读取 UTF-8 TXT / Markdown，保留文件路径与行号范围。
- 每份资料带来源标识；导入时由你维护资料标题和版本信息，写入可检索内容或元数据。
- 第二阶段支持 PDF，按页解析，locator 保留页码。
- 技术资料优先选官方文档和自己整理的笔记。

输出：`list[Document]`。

### 7.2 分块：chunking/splitter.py

- 第一版用字符分块，起始参数为 600 字符、重叠 100 字符。
- 参数只是实验起点，应通过检索集比较后再调整。
- 每块保留原始来源与位置，给出稳定且唯一的 chunk_id。
- 第二阶段优先改为按标题 / 段落分块，并避免把代码块切碎。

输出：`list[Chunk]`。

### 7.3 向量化：embedding/embedder.py

- 只实现一个 Embedding API 适配器。
- 文档批量向量化；查询复用相同模型和处理方式。
- 校验返回数量、维度一致性、空文本与服务错误。
- 索引记录模型名称和维度；更换模型时重建索引。

输出：与输入文本一一对应的向量列表。

### 7.4 存储：storage/vector_store.py

- Chroma 本地持久化到 `data/index/default/`。
- 保存文本、source、locator 和 chunk_id。
- 相同资料重复导入采用稳定 ID 的 upsert，避免重复块不断增长。
- 第一版只支持 default 知识库；后续再把 knowledge_base_id 映射到受控的集合或目录。

输出：入库结果；按向量查询时返回原文证据。

### 7.5 召回：retrieval/retriever.py

- 第一版只做向量 Top-K，先建立可测的基线。
- 同一证据在不同研究任务中保持相同身份标识，防止合并后引用碰撞。
- 第二阶段加入关键词召回，改善技术名、配置项、错误码等精确匹配。
- 两路召回用 RRF 融合；不同检索器的原始分数不直接相加。
- 去重后再交给可选重排器。

输出：带原文、来源与唯一 evidence_id 的候选证据。

### 7.6 重排：reranking/reranker.py

- 第二阶段可选能力，第一版不启用。
- 只对已召回候选排序，返回较小的 Top-N。
- 使用一个 Rerank API 或一个现成模型，不训练模型。
- 重排不能增加原始候选中不存在的文档或事实。

### 7.7 流水线：rag/pipeline.py

对上层只提供两个方法：

```python
async def ingest(path: Path) -> int: ...
async def retrieve(query: str, top_k: int = 5) -> list[Evidence]: ...
```

`ingest` 串联加载、分块、向量化和索引写入；`retrieve` 串联查询向量化、召回、去重和可选重排。上层 Agent 通过这两个入口工作，避免各自拼装底层实现。

## 8. 数据与状态协议

所有协议已放在 `agent/schemas.py`。

| 结构 | 作用 |
| --- | --- |
| ResearchRequest | 用户问题、知识库、任务数与审核轮次限制 |
| ResearchTask / ResearchPlan | 唯一任务 ID、调查问题、查询词与提纲 |
| Document / Chunk | 原始文本和带定位的文本块 |
| Evidence | 在研究结果中可引用的原文块 |
| Finding | 一个结论以及支持它的证据 ID |
| ResearchResult | 单个研究任务的发现、证据和缺口 |
| ReviewFeedback | 是否通过、补查任务、缺失点 |
| ResearchReport | Markdown 报告、证据清单、状态与限制 |

编排器内部状态只需 request、plan、results、review、review_round、report。初期直接用 TypedDict 表达，不增加事件总线或大型运行时。

关键约束写在代码里：

- 校验计划任务数，并在执行前限制最大并发。
- 计划生成失败时结束任务；单个研究任务失败时记录缺口，让其他任务继续。
- 每次补查只替换对应 task_id 的结果；不要将旧结果无限追加。
- 引用基于统一证据注册表去重，生成全局唯一 ID。
- 到达审核轮次上限后进入报告阶段，不能继续循环。
- 完全没有证据时返回不足状态，报告说明资料缺口。

## 9. 后端简单框架

当前只做两个接口：

| 接口 | 当前行为 |
| --- | --- |
| GET /health | 返回服务存活状态 |
| POST /api/chats/{conversation_id}/research | 验证登录和会话归属，调用 ResearchService → run_research |

`run_research` 还未实现，因此目前研究接口返回 HTTP 501，错误码 `AGENT_NOT_IMPLEMENTED`。这表示骨架已接通，真实业务尚待编写。

Agent 可以单独调试，后端不负责规划、检索或提示词。

等 Agent 闭环稳定后再增加：

1. 任务提交与 task_id。
2. 状态查询和 SSE 进度。
3. 文档上传与导入入口。
4. 简单任务历史页面。

这些暂不实现；后续扩展时继续按个人项目规模取舍功能。

## 10. 项目代码规模

第一版整个项目的自写代码控制在 2000 行以内。Agent 与 RAG 为主要部分，后端只保留必要接口，测试只覆盖关键行为。

通过共用 RAG 基础能力、限制角色数量和按需实现功能来控制规模。优先完成本地资料研究闭环，再根据剩余规模决定是否加入网页搜索、重排和页面。

## 11. 推荐开发顺序与验收

| 里程碑 | 你实现什么 | 可以观察到的结果 |
| --- | --- | --- |
| M1 本地检索 | loading → chunking → embedding → storage → retrieval | 给定问题能找到已知原文，显示文件和行号 |
| M2 单个研究员 | LLM 适配、Researcher、查询策略 | 输出带真实 evidence_id 的研究发现 |
| M3 多 Agent 闭环 | Planner → 并行 Researcher → Reviewer → Writer | 一个问题生成完整报告，引用有效 |
| M4 有界补查 | 审核缺口、定向重做、轮次上限 | 故意缺失资料时能够补查或说明不足 |
| M5 求职展示 | 检索评估、成本与时间记录、后端对接 | 有实测对比、报告案例与演示流程 |

M1～M4 是第一版核心。完成后再决定是否加入 PDF、混合召回、重排、网页搜索；每次只加一个能力并测量效果。

## 12. 评估设计

准备 20～30 个问题，至少包含：

- 单文档能回答的事实题。
- 需要两份以上资料才能回答的对比题。
- 带技术版本限定的问题。
- 知识库没有答案的问题。
- 资料互相矛盾的问题。

为检索问题标注正确文档或 chunk；为报告问题标注关键事实和应保留的限制条件。

记录以下指标：

| 指标 | 计算方式 |
| --- | --- |
| Recall@5 | 标注相关证据中，被 Top-5 找到的比例 |
| 引用有效率 | 能映射到真实证据 ID 的引用占比 |
| 证据支持率 | 抽查的结论中，确实被所引原文支持的占比 |
| 任务完成率 | 满足预设验收条件的问题占比 |
| 耗时与成本 | 每次运行的耗时、模型调用数与 Token 数 |

先比较同一个模型、同一份知识库下的“单 Agent + 同一检索工具”和“4 角色流程”。多 Agent 总 Token 可能更多，要同时报告质量、时间与成本，不预设它一定更好。

## 13. 当前状态

- 已创建：目录、Pydantic 协议、Agent 方法签名、提示词起点、RAG 分步骤接口和后端骨架。
- 待你实现：模型与 Embedding API 适配、资料加载 / 分块 / 索引 / 检索、4 个 Agent、编排闭环。
- 当前不会调用付费模型，不会生成假研究结果。

## 14. 后续阅读

- LangGraph Graph API：<https://docs.langchain.com/oss/python/langgraph/graph-api>，了解状态、节点和条件边。
- FastAPI 多文件应用：<https://fastapi.tiangolo.com/tutorial/bigger-applications/>，了解后端路由拆分。
- GPT Researcher：<https://github.com/assafelovic/gpt-researcher>，参考研究与证据组织方式；本项目范围以本文为准。
