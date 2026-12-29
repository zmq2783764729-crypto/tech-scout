# TechScout

**个人技术研究助手 · Multi-Agent × RAG × Tool Calling**

从本地技术资料、OpenAlex 收录的期刊论文和 arXiv 预印本中查找证据，通过规划、研究、审查与写作协作，生成附带原文引用的研究报告。

[快速开始](#快速开始) · [工作流程](#工作流程) · [评测结果](#评测结果) · [项目结构](#项目结构) · [文档](#文档)

## 能做什么

- **研究技术问题**：自动选择通用回答、快速 RAG、深入研究或澄清路线；复杂问题拆成子任务，审查发现缺口后定向补查。
- **管理本地知识库**：通过网页导入 PDF、Markdown 和 TXT，完成解析、分块、向量化与 Milvus 写入，展示导入状态和文本块数量。
- **搜索并导入论文**：默认通过 OpenAlex 检索期刊文章与综述，可切换至 arXiv。网页和 Researcher 都能查看期刊名与摘要，选择可获取的 PDF 导入私人知识库。
- **核对结论来源**：报告展示证据原文、文件来源、章节与 PDF 页码，支持复制和下载 Markdown。
- **配置不同角色模型**：Planner、Researcher、Reviewer、Writer 和通用回答节点可分别配置模型、服务地址及凭据。
- **查看实际工具调用**：统一注册通用和专用工具，网页展示调用角色、工具名称与执行状态；调用次数和补查轮次均有上限。

例如，导入 RAG 相关论文后，可以提出：

> 根据论文解释 RAG-Sequence 与 RAG-Token 的区别，并列出支持结论的原文。
>
> 比较资料中几种检索方案的适用场景，指出目前证据不足、需要补充验证的地方。

## 技术架构

| 层次 | 技术与实现 |
| --- | --- |
| 页面与 API | 原生 HTML / CSS / JavaScript、FastAPI、Uvicorn |
| Agent 编排 | LangGraph 状态图、异步子任务、有限轮次审查补查 |
| 模型接口 | OpenAI 兼容 Chat Completions、Tool Calling、角色独立模型配置 |
| 数据约束 | Pydantic 结构化输出、工具参数与角色权限校验、引用 ID 校验 |
| 文档处理 | Docling PDF 结构解析；递归字符、Markdown 标题、语义分块 |
| 检索链路 | Embedding API、Milvus COSINE 召回、Rerank API |
| 评测 | BEIR SciFact、AI2 QASPER、BM25 / Dense / RRF / Rerank 对照 |

### 工作流程

```mermaid
flowchart TD
    Q[用户问题] --> P[Planner 路由与任务规划]
    P -->|信息不足| C[返回澄清问题]
    P -->|日常与通用问题| D[Direct 通用回答]
    P -->|本地资料问答| R[Researcher 工具调用与回答]
    P -->|深入研究| T[Researcher 并发处理子任务]
    T --> V[Reviewer 审查证据与缺口]
    V -->|需要补查且未超限| T
    V -->|结束审查| W[Writer 汇总研究报告]
    D --> O[返回结果与运行记录]
    R --> O
    W --> O
```

深入研究使用四个 Agent 分工。快速 RAG 直接复用 Researcher；通用回答只使用通用工具。手动选择 `direct` 或 `rag` 时跳过 Planner，通用回答与澄清无需连接 Milvus。

Agent 通过结构化计划、研究结果和审查意见交接。工具由模型按需选择，角色顺序和补查上限由 LangGraph 与代码控制。

### RAG 流程

```mermaid
flowchart LR
    F[PDF / Markdown / TXT] --> L[加载与结构解析]
    L --> S[分块并保留来源位置]
    S --> E[Embedding API]
    E --> M[(Milvus)]
    Q[检索问题] --> QE[Query Embedding]
    QE --> M
    M --> K[召回 20 条候选]
    K --> RR[Rerank 筛选证据]
    RR --> A[回答与原文引用]
```

- **PDF**：Docling 解析阅读顺序、章节与表格，结构分块时保留页码与标题上下文；超长内容按 token 限长，默认过滤参考文献。
- **TXT / Markdown**：可选 `recursive`、`markdown`、`semantic` 三种策略，后续共用向量化与入库链路。
- **检索与引用**：Milvus 召回最多 20 条，重排后默认采用 Adaptive Top-K。根据相关性分差和每次检索 1,800 Token 的证据正文预算，最多返回 6 条。显式指定 `top_k` 时按固定条数返回。引用 ID 与原文由程序保存。
- **异常处理**：重排失败回退到向量顺序并提示；JSON 或业务校验失败最多纠正一次，避免无限循环。

### 统一工具

| 工具 | 用途 |
| --- | --- |
| `get_current_time` | 获取真实 UTC 与北京时间 |
| `read_evidence` | 按已有证据 ID 读取原文和来源 |
| `retrieve_knowledge` | 查询本地知识库，执行向量检索和重排 |
| `search_papers` | 检索 OpenAlex 期刊论文或 arXiv 预印本，返回论文信息和可尝试导入的 ID |
| `import_paper` | 下载选定论文，解析并写入知识库 |

工具在 [`agent/tools/registry.py`](agent/tools/registry.py) 中统一注册，按角色和联网开关开放。论文搜索摘要和导入成功记录不作为正文证据，导入后仍需检索全文。

每个 Agent 一次运行最多实际执行 4 个工具调用；深入研究最多并发 3 个子任务，整个请求共享 1 次论文导入尝试额度。更多细节见[路由、模型与工具说明](docs/routing_and_papers.md)。

## 评测结果

**Multi-Query 与 Adaptive Top-K**　将原问题和两条改写分别检索，按 RRF 融合后保留最多 20 条，用原问题重排，再动态选取证据。SciFact 的 Recall@3 从 78.99% 提升至 80.49%，QASPER 从 62.23% 变为 61.92%。多查询默认关闭。[两阶段对照结果与开关配置](docs/multi_query.md)

**Adaptive Top-K 对照实验**　同一份重排结果下，SciFact 动态方案平均选 3.19 条，覆盖率 81.36%，相比固定 Top4（81.16%）平均证据正文少用 22.26% Token。QASPER 动态方案平均选 5.05 条，与固定 Top5 的差异较小。[完整结果、成本与复现方法](docs/adaptive_topk.md)

下表记录此前固定 K 的检索评测。动态返回集合的覆盖率与固定 Recall@3 分开统计。

采用公开人工标注，分别检查相关论文检索与论文内证据检索。RRF 权重只用 SciFact train 的 40 道查询选择，测试阶段固定参数；逐题排序、错误、实际模型用量与代码快照均有保留。

| 测试任务 | 测试范围 | 纯向量 Recall@3 | Dense20 + Rerank Recall@3 |
| --- | --- | ---: | ---: |
| [BEIR SciFact](https://github.com/beir-cellar/beir) 相关论文检索 | 5,183 篇摘要，官方 test 全部 300 题 | 72.47% | **78.99%** |
| [AI2 QASPER](https://allenai.org/data/qasper) 论文内证据检索 | 87 篇论文正文，抽样 100 题中的 80 道有答案题 | 48.96% | **62.23%** |

**指标口径**：SciFact 的相关单位是论文，QASPER 是人工标注证据段落；Recall@3 为每题前 3 条结果覆盖的相关单位比例，再对题目取平均。两种任务分开报告，检索召回率不代表答案准确率。

本轮还完成了 100 次真实 Researcher 工具调用问答，以及 BM25、RRF 和不同重排候选预算的对照。混合检索在固定 20 个候选时没有稳定胜过当前方案，生产链路继续使用 Dense20 + Rerank。

QASPER 使用数据集提供的规范正文，属于抽样适配评测，不是完整官方排行榜成绩，也不验证 PDF 解析质量。答案审阅仍发现术语理解、数值单位和引用范围问题，详见[完整实测报告](docs/public_rag_evaluation_results.md)与[冻结方案](docs/public_rag_evaluation_plan.md)。

## 快速开始

以下命令在 **Windows PowerShell** 中执行。

### 1. 准备环境

- Python **3.11+**，本轮实测环境为 Python 3.12。
- 支持 **Chat Completions + Tool Calling** 的模型服务。
- Embedding 和 Rerank 服务；当前重排实现要求 `/reranks` 兼容接口。
- 已启动的 Milvus。默认连接 `http://localhost:19530`；已联调服务端 3.0.7、PyMilvus 3.0.4。Milvus 服务需要单独部署，Attu 可作为管理界面。

```powershell
git clone https://github.com/zmq2783764729-crypto/tech-scout.git
cd tech-scout

python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev,pdf]"
Copy-Item .env.example .env
```

`Copy-Item` 用于首次创建配置；已有 `.env` 时直接编辑，保留自己的凭据。

### 2. 配置模型与知识库

打开 `.env`，填写以下必需配置。完整模板见 [`.env.example`](.env.example)。

```dotenv
# 默认对话模型，需要支持 Tool Calling
LLM_BASE_URL=https://your-provider.example/v1
LLM_API_KEY=your-api-key
LLM_MODEL=your-chat-model

# Embedding 服务
EMBEDDING_BASE_URL=https://your-provider.example/v1
EMBEDDING_API_KEY=your-embedding-key
EMBEDDING_MODEL=your-embedding-model

# Rerank 服务，BASE_URL 按供应商接口填写
RERANK_BASE_URL=https://your-provider.example/v1
RERANK_API_KEY=your-rerank-key
RERANK_MODEL=your-rerank-model
# 默认开启。设为 false 可将未指定数量的检索恢复为固定 Top3。
RAG_ADAPTIVE_TOP_K=true
# 可选。启用后对原问题和最多两种改写共同检索。
RAG_MULTI_QUERY=false

# Milvus 与文本分块
MILVUS_URI=http://localhost:19530
MILVUS_TOKEN=
MILVUS_COLLECTION=tech_docs_v1
CHUNKING_STRATEGY=recursive

# 可选，匿名额度有限
OPENALEX_API_KEY=
```

角色配置留空时继承默认 `LLM_*`；也可按需填写 `PLANNER_*`、`RESEARCHER_*`、`REVIEWER_*`、`WRITER_*` 和 `DIRECT_*` 的 `MODEL`、`BASE_URL`、`API_KEY`。修改配置后重启服务。更换 Embedding 模型时需使用新集合重新入库。

### 3. 启动网页

先在 `.env` 中配置 PostgreSQL 连接 `TECH_SCOUT_DATABASE_URL` 和独立的 `JWT_SECRET_KEY`。首次启动或升级后先执行数据库迁移。旧公共库和浏览器会话保留在原处，不会自动归属于某个账号。需要使用的旧文件请在确认归属后重新导入。

```powershell
.\.venv\Scripts\python.exe -m alembic upgrade head
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --reload
```

| 入口 | 地址 |
| --- | --- |
| 项目页面 | <http://127.0.0.1:8000/> |
| Swagger API 文档 | <http://127.0.0.1:8000/docs> |
| 健康检查 | <http://127.0.0.1:8000/health> |

### 4. 导入资料并提问

1. 打开页面，注册并登录，点击 **私人知识库 → 管理 / 导入**。
2. 选择文字版 PDF、UTF-8 TXT 或 Markdown，等待导入完成。也可在 **联网搜索论文** 中输入英文主题词，或直接输入 OpenAlex ID（W 加数字）或 arXiv ID。
3. 提出问题，选择 **自动判断 / 通用回答 / 快速 RAG / 深入研究**。
4. 如需 Researcher 自主补充论文，勾选 **允许联网搜索并导入论文**。
5. 查看研究报告、原文引用、资料缺口与工具调用记录，或下载 Markdown。

OpenAlex 默认筛选期刊文章及综述，排除已标记撤稿的记录。匿名访问受共享额度限制。如遇限流，请按 [OpenAlex 认证说明](https://help.openalex.org/api/authentication/) 获取个人密钥，填入本地 `.env` 的 `OPENALEX_API_KEY` 并重启后端。期刊名来自主发表来源，不能单凭该字段判断论文质量。

仅对支持站点提供的开放 PDF 直链显示导入按钮。没有合适的直链时，可点击论文标题查看详情，获取全文后手动上传。PDF 单文件上限 20 MiB，TXT / Markdown 为 2 MiB。网页默认不开启 OCR，首次 PDF 解析可能需要下载模型。相同文件名与内容会跳过成功的重复导入；同名内容不同返回冲突。导入目前采用追加方式。

命令行和网页使用相同的上传接口。先启动本机 8000 端口上的 FastAPI 服务，再执行以下命令并按提示输入 TechScout 用户名与密码。可选 `--strategy recursive|markdown|semantic` 或 PDF 的 `--ocr`。

```powershell
.\.venv\Scripts\python.exe -m agent.rag.pipeline "D:\papers\example.pdf"
```

## API 示例

向 `POST /api/auth/login` 提交包含 `username` 和 `password` 的 JSON 获取 `access_token`。后续请求携带 `Authorization: Bearer <access_token>`。先向 `POST /api/chats` 发送 `{}`，再将返回的 `id` 填入下方路径。用户身份由后端验证，客户端无需提交用户 ID。

```http
POST /api/chats/{conversation_id}/research
Authorization: Bearer <access_token>
Content-Type: application/json

{
  "question": "根据知识库，比较 RAG-Sequence 与 RAG-Token 的区别，并给出原文依据。",
  "knowledge_base_id": "default",
  "mode": "auto",
  "use_web": false,
  "max_subtasks": 3,
  "max_review_rounds": 1
}
```

`mode` 支持 `auto`、`direct`、`rag`、`research`。响应包含报告正文、实际路线与理由、证据、资料缺口、运行提示及工具调用记录。`max_subtasks` 和 `max_review_rounds` 用于深入研究。

| 接口 | 功能 |
| --- | --- |
| `GET /api/chats` | 列出当前账号的会话 |
| `GET /api/chats/{conversation_id}/messages` | 读取历史消息正文 |
| `POST /api/chats/{conversation_id}/research` | 在指定会话内研究并保存问答 |
| `GET /api/knowledge/me/documents` | 查看私人文档、导入记录和大小限制 |
| `POST /api/knowledge/me/import?filename=...` | 以原始文件内容为请求体导入资料 |
| `GET /api/knowledge/papers/search?query=...&source=openalex&limit=5` | 按主题查期刊，可选 `source=arxiv`。论文 ID 优先于来源选项 |
| `POST /api/knowledge/papers/me/import` | 以 `{"paper_id":"..."}` 提交检索结果 `importable_ids` 中的 ID |

## 运行记录与可观测性

升级已有实例时，在项目虚拟环境执行 `python -m alembic upgrade head`，然后重启 FastAPI。登录后，点击页面顶部的 **运行记录** 查看本账号最近 30 次研究、文件导入和论文导入。点击一条记录或从新报告进入详情，可以查看执行时间线。

例如，研究耗时过长时，可以先看研究员的子任务是否并行，再看向量召回、重排、模型生成各花了多久，以及审核后是否触发补查。父步骤包含子步骤，并行步骤的时间会重叠，不能把各项耗时直接相加。

- **统计范围**　P95 和失败次数按当前列表中的全部操作计算。个别工具失败后仍有可能完成研究，详情会标记异常步骤。请求完成也不代表答案正确。
- **用量和费用**　只累计模型服务实际返回的 Token 数，包括生成、向量化和重排。缺少用量或单价时，页面会标明数据不完整或未计价。
- **存储和排查**　PostgreSQL 的 `run_traces` 表按账号保留最近 100 次运行。响应头 `X-Trace-Id` 可用于匹配服务端 JSON 日志。登录后调用 `GET /api/traces?limit=30` 查看摘要（最多 100 条），调用 `GET /api/traces/{trace_id}` 查看详情。
- **隐私**　追踪记录包含步骤名、模型名、耗时、用量、错误类型等元数据，不保存问题、回答、原文、工具参数或密钥。会话历史由原有功能单独保存。

### 可选配置

本地记录默认开启，无需外部服务。若要估算费用，在 `.env` 中按实际模型名设置每百万 Token 的美元单价。以下仅为格式示例，估算不考虑缓存折扣、阶梯价或按请求计费。

```dotenv
TECHSCOUT_PRICING_USD='{"example-model":{"input":1.0,"output":2.0}}'
```

如需将追踪元数据导出到 [Langfuse 的 OpenTelemetry 接口](https://langfuse.com/integrations/native/opentelemetry)，请在 `.env` 中填写 `LANGFUSE_BASE_URL`（实例根地址）、`LANGFUSE_PROJECT_ID` 和 `LANGFUSE_SECRET_KEY`，再设置 `TECHSCOUT_LANGFUSE_ENABLED=true`。仅本机地址允许 HTTP。导出默认关闭，后台发送失败时会记录警告并跳过该次导出。修改配置后重启 FastAPI。

## 项目结构

```text
tech-scout/
├── agent/
│   ├── planner/          # 意图判断、路线选择与研究规划
│   ├── researcher/       # 自主工具调用、证据检索与研究发现
│   ├── reviewer/         # 证据审查与补查建议
│   ├── writer/           # 组织带引用的最终报告
│   ├── rag/              # 加载、分块、向量化、存储、检索、重排
│   ├── tools/            # 通用与专用工具、统一注册和权限
│   ├── direct.py         # 通用回答节点
│   ├── llm.py            # 角色模型配置与有限工具调用循环
│   ├── telemetry.py      # 请求追踪、并行步骤与模型用量
│   ├── schemas.py        # Agent 交接与引用的数据结构
│   └── orchestrator.py   # LangGraph 编排与请求级上下文
├── backend/              # FastAPI、知识库及论文接口
│   ├── observability.py  # 运行摘要、成本估算与记录存储
│   ├── trace_export.py   # 可选的 Langfuse 导出
│   └── static/           # 无需构建的 HTML / CSS / JavaScript 页面
├── evals/                # 题库、公开数据评测与结果汇总
├── tests/                # 工具、路由、RAG、导入和 API 测试
├── docs/                 # 设计、实现说明与评测报告
├── data/                 # 本地原文件、索引记录与评测缓存
├── .env.example          # 环境变量模板
└── pyproject.toml        # Python 依赖与可选安装项
```

实际 `.env`、本地论文、向量数据与评测运行缓存由 Git 忽略。原文件位于 `data/raw/`，解析与导入记录位于 `data/index/`，评测原始记录位于 `data/eval/`。

## 测试与评测

补齐测试与评测依赖后运行回归测试，使用模拟服务，不调用真实模型 API：

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[dev,pdf,eval]"
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

公开数据评测入口如下，缓存缺失时会下载数据、调用真实模型并建立独立 Milvus 集合，可能产生 API 费用：

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[eval]"
.\.venv\Scripts\python.exe -m evals.public_data
.\.venv\Scripts\python.exe -m evals.public_run --stage all
.\.venv\Scripts\python.exe -m evals.public_report
```

模型、语料或执行逻辑发生变化时，使用新的评测版本目录，例如先设置 `$env:TECH_SCOUT_PUBLIC_EVAL_RUN = "public-rag-v2"`。离线汇总默认读取本地运行记录；从 GitHub 新克隆的仓库需先完成实际评测才能生成汇总。

## 文档

- [项目进度与上线路线图](docs/project_roadmap.md)
- [项目设计](docs/project_design.md)
- [RAG 实现说明](docs/rag_implementation.md)
- [路由、角色模型与工具调用](docs/routing_and_papers.md)
- [公开数据评测方案](docs/public_rag_evaluation_plan.md)
- [公开数据评测结果与失败案例](docs/public_rag_evaluation_results.md)
- [首轮单篇论文评测](docs/rag_evaluation_results.md)
- [开发说明与历史评测记录](docs/development_notes.md)

## 当前范围

项目支持账号登录、私人知识库、会话摘要和跨会话偏好。文件保存在 `data/raw/<user_id>/`，导入记录保存在 PostgreSQL，向量写入 `tech_private_v1` 并按用户过滤。`MILVUS_COLLECTION` 指向旧集合，仅供离线评测读取。资料导入采用追加方式，研究报告暂不支持流式输出。

论文版面、表格及公式解析仍可能影响证据完整性，引用合法也不保证结论完全正确。完整四角色协作收益、中文检索及生产并发能力仍需分别评测。后续优先完善表格与数值证据处理、答案支持度核对，以及相同预算下的单 Agent / 多 Agent 对照。
