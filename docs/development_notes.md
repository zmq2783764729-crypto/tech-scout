# 开发说明与历史评测记录

> 本文保留重写仓库首页之前的详细使用说明和历史评测记录。下文命令均在仓库根目录执行；当前功能概览与运行入口见 [项目首页](../README.md)，最新公开数据结果见 [公开评测报告](public_rag_evaluation_results.md)。历史记录中的“本轮”“尚未运行”仅描述对应历史版本。


一个供个人开发、用于求职展示的多 Agent + RAG 项目。

已接入本地知识库检索、四个 Agent 和 LangGraph 编排，可通过网页或 HTTP 接口生成带引用的研究报告。

支持各角色独立配置模型、统一工具注册、模型自主调用 RAG 和论文工具，以及输出纠正、重排序降级。具体流程见[路由、容错与论文工具说明](routing_and_papers.md)。

- [项目设计文档](project_design.md)：范围、目录、4 个 Agent、RAG 各步骤、开发顺序和代码预算。
- [RAG 实现教程](rag_implementation.md)：从加载、分块到索引与检索，逐步实现本地证据查询。
- [RAG 第二课：文档分块](rag_step_02_chunking.md)：接着已完成的加载函数，实现分块、重叠和原文定位。
- [论文 RAG 评测方案](rag_evaluation_plan.md)与[首轮实测结果](rag_evaluation_results.md)：24 题已执行，保留原始结果和错误分析；[标注题库](../evals/paper_cases.jsonl)。
- [公开数据评测](public_rag_evaluation_results.md)：SciFact 全部300道测试查询、QASPER 100道抽样问答，附[冻结方案](public_rag_evaluation_plan.md)与[召回优化面试回答](rag_recall_interview.md)。
- `backend/`：FastAPI 服务；`backend/static/` 是原生 HTML、CSS、JavaScript 页面，无需安装前端依赖。
- `agent/`：Planner、Researcher、Reviewer、Writer，以及共享 RAG 和研究编排入口。

## 启动后端

需要 Python 3.11 或以上版本。在项目根目录执行：

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev,pdf]"
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --reload
```

如果当前工作区已经存在 `.venv`，可以直接使用它。

- 前端页面：`http://127.0.0.1:8000/`
- 健康检查：`http://127.0.0.1:8000/health`
- 接口文档：`http://127.0.0.1:8000/docs`
- 登录后使用 `POST /api/chats` 创建会话，通过 `POST /api/chats/{conversation_id}/research` 发起研究。请求携带 `Authorization: Bearer <access_token>`。

模型配置：根目录 `.env` 支持 `PLANNER_MODEL`、`RESEARCHER_MODEL`、`REVIEWER_MODEL`、`WRITER_MODEL`，通用回答节点使用 `DIRECT_MODEL`，留空时继承 `LLM_MODEL`。各角色还可单独填写同前缀的 `BASE_URL` 和 `API_KEY`，跨服务使用不同凭据。完整配置见 [.env.example](../.env.example)。模型必须支持 **Chat Completions 的 Tool Calling**；本项目没有实现 Responses 专用模型的适配。`ROLE_REASONING_EFFORT` 为可选参数，不支持时设为空。修改配置后重启后端。

请求示例：

```json
{
  "question": "比较 FastAPI 与 Django 在个人 API 项目中的取舍",
  "knowledge_base_id": "default",
  "use_web": false,
  "mode": "auto",
  "max_subtasks": 3,
  "max_review_rounds": 1
}
```

在页面选择“自动判断 / 通用回答 / 快速 RAG / 深入研究”。自动模式由 Planner 判断：日常聊天和一般知识走 `direct`，基于本地资料的问题走 RAG，复杂研究使用四个 Agent，缺少必要条件时返回澄清问题。结果显示所选路线、路由理由、实际工具调用记录和运行提示。子任务和补查轮次用于深入研究。

通用回答不连接 Milvus，也不调用论文工具。“现在几点了”使用真实时间工具，默认显示北京时间（UTC+08:00）；“你好”等短消息可以直接提交。天气查询缺少城市时先追问，当前尚无天气接口，已明确城市时会说明无法实时查询，不生成虚构天气。手动选择通用回答会跳过 Planner，支持独立配置 `DIRECT_MODEL / DIRECT_BASE_URL / DIRECT_API_KEY`。

勾选“允许 Agent 联网搜索和导入 arXiv 论文”，Researcher 可按需搜索、选择论文、导入，再检索全文；不会固定下载首篇。整个研究请求最多尝试导入 1 篇，已有资料足够时可以不联网。希望自行挑选时，打开“私人知识库 → 联网搜索论文”，输入英文主题词或 arXiv ID，查看摘要后点击“下载并导入知识库”。无需新增搜索 API Key，仍需要现有 Embedding 服务和 Milvus。联网失败会提示并继续使用已有资料，不代表已取得新论文。

点击页面的“私人知识库”，可一次选择多个文件：文字版论文 `.pdf` 每个最多 20 MiB，UTF-8 编码的 `.txt` / `.md` 每个最多 2 MiB。页面逐个上传，通过已有 RAG 完成解析、分块、向量化和 Milvus 写入，并显示已等待时间、文本块数量与导入结果。PDF 保留章节和原始页码，后续研究报告可据此引用。导入会调用配置的 Embedding 服务，请先启动 Milvus。

网页当前适合可选中文字的论文 PDF，使用已有 Docling 结构解析，默认不开启 OCR。第一次解析可能需要下载模型，PDF 导入耗时较长，请保持页面打开。`pdf` 安装选项提供解析依赖，已安装这些依赖的环境可以直接使用。

原文件按账号保存在 `data/raw/<user_id>/`，导入记录保存在 PostgreSQL 的 `documents` 表。同一账号重复导入相同文件会跳过，同名内容不同会返回冲突。旧公共库文件不会自动归入任何账号。

知识库接口：`GET /api/knowledge/me/documents` 查看列表及文本、PDF 各自的大小限制，`POST /api/knowledge/me/import?filename=...` 以原始文件内容作为请求体导入，PDF 直接传入二进制内容。

基于知识库的研究需要配置根目录 `.env`、启动 Milvus，并预先导入资料；通用回答和澄清不依赖 Milvus。当前仅支持默认的本地知识库。页面的“服务可用”表示后端可访问，不代表模型和知识库已完成检查。请求期间显示真实等待时间，完成后一次性返回报告。

论文接口：`GET /api/knowledge/papers/search?query=2005.11401&limit=5`；`POST /api/knowledge/papers/me/import` 的 JSON 请求体为 `{"paper_id":"2005.11401v4"}`。按论文版本去重，保留作者、标题和原文链接；PDF 保存到 `data/raw/<user_id>/arxiv-<ID>.pdf`，使用已有 Docling → 分块 → Embedding → Milvus 流程。每次检索最多 5 篇，单篇 PDF 最多 20 MiB；遵守 arXiv 请求间隔，下载只允许官方 PDF 地址。

## 论文 RAG 评测

新一轮[公开数据实测](public_rag_evaluation_results.md)已完成，覆盖5,183篇摘要与87篇NLP论文正文。SciFact的Dense20重排Recall@3为78.99%，QASPER抽样有答案题的段落证据Recall@3为62.23%；两种任务单位不同，不能混算。BM25/RRF混合检索目前只用于评测实验，生产仍沿用Dense20加重排。详见[方案](public_rag_evaluation_plan.md)、[执行入口](../evals/public_run.py)和[面试解释](rag_recall_interview.md)。

[首轮论文实测](rag_evaluation_results.md)已完成 24 题 A/B/C 对照。验收组 13 道有答案题中 12 道完整正确，3 道缺失题均正确处理；这些语义成绩由助手对照证据核对，未经过独立人工复核。表格错配、证据外推和题库冲突均保留在报告中。

本轮原始数据位于 `data/eval/paper-rag-v1/`。重新生成报告不会调用模型：

```powershell
.\.venv\Scripts\python.exe -m evals.paper_run --report data/eval/paper-rag-v1
```

新一轮执行和评分口径见[评测方案](rag_evaluation_plan.md)，使用新目录保留各次结果。下面的旧入口继续用于虚构平台资料，不能与论文结果混算。

## 比较快速 RAG 和多 Agent

[评测题库](../evals/cases.jsonl)围绕虚构的“松果报表平台”设计。7 份[配套资料](../evals/corpus/)覆盖报表提交、故障恢复、限流和版本迁移等场景。8 道调试题用于观察改动，另外 16 道留作验收。标注使用文件名和原文片段，更换分块方式后仍能对比。

在项目根目录运行。第一条命令只校验数据，后面三条会使用配置的模型服务和 Milvus，可能产生 API 费用。

```powershell
.\.venv\Scripts\python.exe -m evals.run
.\.venv\Scripts\python.exe -m evals.run --mode retrieve --split dev
.\.venv\Scripts\python.exe -m evals.run --mode compare --split dev
.\.venv\Scripts\python.exe -m evals.run --mode agents --case C02 C03
```

- `retrieve` 只查向量库，按每题前 3 个结果检查召回。首次运行会向独立的 `tech_scout_eval_*` 集合写入评测向量。后续按资料、分块和模型配置复用集合。
- `compare` 用相同资料分别执行 `rag`（单个 Researcher 自主检索与回答）和 `agents`（最多 3 个子任务、1 轮补查）。也可以单独指定一条路线。用 `--split test` 运行验收题，`--case` 指定题号时优先于分组。
- 每次执行在 `data/eval/<时间戳>/` 下保存配置、逐题结果和 `report.md`。调用失败会保留已完成的结果并返回非零退出码。用 `python -m evals.run --report <results.jsonl 的路径>` 可以离线重新汇总。

报告分开统计召回和正文引用覆盖率，多次检索取并集。同题对照只比较两边都成功的题目，排除建库开销。另行对照资料缺口标注和报告状态。判断结论是否有原文支持时，还要核对回答中的数字、适用条件和引用上下文。

### 首轮调试结果

以下为历史版本结果。当前快速 RAG 已改为模型自主工具调用与结构化引用校验，多 Agent 评测固定使用深入研究模式；本轮尚未重新跑完整质量评测，不能把历史数值当作当前效果。

2026-12-12 在 Agent 版本 `81a1157` 上实测，使用 `deepseek-flash` 和 `text-embedding-v4`。7 份资料按 600 字符切分，相邻块重叠 100 字符，共 14 块。普通 RAG 返回了 8 份回答，多 Agent 返回了 6 份报告。下表只统计两边都完成的 F01、F02、F03、C01、M01、V01。

| 路线 | 标注片段召回 | 检索次数 | LLM 调用次数 | LLM Token 总量 | 单题中位耗时 |
| --- | --- | --- | --- | --- | --- |
| 普通 RAG | 9/9 | 6 | 6 | 9,208 | 2.35 秒 |
| 多 Agent | 9/9 | 108 | 60 | 295,593 | 19.50 秒 |

M01 的资料只提供文件保留天数，两条路线都指出缺少计费标准。其余 5 道题的资料足以回答原问题，多 Agent 仍给出了证据不足状态。例如 F01 只问进度查询接口，研究计划又加入了鉴权和超时要求。C02 和 C03 在多 Agent 路线失败，单独复测时都触发了 Researcher 的引用 ID 校验。以上是小规模调试集的单次记录，验收集尚未运行。

## 检查

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

接口测试使用模拟研究服务，不会调用真实模型或 Milvus。
