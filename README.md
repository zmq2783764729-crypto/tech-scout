# 个人技术研究助手

一个供个人开发、用于求职展示的多 Agent + RAG 项目。

已接入本地知识库检索、四个 Agent 和 LangGraph 编排，可通过网页或 HTTP 接口生成带引用的研究报告。

- [项目设计文档](docs/project_design.md)：范围、目录、4 个 Agent、RAG 各步骤、开发顺序和代码预算。
- [RAG 实现教程](docs/rag_implementation.md)：从加载、分块到索引与检索，逐步实现本地证据查询。
- [RAG 第二课：文档分块](docs/rag_step_02_chunking.md)：接着已完成的加载函数，实现分块、重叠和原文定位。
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
- 研究入口：`POST /api/research`

请求示例：

```json
{
  "question": "比较 FastAPI 与 Django 在个人 API 项目中的取舍",
  "knowledge_base_id": "default",
  "use_web": false,
  "max_subtasks": 3,
  "max_review_rounds": 1
}
```

在页面输入问题、设置子任务上限和补查轮次后，点击“开始研究”。研究完成后可查看报告、展开引用原文、查看资料缺口，并复制或下载 Markdown。

点击页面的“本地知识库”，可一次选择多个文件：文字版论文 `.pdf` 每个最多 20 MiB，UTF-8 编码的 `.txt` / `.md` 每个最多 2 MiB。页面逐个上传，通过已有 RAG 完成解析、分块、向量化和 Milvus 写入，并显示已等待时间、文本块数量与导入结果。PDF 保留章节和原始页码，后续研究报告可据此引用。导入会调用配置的 Embedding 服务，请先启动 Milvus。

网页当前适合可选中文字的论文 PDF，使用已有 Docling 结构解析，默认不开启 OCR。第一次解析可能需要下载模型，PDF 导入耗时较长，请保持页面打开。`pdf` 安装选项提供解析依赖，已安装这些依赖的环境可以直接使用。

原文件保存到 `data/raw/`，导入记录保存在 `data/index/knowledge_imports.json`。相同文件名和内容会跳过已成功的重复导入；同名但内容不同会返回冲突，避免覆盖原文件及混入旧文本块。本版本为追加导入，不提供替换或删除。既有本地文件没有此页面的导入记录时显示“未登记”，不代表它未被手动写入过 Milvus。

知识库接口：`GET /api/knowledge/documents` 查看列表及文本、PDF 各自的大小限制，`POST /api/knowledge/import?filename=...` 以原始文件内容作为请求体导入，PDF 直接传入二进制内容。

实际研究需要配置根目录 `.env`、启动 Milvus，并预先导入资料。当前仅支持默认的本地知识库。页面的“服务可用”表示后端可访问，不代表模型和知识库已完成检查。请求期间显示真实等待时间，完成后一次性返回报告。

## 比较普通 RAG 和多 Agent

[评测题库](evals/cases.jsonl)围绕虚构的“松果报表平台”设计。7 份[配套资料](evals/corpus/)覆盖报表提交、故障恢复、限流和版本迁移等场景。8 道调试题用于观察改动，另外 16 道留作验收。标注使用文件名和原文片段，更换分块方式后仍能对比。

在项目根目录运行。第一条命令只校验数据，后面三条会使用配置的模型服务和 Milvus，可能产生 API 费用。

```powershell
.\.venv\Scripts\python.exe -m evals.run
.\.venv\Scripts\python.exe -m evals.run --mode retrieve --split dev
.\.venv\Scripts\python.exe -m evals.run --mode compare --split dev
.\.venv\Scripts\python.exe -m evals.run --mode agents --case C02 C03
```

- `retrieve` 只查向量库，按每题前 3 个结果检查召回。首次运行会向独立的 `tech_scout_eval_*` 集合写入评测向量。后续按资料、分块和模型配置复用集合。
- `compare` 用相同资料分别执行 `rag`（单次回答）和 `agents`（最多 3 个子任务、1 轮补查）。也可以单独指定一条路线。用 `--split test` 运行验收题，`--case` 指定题号时优先于分组。
- 每次执行在 `data/eval/<时间戳>/` 下保存配置、逐题结果和 `report.md`。调用失败会保留已完成的结果并返回非零退出码。用 `python -m evals.run --report <results.jsonl 的路径>` 可以离线重新汇总。

报告分开统计召回和正文引用覆盖率，多次检索取并集。同题对照只比较两边都成功的题目，排除建库开销。另行对照资料缺口标注和报告状态。判断结论是否有原文支持时，还要核对回答中的数字、适用条件和引用上下文。

### 首轮调试结果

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
