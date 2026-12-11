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
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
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

点击页面的“本地知识库”，可选择一个或多个 UTF-8 编码的 `.txt` / `.md` 文件（每个最多 2 MB）。页面逐个上传，通过已有 RAG 完成分块、向量化和 Milvus 写入，并显示文本块数量与导入结果。导入会调用配置的 Embedding 服务，请先启动 Milvus。

原文件保存到 `data/raw/`，导入记录保存在 `data/index/knowledge_imports.json`。相同文件名和内容会跳过已成功的重复导入；同名但内容不同会返回冲突，避免覆盖原文件及混入旧文本块。本版本为追加导入，不提供替换或删除。既有本地文件没有此页面的导入记录时显示“未登记”，不代表它未被手动写入过 Milvus。

知识库接口：`GET /api/knowledge/documents` 查看列表，`POST /api/knowledge/import?filename=...` 以原始文件内容作为请求体导入。

实际研究需要配置根目录 `.env`、启动 Milvus，并预先导入资料。当前仅支持默认的本地知识库。页面的“服务可用”表示后端可访问，不代表模型和知识库已完成检查。请求期间显示真实等待时间，完成后一次性返回报告。

## 检查

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

接口测试使用模拟研究服务，不会调用真实模型或 Milvus。
