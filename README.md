# 个人技术研究助手

一个供个人开发、用于求职展示的多 Agent + RAG 项目。

**当前交付的是设计文档、后端骨架和 Agent 接口，不包含已经完成的研究功能。**

- [项目设计文档](docs/project_design.md)：范围、目录、4 个 Agent、RAG 各步骤、开发顺序和代码预算。
- [RAG 实现教程](docs/rag_implementation.md)：从加载、分块到索引与检索，逐步实现本地证据查询。
- [RAG 第二课：文档分块](docs/rag_step_02_chunking.md)：接着已完成的加载函数，实现分块、重叠和原文定位。
- `backend/`：最小 FastAPI 服务，后续继续由 Codex 协助开发。
- `agent/`：由你重点实现；已写好数据结构、方法签名、提示词起点和 TODO。

## 启动后端

需要 Python 3.11 或以上版本。在项目根目录执行：

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --reload
```

如果当前工作区已经存在 `.venv`，可以直接使用它。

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

研究入口目前返回 **501 / AGENT_NOT_IMPLEMENTED**。实现 `agent/orchestrator.py` 后，后端服务层即可接入真实流程；当前不会创建假任务或返回模拟研究报告。

## 检查

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

## 下一步

从设计文档中的 M1 开始：先实现本地 TXT / Markdown 资料加载、分块、索引和检索，再编写 Researcher。各 Agent 的业务逻辑留给你实现。
