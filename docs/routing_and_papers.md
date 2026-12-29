# 多模型、工具调用与研究流程

## 模型配置

四个研究 Agent 与通用回答节点共用 `LLMClient`，每次调用显式传入角色，分别读取以下配置：

| 角色 | 模型名 | 可选服务地址与凭据 |
| --- | --- | --- |
| Planner | `PLANNER_MODEL` | `PLANNER_BASE_URL`、`PLANNER_API_KEY` |
| Researcher | `RESEARCHER_MODEL` | `RESEARCHER_BASE_URL`、`RESEARCHER_API_KEY` |
| Reviewer | `REVIEWER_MODEL` | `REVIEWER_BASE_URL`、`REVIEWER_API_KEY` |
| Writer | `WRITER_MODEL` | `WRITER_BASE_URL`、`WRITER_API_KEY` |
| Direct 通用节点 | `DIRECT_MODEL` | `DIRECT_BASE_URL`、`DIRECT_API_KEY` |

留空的角色配置继承 `LLM_MODEL`、`LLM_BASE_URL`、`LLM_API_KEY`。实际 `.env` 已补充空配置项并保留原有凭据，不强制选择新的付费模型。Key 只交给 SDK，不进入提示词、工具定义和网页调用记录。`ROLE_REASONING_EFFORT` 可覆盖全局 `LLM_REASONING_EFFORT`；留空表示不发送此参数。

本实现使用现有 OpenAI 兼容 SDK 的 Chat Completions Tool Calling 协议。所选服务需要同时支持函数工具调用和最终 JSON 回答；Responses 专用模型需要另加适配，不会静默退回关键词解析。

## 工作流程

```mermaid
flowchart TD
    Q[用户问题] --> P[Planner 选择路线与计划]
    P -->|缺少必要信息| C[返回澄清问题]
    P -->|日常问题或通用工具| D[Direct 通用回答与工具循环]
    P -->|快速回答| R[Researcher 工具循环]
    P -->|深入研究| T[Researcher 按子任务并发运行工具循环]
    T --> V[Reviewer 审核与可选证据读取]
    V -->|需补查且未超限| T
    V -->|通过或停止补查| W[Writer 组织带引用报告]
    R --> O[答案 引用 缺口 工具调用记录]
    W --> O
    D --> O
```

手动选择快速 RAG 或通用回答时跳过 Planner。快速 RAG 由 Researcher 自主选择工具；通用回答进入 `agent/direct.py`，只暴露当前可用的通用工具。通用回答和澄清在创建 Milvus 连接之前返回，不暴露论文工具。研究流程继续由 LangGraph 控制角色顺序；每个角色内部按需要选择可用工具。Agent 之间交接结构化计划、研究结果和审核意见，不依赖自由聊天或持久化记忆。

`direct` 的模型输出为 `DirectAnswer(answer, status, limitations)`，程序转换为 `ResearchReport`，允许证据列表为空；不复用要求真实引用的 ResearchNotes。时间问题必须调用 `get_current_time`，工具同时返回 UTC 与北京时间。天气缺少城市时先澄清，当前没有天气接口，城市明确时说明无法实时查询并返回 `insufficient_evidence`。一般知识可直接回答，涉及未提供的本地资料事实时不能声称已读取资料。输入长度下限调整为 1 个非空字符，以支持“你好”等短消息。

## 统一工具注册

`agent/tools/registry.py` 是唯一注册入口，工具参数由 Pydantic 校验，角色权限与联网权限由代码控制。

| 工具 | 类型 | 可用角色 | 行为 |
| --- | --- | --- | --- |
| `get_current_time` | 通用 | 全部 | 获取 UTC 和北京时间 |
| `read_evidence` | 资料读取 | 已提供证据或检索上下文的角色 | 按已有证据 ID 返回原文、来源和页码；不允许任意文件路径 |
| `retrieve_knowledge` | RAG 专用 | Researcher | 自选检索词，默认省略 top_k 启用[动态证据选择](adaptive_topk.md)，需要固定数量时可传 1 到 5 |
| `search_papers` | 论文专用 | Researcher，且允许联网 | 默认检索 OpenAlex 期刊，支持切换 arXiv。返回期刊名、标题、作者、摘要、论文 ID 及可导入 ID 列表 |
| `import_paper` | 论文专用 | Researcher，且允许联网 | 导入搜索结果中的指定论文，之后需要重新检索全文 |

实现分别在 `common.py`、`knowledge.py`、`papers.py`；注册代码提供名称、说明、参数结构、异步函数和可用角色。添加工具时在统一入口注册，不需要把实现复制进每个 Agent。

一次自主调用的过程是：把可用工具的 JSON Schema 发给模型 → 模型返回 `tool_calls` → Python 校验参数并执行 → 将结果以 `role=tool` 和对应 `tool_call_id` 回传 → 模型选择继续调用或生成最终 JSON。

RAG 工具复用原有查询向量化、Milvus 召回、参考文献过滤和 Rerank，返回的证据对象由程序保存。Researcher 最终只能引用自己实际检索到的 ID。论文搜索摘要、导入成功记录不能充当正文证据；导入后仍需调用检索工具。模型会决定是否需要补充论文，并自行选择候选，不固定使用首篇。用户明确要求搜索或导入时，提示词要求执行对应工具；是否执行可在调用记录中核对。

## 执行上限与失败处理

- 每个 Agent 的一次运行最多实际执行 4 个工具调用，同批多个调用逐个计数，失败调用也计入。达到上限后禁用工具，只允许模型根据已有资料结束。
- 单次模型与工具循环最多 6 次模型请求，总时长上限 360 秒；SDK 对临时网络问题最多重试一次。JSON 或业务校验失败最多纠正一次，纠正不会重置工具额度。
- 整个研究请求的所有子任务和补查轮次共享一次论文导入尝试额度，失败也占用；并发任务通过同一把异步锁协调。检索和导入额度是不同限制。
- 未知工具、越权调用、额外字段、无效 ID 和越界 top_k 不会执行。普通工具失败以错误结果回传，让模型使用其他已获证据或说明缺口；响应不透出凭据与上游异常正文。
- 深入研究仍遵守原有子任务和补查上限；一个子任务抛出未恢复的异常时，TaskGroup 取消其余任务。
- Rerank 失败退回向量召回顺序并提示。输出纠正仍失败、模型超时、数据库错误分别映射到明确的 HTTP 响应。
- 网页显示实际执行的工具名称、角色和成功状态。调用记录不持久化到会话；研究报告本身也不构成模型操作成功的证明。

OpenAlex 的 `journal` 来自主发表来源。根据 [OpenAlex 的全文位置字段](https://help.openalex.org/data/locations/) 检查公开 PDF，排除标记为投稿稿件的版本，仅接受支持站点的 HTTPS 链接。网页和 Agent 只提交论文 ID，服务端重新查询并检查每次重定向。列表中的 `importable_ids` 表示可尝试导入，出版方仍可能限制下载。

论文导入复用原有去重、PDF 保存、Docling 结构解析、分块、Embedding 和 Milvus 写入。同版本成功入库时跳过重复处理。超时的 PDF 解析线程可能继续完成，可刷新导入记录确认状态。手动搜索和本地文件导入入口继续可用。

## 检查与验证

运行 `python -m unittest discover -s tests -v`。测试覆盖角色模型与地址选择、真实格式的工具调用消息、模型选定的检索参数、错误回传、调用上限、权限、论文入库去重及现有 API。外部模型与 Milvus 需要另行联调，不能把模拟测试当作真实调用。

本次已使用现有服务实测自主本地检索，以及 `search_papers → import_paper → retrieve_knowledge` 链路；指定论文已有 43 个文本块，导入工具确认去重。实测报告保存在本地忽略目录 `data/reports/tool_calling_*.json`。完整质量评测尚未重跑，README 的历史效果数值不能视为当前效果。

参考：[OpenAI 工具调用协议](https://developers.openai.com/api/docs/guides/function-calling)、[arXiv API 手册](https://info.arxiv.org/help/api/user-manual.html)。
