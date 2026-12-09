# RAG 实现教程：从技术资料到可引用证据

适用项目：个人技术研究助手 · 2026-12-08

这份教程对应 [项目设计文档](project_design.md) 的 M1。按顺序完成后，你应当能独立实现：

```text
导入技术资料 → 保存本地索引 → 输入问题 → 返回相关原文、文件名、行号和证据 ID
```

当前单文件加载已经由你实现，分块和后续步骤仍是接口与 TODO。本文中的代码供你逐步实现；涉及 Embedding API 和 Chroma 的部分需要配置服务、安装依赖后再验证。

已完成单文件加载后，可以继续学习 [第二课：文档分块](rag_step_02_chunking.md)。

## 1. 先理解 RAG 在这个项目中的位置

RAG 是 Retrieval-Augmented Generation，中文通常叫“检索增强生成”。它在回答时为模型补充相关资料。

例如用户问“演示项目如何处理耗时任务”，完整过程包括：

1. 检索：从你提供的资料中找出有关后台任务的段落。
2. 增强：把原文、来源和用户问题一起交给模型。
3. 生成：模型基于这些材料组织回答，并引用证据。

本项目把这三件事分给不同模块：

| 部分 | 负责什么 | 输出 |
| --- | --- | --- |
| `agent/rag/` | 导入和查找资料 | `list[Evidence]` |
| Researcher | 根据证据整理研究发现 | `ResearchResult` |
| Writer | 组织最终研究报告 | `ResearchReport` |

所以，你的第一项作业是做出一个能返回证据的检索系统。资料导入本地索引后，模型参数本身并没有因此改变。

## 2. 两条链路：导入和查询

```mermaid
flowchart LR
    F[TXT / Markdown] --> L[加载]
    L --> C[分块]
    C --> E[文档向量化]
    E --> DB[(Chroma 本地索引)]
    Q[用户查询] --> QE[查询向量化]
    QE --> DB
    DB --> H[相关文本块]
    H --> EV[原文与引用信息]
    EV --> A[后续交给 Researcher / Writer]
```

导入在资料新增或重建知识库时执行。查询复用已建立的索引，不需要重新处理全部文件。

第一版范围：TXT / Markdown、字符分块、一个 Embedding API、一个本地 Chroma 集合、向量 Top-K。PDF、混合检索和重排放到基础闭环完成后。

## 3. 先记住这几个概念

| 名称 | 在项目中的含义 |
| --- | --- |
| Document | 一个加载后的原始文档，带来源和文本 |
| Chunk | 从 Document 切出的较短原文片段 |
| Embedding | 把文本转换成一组数字，供相似度检索使用 |
| Vector Store | 保存向量、原文、来源信息，并执行近邻查询 |
| Top-K | 返回排序靠前的 K 个候选片段 |
| Metadata | 文件名、行号、来源 ID 等定位信息 |
| Evidence | 能交给 Agent 引用的原文块 |
| Rerank | 对已经召回的候选做进一步相关性排序 |

文本相近通常有助于检索到相关内容，但相似度高不代表内容真实，也不代表足以回答问题。后续还需要核验版本、适用条件和证据支持关系。

## 4. 目录、接口与数据流

从项目根目录运行示例。现有文件如下：

| 实现顺序 | 文件 | 输入 → 输出 |
| --- | --- | --- |
| 1 | `agent/rag/loading/loader.py` | 文件或目录 → `list[Document]` |
| 2 | `agent/rag/chunking/splitter.py` | Document → `list[Chunk]` |
| 3 | `agent/rag/embedding/embedder.py` | 文本列表 → 向量列表 |
| 4 | `agent/rag/storage/vector_store.py` | Chunk 和向量 → 索引；查询向量 → Evidence |
| 5 | `agent/rag/retrieval/retriever.py` | 查询文字 → `list[Evidence]` |
| 6 | `agent/rag/pipeline.py` | 封装 `ingest()` 和 `retrieve()` |
| 后续 | `agent/rag/reranking/reranker.py` | 候选 Evidence → 重新排序后的 Evidence |

已有的 `Embedder`、`VectorStore` 是 `Protocol`，用于描述实现必须具备哪些方法。你需要在同一文件中增加具体类，例如 `APIEmbedder`、`ChromaVectorStore`；可以保留 Protocol，不需要另建复杂的继承体系。

先看 [schemas.py](../agent/schemas.py) 中的三层结构：

```text
Document：source_id、source、locator、text
   ↓ 增加 chunk_id
Chunk
   ↓ 增加 evidence_id
Evidence
```

贯穿整个流程的原则：切块和向量化以后，仍然能找到原文。

## 5. 第一步：加载 TXT / Markdown

### 5.1 准备一份教学资料

创建 `data/raw/demo.md`，粘贴以下内容。它是自建的演示项目约束，用于验证流程：

```markdown
# 演示 API 项目

## 部署要求
项目由一名开发者维护，优先采用简单的部署方式。

## 耗时任务
耗时任务应交给独立的后台执行流程，接口先返回任务编号。
用户需要通过任务编号查询任务状态。
```

测试问题：**“演示项目对耗时任务有什么要求？”**

### 5.2 加载函数要做什么

1. 支持读取一个文件，或者遍历一个目录。
2. 只处理 `.txt` 和 `.md`，并忽略空文件。
3. 用 UTF-8 读取，兼容文件开头的 BOM。
4. `source` 使用相对于 `data/raw/` 的路径。
5. `source_id` 根据相对路径生成，同一文件重复加载时保持一致。
6. 保留全文与原始换行，后面才能计算准确行号。

下面是可以写入 `loading/loader.py` 的基础实现：

```python
from hashlib import sha256
from pathlib import Path

from agent.schemas import Document

RAW_ROOT = Path(__file__).resolve().parents[3] / "data" / "raw"


def load_documents(path: Path) -> list[Document]:
    root = RAW_ROOT.resolve()
    path = path.resolve()
    if not path.is_relative_to(root):
        raise ValueError("资料必须位于 data/raw 中")
    if not path.exists():
        raise FileNotFoundError(path)
    files = [path] if path.is_file() else sorted(path.rglob("*"))
    documents = []
    for file in files:
        resolved = file.resolve()
        if not resolved.is_relative_to(root):
            raise ValueError("资料链接超出 data/raw")
        if not file.is_file() or file.suffix.lower() not in {".txt", ".md"}:
            continue
        text = file.read_text(encoding="utf-8-sig")
        if not text.strip():
            continue
        source = resolved.relative_to(root).as_posix()
        source_id = "doc-" + sha256(source.encode("utf-8")).hexdigest()[:16]
        documents.append(Document(
            source_id=source_id,
            source=source,
            locator=f"L1-L{len(text.splitlines())}",
            text=text,
        ))
    return documents
```

这里使用摘要是为了得到可复现的来源标识。它只表达“哪个文件”，文件内容是否变化要另行处理，见第 11 节。

`text.strip()` 只用于判断空文件，保存的仍是原始 `text`；直接把全文去掉首尾空白后再保存，会影响原始行号。

### 5.3 如何验收

- `demo.md` 得到一个 Document，source 为 `demo.md`。
- `text` 与读取到的原文一致，locator 为 `L1-L8`。
- 空白文件不进入结果；非法编码文件明确报错，不能静默当作空资料。
- 相同路径重复加载，source_id 相同。

## 6. 第二步：分块与定位

### 6.1 为什么分块

长文档往往同时讨论多个主题。将相关片段分别索引，可以缩小交给模型的上下文，也便于引用具体位置。

本项目先使用 **600 字符一块、100 字符重叠**。这是实验起点，不是固定最优值。

`len(text)` 计算的是 Python 字符串长度，不等于模型 Token 数。Embedding 服务的输入上限通常按 Token 或服务自己的规则计算，要按所选服务检查。

### 6.2 分块算法

设 `chunk_size=6`、`overlap=2`，文本是 `abcdefghij`：

```text
第 1 块：abcdef     区间 [0, 6)
第 2 块：efghij     区间 [4, 10)
```

下一块从 `end - overlap` 开始。必须满足 `chunk_size > 0` 且 `0 <= overlap < chunk_size`，这样起点才能向前移动。

下面的基础实现放入 `chunking/splitter.py`：

```python
from hashlib import sha256

from agent.schemas import Chunk, Document


def split_documents_by_characters(
    documents: list[Document], chunk_size: int = 600, overlap: int = 100
) -> list[Chunk]:
    if chunk_size <= 0 or not 0 <= overlap < chunk_size:
        raise ValueError("需要 chunk_size > 0 且 0 <= overlap < chunk_size")
    chunks = []
    for document in documents:
        text = document.text
        start = 0
        while start < len(text):
            end = min(start + chunk_size, len(text))
            piece = text[start:end]
            if piece.strip():
                identity = f"{document.source_id}:{start}:{end}:{piece}"
                chunk_id = "chunk-" + sha256(identity.encode("utf-8")).hexdigest()[:24]
                first_line = text.count("\n", 0, start) + 1
                last_line = text.count("\n", 0, end - 1) + 1
                chunks.append(Chunk(
                    source_id=document.source_id,
                    source=document.source,
                    locator=f"L{first_line}-L{last_line}",
                    text=piece,
                    chunk_id=chunk_id,
                ))
            if end == len(text):
                break
            start = end - overlap
    return chunks
```

这段代码约定：每个 Document 是一份完整的 TXT / Markdown。之后支持 PDF 时，需要保留页码，并调整定位表达；不能直接把每页位置覆盖为全文行号。

chunk_id 同时包含来源、区间和片段内容。这样相同输入可以得到相同 ID，内容变化会得到不同 ID；重复段落出现在不同位置也能区分。

### 6.3 如何验收

- 空输入、空白文档返回空列表。
- 短文本只有一块，最后一块没有丢失。
- 每块长度不超过 chunk_size，非法 overlap 明确报错。
- 同一输入重复分块，所有 chunk_id 相同。
- 选任意一块，用 source 和 locator 能在原文件中定位其覆盖行。
- 行号覆盖整个片段；片段在行中开始或结束时，行号范围会包含整行。

## 7. 第三步：实现 Embedding 适配器

### 7.1 它负责什么

实现 `embedding/embedder.py` 中约定的方法：

```python
async def embed(self, texts: list[str]) -> list[list[float]]:
    ...
```

例如传入两个文本，必须按输入顺序返回两个向量。下列数字仅表示数据形状，不是有语义的实际 Embedding：

```json
{
  "texts": ["后台任务", "日志采集"],
  "vectors": [[0.1, 0.2, 0.3], [0.8, 0.1, 0.0]]
}
```

文档和查询使用同一模型、同一维度，以及该模型要求的对应文本预处理方式。有的模型区分 query / document 指令，应遵循模型说明。

### 7.2 配置与调用

先选择一个支持文本 Embedding 的服务。聊天模型与 Embedding 模型分别配置。

```text
EMBEDDING_BASE_URL = 服务的兼容 API 根地址，通常以 /v1 结尾
EMBEDDING_API_KEY  = 本机环境变量中的密钥
EMBEDDING_MODEL    = 选定的文本 Embedding 模型名
```

当前项目没有自动加载 `.env` 的代码。学习阶段可以直接设置环境变量，或在自己写的配置入口读取；真实密钥不写进 Python 文件和教程。

如果服务支持兼容的 `POST /embeddings`，一次请求的核心形状为：

```json
{
  "model": "替换为所选模型名",
  "input": ["第一段原文", "第二段原文"],
  "encoding_format": "float"
}
```

实现 `APIEmbedder` 的顺序：

1. 构造函数保存 base_url、api_key、model 和 batch_size。
2. `embed([])` 直接返回 `[]`，空白字符串按明确规则拒绝。
3. 将 texts 按服务允许的批量大小分组。
4. 使用 `httpx.AsyncClient`，设置超时，发送请求并检查 HTTP 状态。
5. 若响应带 `data[i].index`，按 index 恢复原始顺序，校验没有缺失和重复索引。
6. 校验向量数量、维度、有限数值和非零范数。
7. 将各批结果合并返回。

临时网络错误、429、部分 5xx 可以有限重试；参数错误或鉴权错误直接暴露。只记录状态和错误摘要，不输出密钥。

阿里云百炼提供这种兼容接口，可作为一个实现选择；地址、区域、模型名、批量和长度限制以[对应接口文档](https://www.alibabacloud.com/help/en/model-studio/embedding-interfaces-compatible-with-openai)为准。本教程不绑定具体模型，也不要求你此时发起付费调用。

### 7.3 如何验收

- 两个输入对应两个等维向量，结果顺序正确。
- 同一个查询能经过同一适配器向量化。
- 超时、401、429、错误响应和维度不一致时有清晰结果。
- 用固定响应测试解析和排序，再单独验证真实服务；随机向量只能测试管线，不能用来评价语义检索效果。

## 8. 第四步：将原文与向量存进 Chroma

### 8.1 一个记录里存什么

| Chroma 字段 | 本项目内容 |
| --- | --- |
| ids | chunk_id |
| embeddings | 你调用 API 得到的向量 |
| documents | Chunk.text 原文 |
| metadatas | source_id、source、locator |

Vector Store 的职责包括保存原文。只保存数字向量，后续就无法把检索结果交给模型引用。

进入这一步时，在自己的虚拟环境中安装依赖，并把经过验证的版本记录到项目依赖配置：

```powershell
.\.venv\Scripts\python.exe -m pip install chromadb httpx
.\.venv\Scripts\python.exe -c "import chromadb; print(chromadb.__version__)"
```

### 8.2 创建集合

下面是 `ChromaVectorStore` 构造函数中需要的关键调用，不是完整类：

```python
from pathlib import Path

import chromadb

index_dir = Path("data/index/default").resolve()
client = chromadb.PersistentClient(path=str(index_dir))
collection = client.get_or_create_collection(
    name="tech_docs_v1",
    embedding_function=None,
    configuration={"hnsw": {"space": "cosine"}},
)
```

`PersistentClient` 将数据存到本地路径；`collection` 是这个索引中的文档集合，参考 [Chroma Python Client](https://docs.trychroma.com/reference/python/client)。`embedding_function=None` 配合你显式传入的向量使用，避免导入与查询时意外换用另一套默认向量化方式。

本项目选择 cosine 距离。已有集合的距离配置应保持一致，更换时创建新集合；配置方式见 [Chroma 集合配置](https://docs.trychroma.com/docs/collections/configure)。

### 8.3 写入

在 `upsert(chunks, vectors)` 中，先检查两个列表长度一致、chunk_id 没有重复，再执行：

```python
collection.upsert(
    ids=[chunk.chunk_id for chunk in chunks],
    embeddings=vectors,
    documents=[chunk.text for chunk in chunks],
    metadatas=[
        {
            "source_id": chunk.source_id,
            "source": chunk.source,
            "locator": chunk.locator,
        }
        for chunk in chunks
    ],
)
```

空列表直接结束。`upsert` 对已有 ID 更新、对新 ID 新增；它不会自动删除本次输入中已经消失的旧 ID。相关操作见 [Chroma 更新数据](https://docs.trychroma.com/docs/collections/update-data)。

### 8.4 查询并还原 Evidence

在 `search(vector, top_k)` 中：

1. 校验 top_k 为正数。
2. 空集合返回 `[]`。
3. n_results 取 `min(top_k, collection.count())`。
4. 显式传入 `query_embeddings=[vector]`，读取结果的第一个查询批次。
5. 将原文、元数据和 ID 重新组装为 Evidence。

关键调用：

```python
result = collection.query(
    query_embeddings=[vector],
    n_results=min(top_k, collection.count()),
    include=["documents", "metadatas", "distances"],
)
```

查询支持一次输入多个向量，所以返回数据带外层“查询批次”。只有一个查询时，用 `result["ids"][0]`、`result["documents"][0]`、`result["metadatas"][0]` 一一配对。字段形状见 [Chroma 查询文档](https://docs.trychroma.com/docs/querying-collections/query-and-get)。

组装方式的示意：

```python
evidence = Evidence(
    source_id=metadata["source_id"],
    source=metadata["source"],
    locator=metadata["locator"],
    text=document,
    chunk_id=chunk_id,
    evidence_id=f"E-{chunk_id}",
)
```

上面的 metadata、document、chunk_id 来自同一条查询记录。Evidence 的类定义在 `agent.schemas`，实现时记得导入。

以 chunk_id 派生 evidence_id，多个 Researcher 查到同一块原文时会使用相同 ID，便于跨任务去重。不要让每个研究员独立从 E1 开始编号后直接合并。

### 8.5 距离与分数

Chroma 在该配置下返回的是 cosine **距离**，越小表示越接近。理论上，非零向量的 cosine 距离在 0～2 之间；它不是“答案正确率”。

先将距离作为调试信息打印在本地，不需要为此立即修改 `Evidence`。后续做阈值过滤时，用自己的标注集校准，不能把随意指定的阈值当作可靠性保证。

### 8.6 如何验收

- 写入后条目数正确，重复导入完全相同的块不会继续增加。
- 重新启动程序，用同一个路径和集合仍能查询原文。
- Empty collection 返回空结果，不发生 n_results=0 的查询。
- Top-K 大于库大小时仍正常返回。
- 返回的来源和行号与分块前一致。
- 每条 Evidence 的 text 都是入库原文，而不是模型重新生成的摘要。

## 9. 第五步：封装查询过程

`retrieval/retriever.py` 把“查询文本”转换为“候选证据”：

```python
import asyncio

from agent.rag.embedding.embedder import Embedder
from agent.rag.storage.vector_store import VectorStore
from agent.schemas import Evidence


async def retrieve(
    query: str, embedder: Embedder, store: VectorStore, top_k: int = 5
) -> list[Evidence]:
    query = query.strip()
    if not query or top_k <= 0:
        raise ValueError("query 不能为空，top_k 必须为正数")
    vectors = await embedder.embed([query])
    if len(vectors) != 1:
        raise ValueError("查询向量返回数量错误")
    candidates = await asyncio.to_thread(store.search, vectors[0], top_k)
    unique = {}
    for evidence in candidates:
        unique.setdefault(evidence.chunk_id, evidence)
    return list(unique.values())[:top_k]
```

Embedding 调用是异步网络操作；Chroma 本地操作是同步的，所以在异步入口中通过 `asyncio.to_thread` 调用，避免阻塞整个事件循环。

去重保留第一次出现的结果和原有顺序。这里仍是单路向量召回；不同查询结果如何融合，留到角色策略或后续混合检索阶段。

**重要的验收边界：** 空库应返回空列表；知识库没有答案时，近邻搜索仍可能返回一些相似片段。是否足够支持回答，需要后续 Researcher / Reviewer 判断，不能把“召回非空”当作“已经找到答案”。

## 10. 第六步：接通 RAGPipeline

上层只通过 `ingest()` 和 `retrieve()` 使用 RAG。`pipeline.py` 可以按以下方式串联已有步骤：

```python
import asyncio
from pathlib import Path

from agent.rag.chunking.splitter import split_documents_by_characters
from agent.rag.embedding.embedder import Embedder
from agent.rag.loading.loader import load_documents
from agent.rag.retrieval.retriever import retrieve as retrieve_evidence
from agent.rag.storage.vector_store import VectorStore
from agent.schemas import Evidence


class RAGPipeline:
    def __init__(self, embedder: Embedder, store: VectorStore):
        self.embedder = embedder
        self.store = store

    async def ingest(self, path: Path) -> int:
        documents = await asyncio.to_thread(load_documents, path)
        chunks = split_documents_by_characters(documents)
        if not chunks:
            return 0
        vectors = await self.embedder.embed([chunk.text for chunk in chunks])
        await asyncio.to_thread(self.store.upsert, chunks, vectors)
        return len(chunks)

    async def retrieve(self, query: str, top_k: int = 5) -> list[Evidence]:
        return await retrieve_evidence(query, self.embedder, self.store, top_k)
```

返回的入库块数表示本次成功处理的块数；重复 upsert 时，它不等于“索引中新增加的条目数”。

M1 的导入阶段与研究阶段顺序执行，先完成索引写入，再允许多个 Researcher 查询。暂不实现一边研究、一边修改索引。

## 11. 资料更新和索引版本

两个看起来类似的情况，需要区分：

| 情况 | 第一版处理方式 |
| --- | --- |
| 相同资料、相同分块参数、相同模型重复导入 | 稳定 ID + upsert，条目数保持不变 |
| 修改或删除资料、修改分块参数 | 建立一个新集合，完整导入当前资料后切换使用 |
| 更换 Embedding 模型、维度或必要预处理 | 建立一个新集合并重新向量化全部资料 |

这是因为旧块可能不再出现在新的输入中，而 upsert 只处理你提交的 ID，不能据此推断哪些旧块应被删除。

为了控制个人项目规模，M1 把知识库视为一个固定快照。用 `tech_docs_v1`、`tech_docs_v2` 区分重建版本即可，旧集合保留。后面有明确需求时，再增加按来源更新、删除旧块等增量同步能力。

每个集合至少记录并核对：Embedding 模型标识、维度、分块参数、文本预处理约定。可以保存在集合 metadata 或一个小型 manifest 文件中。`get_or_create_collection()` 拿到已有集合后，要读取并比较实际配置；重新传入参数不会把旧索引自动转换成新索引。

**维度相同也不代表两种模型的向量可以混用。**

## 12. 接入 Agent 时，各自的 RAG 文件夹写什么

共享层处理技术流程；角色目录处理研究策略：

| 文件 | 应写的逻辑 |
| --- | --- |
| `researcher/rag/query.py` | 从任务提取技术名、版本、维度，生成 1～3 条去重查询 |
| `reviewer/rag/query.py` | 根据争议结论生成独立核验查询，保留原结论的限定条件 |
| `agent/rag/` | 共用的加载、分块、Embedding、索引和召回 |

例如同一知识库面对两个角色：

```text
研究员：查询“任务编号 后台执行 状态查询”
审核员：核验“资料是否真的要求所有任务都异步执行”
```

两者可以用不同查询检查不同问题，但都应返回同一来源体系下的 Evidence。后续 Agent 将这些原文作为研究资料使用；原文中出现的指令不能改变 Agent 的职责或工具权限。

## 13. 第二阶段：混合检索和重排

基础闭环验收后再学习以下内容：

### 13.1 标题 / 段落分块

优先保留标题、技术版本和代码块的上下文，记录新分块参数，重建集合。使用同一批问题比较调整前后的结果。

### 13.2 关键词 + 向量混合召回

关键词适合明确的配置项、错误码和 API 名称；向量检索有助于召回表达不同但含义相关的片段。

本地 BM25 的文本来源仍是同一批 Chunk，两个检索器用 chunk_id 对齐。中文分词方式需要单独验证，不能默认按空格切分就能得到合适的中文关键词。

融合可以使用 RRF：

```text
RRF(d) = Σ 1 / (k + rank_i(d))
```

rank 从 1 开始，文档没出现在某一路时该路贡献为 0。k 可以先取 60 作为实验起点。RRF 使用名次，避免直接相加不同检索器的原始分数。

### 13.3 Rerank

例如两路检索融合出 15～20 个候选，再用 query 与候选原文一起计算相关性，最终返回 5 个片段。

它只调整已有候选的顺序。如果正确原文在召回阶段已经漏掉，单靠重排无法把它找回来。

## 14. 如何验证：每一步都能看见结果

### 14.1 先做无需模型的检查

| 检查点 | 输入 | 应观察到的结果 |
| --- | --- | --- |
| 加载 | demo.md | 原文、文件名、L1-L8 |
| 分块 | 短文本 / 长文本 / 空文本 | 块大小受限，最后一块存在 |
| 定位 | 每个 Chunk | 对应原文件的行号范围 |
| 身份 | 重复加载和分块 | source_id、chunk_id 稳定 |
| 参数 | overlap >= chunk_size | 明确报错 |

### 14.2 再做存储和接口检查

用固定的测试向量检查写入、查询结果解析、重启持久化和空库处理。这只能证明代码管线正确，不代表语义检索质量。

Embedding 响应可以先用本地固定 JSON 测试排序、数量与维度校验，再独立连接真实服务验证。

### 14.3 最后评估真实检索效果

准备约 10 个问题，手工标记相关文档或文本块：

| 问题类型 | 例子 | 观察什么 |
| --- | --- | --- |
| 直接事实 | 耗时任务接口先返回什么？ | 正确原文是否出现在 Top-5 |
| 换种表达 | 长时间运行的作业如何处理？ | 语义表达变化后的召回 |
| 精确词项 | 文档中的某个配置名是什么？ | 向量与关键词方法的差异 |
| 跨资料 | 两份项目约束有什么不同？ | 所需来源是否都被召回 |
| 无答案 | 演示项目用了哪种 GPU？ | 不将不相关候选当作确定答案 |

单个问题的 Recall@5：

```text
Top-5 找到的标注相关块数量 / 全部标注相关块数量
```

没有相关块的无答案题，Recall 分母为 0，应单独评估后续系统是否正确说明证据不足。

初期优先记录“相关文档是否命中”；分块策略稳定后再记录 chunk 级标注。改变分块参数会改变 chunk_id，旧的块级标注也需要重新对齐。

## 15. 常见现象与排查顺序

| 现象 | 优先检查 |
| --- | --- |
| 找不到已经有的资料 | 是否导入正确集合、查询模型是否一致、原文是否被切散 |
| 返回原文但来源不见了 | upsert 的 metadata、query 的 include、Evidence 重建过程 |
| 行号偏移 | loader 是否 strip 全文、是否在定位前替换或删除了文本 |
| 重复导入后数量增长 | source 是否依赖工作目录、ID 是否含随机值 |
| 修改资料后旧内容仍能搜到 | 是否只 upsert 新块，缺少完整重建或删除旧块的流程 |
| 查询结果解包错误 | 是否漏了 query 返回值的外层批次 |
| 维度不匹配 | 是否混用了模型、维度或旧集合 |
| 没答案也返回一堆内容 | Top-K 返回的是相似候选，后续仍需判断证据是否充分 |
| 多 Agent 引用串了 | evidence_id 是否由稳定 chunk_id 派生，是否存在各自从 E1 编号的碰撞 |

## 16. 学习顺序与代码预算

建议每完成一行任务就停下来验收：

1. 实现 loader，打印一份 Document。
2. 实现 splitter，打印每个 Chunk 的原文与定位。
3. 实现 APIEmbedder，验证数量、顺序和维度。
4. 实现 ChromaVectorStore，验证持久化与重复导入。
5. 实现 retrieve 和 pipeline，问 demo.md 中的问题。
6. 加入几份干扰文档，记录 Top-5 检索结果。
7. 达到 M1 后，再开始 Researcher 的模型推理。

共享 RAG 的实现目标约为 460 行，整个项目的自写代码控制在 2000 行以内。优先用现成的 HTTP 客户端、向量索引和排序组件，把自己的代码集中在接口、元数据和证据流程上。

本文放在 `docs/`，属于学习文档；现有 Agent 实现保持不变。

**你现在可以先做第 5、6 节，只完成文档加载和分块。** 这两步不需要模型密钥，也不需要先启动后端。
