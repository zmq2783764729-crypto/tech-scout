# RAG 第二课：把文档切成文本块

日期：2026-12-08

你已经完成 `load_documents()`，能够把一份 TXT / Markdown 读取成 `Document`。这一课继续实现 [agent/rag/chunking/splitter.py](../agent/rag/chunking/splitter.py)。

目标：把一个较长的 Document 切成多个 Chunk，每块保留来源、准确行号和稳定的块 ID。

本课提供教程与练习，`splitter.py` 由你动手完成。当前无需模型密钥、向量数据库或后端服务。

## 1. 分块在整个流程中的位置

```text
已经完成：文件 → loader → Document
这节实现：Document → splitter → 多个 Chunk
后续实现：Chunk → Embedding → 索引 → 检索
```

长技术文档经常同时讨论部署、接口、配置、错误处理等主题。切成较短片段后，检索可以定位与问题相关的部分，模型也可以围绕具体原文组织回答和引用。

这节先掌握固定字符窗口。按标题、段落和代码块分块属于后续优化。

## 2. Document 和 Chunk 有什么关系

现有 [schemas.py](../agent/schemas.py) 已定义：

```python
class Chunk(Document):
    chunk_id: str
```

它继承 Document 的字段，再加一个块 ID：

| 字段 | 分块后保存什么 |
| --- | --- |
| `source_id` | 继承原文档 ID |
| `source` | 继承原文件相对路径，例如 `demo.md` |
| `locator` | 更新为当前片段覆盖的行号 |
| `text` | 当前片段的原文 |
| `chunk_id` | 稳定识别这个片段 |

这里不修改 Document 类，也不生成研究结论。

## 3. 先理解 chunk_size 和 overlap

假设原文是：

```text
abcdefghij
```

取 `chunk_size=6`、`overlap=2`：

```text
索引：0 1 2 3 4 5 6 7 8 9
原文：a b c d e f g h i j

块 1：a b c d e f          text[0:6]
块 2：        e f g h i j  text[4:10]
```

- `chunk_size`：每块最多多少个字符。
- `overlap`：相邻两个窗口重叠多少个字符。
- 下一块的起点为 `end - overlap`。

重叠可以保留切分边界附近的上下文，但也会增加重复文本和向量数量。第一版先用 `600 / 100` 作为起点，再用自己的问题集评估。

**这里计算的是 Python 字符串长度，不是 Token 数。** 中文、英文和代码的 Token 数与字符数没有统一的固定换算。

## 4. 用循环表达这个过程

对每份文档，从 `start = 0` 开始：

1. 计算终点 `end = min(start + chunk_size, len(text))`。
2. 取出 `text[start:end]`。
3. 片段含有效内容时，保存成 Chunk。
4. 到达原文末尾就结束。
5. 否则令 `start = end - overlap`，继续下一轮。

Python 切片使用左闭右开区间。例如 `[0:6]` 包含位置 0～5，不包含位置 6。

参数必须满足：

```text
chunk_size > 0
0 <= overlap < chunk_size
```

这样每一轮的起点才能向前移动。如果 overlap 等于块大小，起点可能停在原地。

## 5. 实现 split_documents_by_characters

把 `splitter.py` 中的 TODO 替换为：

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
                chunk_id = "chunk-" + sha256(
                    identity.encode("utf-8")
                ).hexdigest()[:24]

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

建议先理解循环如何移动，再理解 ID 和行号。可以先在纸上用 `abcdefghij` 走一遍 start、end 的变化。

## 6. 理解几个关键细节

### 6.1 为什么要用 min

最后一块可能没有 chunk_size 那么长。`min()` 将终点限制在实际文本末尾，后面的终止判断也更明确。

### 6.2 为什么在末尾 break

取到包含文档结尾的块后，分块已经完成。如果继续按照重叠规则移动起点，就可能再生成一个完全包含在最后一块里的重复尾部片段。

### 6.3 为什么只用 strip 判断空白

`piece.strip()` 用于判断当前片段是否只有空格、空行。

保存时使用原始 `piece`，保留缩进和换行。技术资料中的代码缩进和行号定位都可能依赖这些字符。

### 6.4 块 ID 为什么包含来源、区间和内容

```text
document.source_id + start + end + piece
```

这让 ID 满足几个需要：

- 相同资料、相同参数重复分块，ID 相同。
- 同一段文字出现在不同文件或不同位置，可以区分。
- 片段内容改变时，ID 随之变化。

后面把 chunk_id 作为索引主键，重复导入相同块时便可以识别它。

这还没有解决“资料修改后删除旧块”的问题。更新索引的方法见 [完整教程第 11 节](rag_implementation.md#11-资料更新和索引版本)。

### 6.5 行号是怎么计算的

`text.count("\n", 0, start)` 统计片段起点之前有多少个换行，再加 1 得到起始行号。

终点采用 `end - 1`，因为切片实际包含的最后一个字符位于这里。统计这个字符之前的换行数量，再加 1 得到结束行号。

例如：

```text
原文：ab\ncd\nef
行号：第 1 行 ab，第 2 行 cd，第 3 行 ef

chunk_size=4，overlap=1

块 1：'ab\nc'  → L1-L2
块 2：'cd\ne'  → L2-L3
块 3：'ef'     → L3-L3
```

行号表示片段所覆盖的原文行。片段可能从某一行的中间开始，或在另一行的中间结束。

这个算法假设 Document 保存完整 TXT / Markdown 原文，与你现在的 loader 一致。之后支持 PDF 或预先截取的段落时，要保留其页码或原始行号基准。

## 7. 先验证最容易看懂的例子

完成 `splitter.py` 后，在项目根目录终端执行：

```powershell
.\.venv\Scripts\python.exe -c "from agent.schemas import Document; from agent.rag.chunking.splitter import split_documents_by_characters; doc = Document(source_id='demo', source='demo.txt', locator='L1', text='abcdefghij'); print([c.text for c in split_documents_by_characters([doc], 6, 2)])"
```

预期输出：

```text
['abcdef', 'efghij']
```

这个例子可以直接验证窗口移动与重叠是否正确。

## 8. 接着验证你已经完成的加载函数

你的 `data/raw/demo.md` 已经存在。为了让短资料也产生多个块，这次临时使用 `chunk_size=40`、`overlap=10`。

```powershell
.\.venv\Scripts\python.exe -c "from pathlib import Path; from agent.rag.loading.loader import load_documents; from agent.rag.chunking.splitter import split_documents_by_characters; docs = load_documents(Path('data/raw/demo.md')); chunks = split_documents_by_characters(docs, 40, 10); print('\n'.join(f'{c.locator} | {c.text!r}' for c in chunks))"
```

观察三个方面：

1. 能看到多个片段，而不是整篇原文都放在一个块中。
2. 相邻窗口有重复字符，末尾内容保留。
3. locator 对应原文件中的行号范围。

`!r` 会将换行显示为 `\n`，方便在终端看清片段边界。实际保存的字符串仍包含真实换行。

如果使用默认的 600 字符，而资料本身不足 600 字符，只有一个 Chunk 是正常结果。

## 9. 本课验收

| 检查项 | 预期结果 |
| --- | --- |
| `abcdefghij`，参数 6 / 2 | 两块：abcdef、efghij |
| 文本不足一块 | 返回一个保留完整内容的块 |
| 空列表或全空白文本 | 返回空列表 |
| overlap=0 | 窗口之间没有重叠 |
| overlap >= chunk_size 或为负数 | 明确报错 |
| 相同输入重复运行 | chunk_id 保持一致 |
| 相同文本来自不同 source_id | chunk_id 不同 |
| 多行文档 | 原文件、原文片段和行号能够对应 |

暂时的固定字符分块可能切开句子、代码块或标题。这是后续可以通过实验改进的地方；先确保这个基础版本的内容和位置都正确。

## 10. 下一步

完成这一课后，你已经得到：

```text
文件 → Document → list[Chunk]
```

下一课再把每个 Chunk 的 text 传给 Embedding 服务，学习向量的输入输出、批量处理和查询与文档模型一致性。
