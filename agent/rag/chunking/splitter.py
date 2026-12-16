import re
from hashlib import sha256

import numpy as np
from langchain_text_splitters import RecursiveCharacterTextSplitter

from agent.rag.embedding.embedder import Embedder
from agent.schemas import Chunk, Document


def _split_ranges(document, ranges, chunk_size, overlap=0):
    """共用步骤：对原文区间限长，生成稳定 ID，并保存全文行号。"""
    if chunk_size <= 0 or not 0 <= overlap < chunk_size:
        raise ValueError("要求 chunk_size > 0，且 0 <= overlap < chunk_size")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=overlap,
        separators=["\n\n", "\n", "。", "！", "？", ". ", "! ", "? ", " ", ""],
        keep_separator="end",
        add_start_index=True,
        strip_whitespace=False,
    )

    chunks = []

    for left, right in ranges:
        for part in splitter.create_documents([document.text[left:right]]):
            text = part.page_content
            if not text.strip():
                continue

            start = left + part.metadata["start_index"]
            end = start + len(text)

            identity = f"{document.source_id}:{start}:{end}:{text}"
            first = document.text.count("\n", 0, start) + 1
            last = document.text.count("\n", 0, end - 1) + 1

            chunks.append(Chunk(
                chunk_id="chunk-" + sha256(identity.encode()).hexdigest()[:24],
                source_id=document.source_id,
                source=document.source,
                locator=f"L{first}-L{last}",
                text=text,
            ))

    return chunks


def split_documents_by_recursive_characters(  # 递归字符分块
    documents: list[Document],
    chunk_size: int = 600,
    overlap: int = 100,
) -> list[Chunk]:
    """适合普通技术文档、长文章、中英文混合文本，可作为默认策略。

    优先保留段落、换行和句子边界，超长内容才继续拆小。
    大小按字符数计算，overlap 是目标重叠长度，
    不保证每块都恰好重叠指定字符数。
    """
    chunks = []

    for document in documents:
        chunks.extend(_split_ranges(
            document, [(0, len(document.text))], chunk_size, overlap
        ))

    return chunks


def split_documents_by_markdown_headings(  # Markdown 标题分块
    documents: list[Document],
    chunk_size: int = 600,
    overlap: int = 100,
) -> list[Chunk]:
    """适合有清晰标题的 Markdown 技术手册、教程、项目文档。

    按 # 到 ###### 起新块，忽略围栏代码中的标题。
    长章节递归限长，重叠只发生在同一章节内部。
    标题保留在原文中，但不重复附加到后续块。
    TXT 自动使用递归分块。
    """
    chunks = []

    for document in documents:
        boundaries, offset, fence = [0], 0, ""

        if document.source.lower().endswith(".md"):
            for line in document.text.splitlines(keepends=True):
                marker = re.match(r"^ {0,3}(`{3,}|~{3,})(.*)", line)

                if fence:
                    if (
                        marker
                        and marker[1][0] == fence[0]
                        and len(marker[1]) >= len(fence)
                        and not marker[2].strip()
                    ):
                        fence = ""

                elif marker:
                    fence = marker[1]

                elif offset and re.match(r"^ {0,3}#{1,6}(?:[ \t]|\r?$)", line):
                    boundaries.append(offset)

                offset += len(line)

        boundaries.append(len(document.text))

        chunks.extend(_split_ranges(
            document, zip(boundaries, boundaries[1:]), chunk_size, overlap
        ))

    return chunks


async def split_documents_by_semantics(  # 语义分块
    documents: list[Document],
    embedder: Embedder,
    chunk_size: int = 600,
    similarity_threshold: float = 0.75,
) -> list[Chunk]:
    """适合标题不清晰、话题自然转换的说明文章和知识笔记。

    调用现有 Embedding 服务，按相邻句子的余弦相似度决定断点。
    阈值越高越容易切分，需要用自己的资料调参。
    不适合代码或表格为主的文档。
    话题块间不加重叠，超长块递归限长。
    此策略会额外消耗向量 API 用量。
    """
    if chunk_size <= 0 or not 0 <= similarity_threshold <= 1:
        raise ValueError(
            "要求 chunk_size > 0，且 0 <= similarity_threshold <= 1"
        )

    chunks = []

    for document in documents:
        text = document.text

        # 基础中英文断句，保留原文位置。
        stops = [
            0,
            *[
                match.end()
                for match in re.finditer(
                    r"[。！？!?]+|\.(?=\s|$)|\r?\n[ \t]*\r?\n", text
                )
            ],
            len(text),
        ]

        # 过长单句先限长，防止发送过大的 Embedding 输入。
        units = []
        for left, right in zip(stops, stops[1:]):
            for start in range(left, right, chunk_size):
                end = min(start + chunk_size, right)
                if text[start:end].strip():
                    units.append((start, end))

        boundaries = [0]

        if len(units) > 1:
            vectors = np.asarray(
                await embedder.embed(
                    [text[start:end] for start, end in units]
                ),
                dtype=float,
            )

            if (
                vectors.ndim != 2
                or len(vectors) != len(units)
                or not np.isfinite(vectors).all()
            ):
                raise ValueError("Embedding 返回的向量数量、维度或数值异常")

            norms = np.linalg.norm(vectors, axis=1, keepdims=True)
            if (norms == 0).any():
                raise ValueError("Embedding 返回了零向量")

            # 向量归一化后，点积就是余弦相似度。
            vectors = vectors / norms
            similarities = np.sum(vectors[:-1] * vectors[1:], axis=1)

            for index, similarity in enumerate(similarities, start=1):
                if similarity < similarity_threshold:
                    boundaries.append(units[index][0])

        boundaries.append(len(text))

        chunks.extend(_split_ranges(
            document, zip(boundaries, boundaries[1:]), chunk_size
        ))

    return chunks