from hashlib import sha256

from agent.schemas import Chunk, Document


def split_documents_by_characters(  # 固定字符窗口分块：按字符数切分，相邻块可重叠
    documents: list[Document],
    chunk_size: int = 600,
    overlap: int = 100,
) -> list[Chunk]:
    """将完整文档按字符数分块，保留来源和原文行号。"""

    if chunk_size <= 0:
        raise ValueError("chunk_size 必须大于 0")

    if not 0 <= overlap < chunk_size:
        raise ValueError("overlap 必须大于等于 0，并且小于 chunk_size")

    chunks: list[Chunk] = []

    for document in documents:
        text = document.text
        start = 0

        while start < len(text):
            # 截取当前窗口内的文本
            end = min(start + chunk_size, len(text))
            piece = text[start:end]

            # 跳过纯空白块，保存时保留原始格式
            if piece.strip():
                # 根据来源、位置和内容生成稳定的分块 ID
                identity = f"{document.source_id}:{start}:{end}:{piece}"
                chunk_id = (
                    "chunk-"
                    + sha256(identity.encode("utf-8")).hexdigest()[:24]
                )

                # 计算当前块在完整原文中的起止行号
                first_line = text.count("\n", 0, start) + 1
                last_line = text.count("\n", 0, end - 1) + 1

                chunks.append(
                    Chunk(
                        source_id=document.source_id,
                        source=document.source,
                        locator=f"L{first_line}-L{last_line}",
                        text=piece,
                        chunk_id=chunk_id,
                    )
                )

            # 当前块已经覆盖到文档末尾
            if end == len(text):
                break

            # 向前移动窗口，保留指定长度的重叠内容
            start = end - overlap

    return chunks