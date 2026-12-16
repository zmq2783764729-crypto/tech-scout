import argparse
import asyncio
import os
from pathlib import Path

from agent.rag.chunking.splitter import (
    split_documents_by_markdown_headings,
    split_documents_by_recursive_characters,
    split_documents_by_semantics,
)
from agent.rag.embedding.embedder import Embedder
from agent.rag.loading.loader import load_documents
from agent.rag.retrieval.retriever import retrieve as retrieve_evidence
from agent.rag.storage.vector_store import VectorStore
from agent.schemas import Evidence


class RAGPipeline:
    """统一入口：选择分块方式、向量化、入库和检索。"""

    def __init__(
        self,
        embedder: Embedder,
        store: VectorStore,
        strategy: str | None = None,
    ):
        self.embedder = embedder
        self.store = store

        # 优先使用传入的策略，其次读取 .env，默认递归分块。
        self.strategy = (
            strategy or os.getenv("CHUNKING_STRATEGY", "recursive")
        ).strip().lower()

        if self.strategy not in {"recursive", "markdown", "semantic"}:
            raise ValueError("分块策略只支持 recursive、markdown、semantic")

    async def ingest(self, path: Path, *, use_ocr: bool = False) -> int:
        """导入文件；PDF 自动走论文解析，TXT/MD 使用所选策略。"""
        path = Path(path).resolve()

        if path.suffix.lower() == ".pdf":
            # 只有导入 PDF 时才加载 Docling 相关依赖。
            from agent.rag.chunking.pdf_splitter import split_pdf_by_structure

            # PDF 解析耗时，放到线程中执行，避免阻塞异步事件循环。
            chunks = await asyncio.to_thread(
                split_pdf_by_structure,
                path,
                use_ocr=use_ocr,
            )

        else:
            documents = load_documents(path)

            if self.strategy == "recursive":
                chunks = split_documents_by_recursive_characters(documents)

            elif self.strategy == "markdown":
                chunks = split_documents_by_markdown_headings(documents)

            else:
                chunks = await split_documents_by_semantics(
                    documents, self.embedder
                )

        if not chunks:
            return 0

        # 所有策略都返回 Chunk，后续处理共用。
        vectors = await self.embedder.embed(
            [chunk.text for chunk in chunks]
        )
        self.store.upsert(chunks, vectors)

        return len(chunks)

    async def retrieve(self, query: str, top_k: int = 5) -> list[Evidence]:
        """根据问题检索相关原文和来源。"""
        return await retrieve_evidence(
            query=query,
            embedder=self.embedder,
            store=self.store,
            top_k=top_k,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="将本地文档导入知识库")
    parser.add_argument("path", type=Path)
    parser.add_argument(
        "--strategy",
        choices=["recursive", "markdown", "semantic"],
    )
    parser.add_argument("--ocr", action="store_true")
    args = parser.parse_args()

    async def main():
        store = VectorStore()

        try:
            rag = RAGPipeline(Embedder(), store, strategy=args.strategy)
            count = await rag.ingest(args.path, use_ocr=args.ocr)
            print(f"导入完成，处理了 {count} 个文本块")

        finally:
            store.client.close()

    asyncio.run(main())