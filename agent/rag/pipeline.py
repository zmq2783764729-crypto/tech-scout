import asyncio
from pathlib import Path

from agent.rag.loading.loader import load_documents
from agent.rag.chunking.splitter import split_documents_by_characters
from agent.rag.embedding.embedder import Embedder
from agent.rag.storage.vector_store import VectorStore
from agent.rag.retrieval.retriever import retrieve as retrieve_evidence
from agent.schemas import Evidence


class RAGPipeline:  # RAG 统一入口：导入文件、检索证据
    def __init__(self, embedder: Embedder, store: VectorStore):
        self.embedder = embedder
        self.store = store

    async def ingest(self, path: Path) -> int:
        """导入一个文件，返回本次处理的文本块数量。"""
        documents = load_documents(path)
        chunks = split_documents_by_characters(documents)
        vectors = await self.embedder.embed([chunk.text for chunk in chunks])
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
    async def main():
        store = VectorStore()
        rag = RAGPipeline(Embedder(), store)

        try:
            # 演示文件导入
            path = Path(__file__).resolve().parents[2] / "data/raw/demo.md"
            count = await rag.ingest(path)
            print(f"本次处理了 {count} 个文本块")

            # 演示问题检索
            results = await rag.retrieve("耗时任务应该怎么处理？", top_k=3)

            for item in results:
                print(f"\n[{item.evidence_id}]")
                print(f"来源：{item.source}，位置：{item.locator}")
                print(item.text)
        finally:
            store.client.close()

    asyncio.run(main())