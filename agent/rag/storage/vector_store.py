import os
from pathlib import Path

from dotenv import load_dotenv
from pymilvus import DataType, MilvusClient

from agent.schemas import Chunk


PROJECT_ROOT = Path(__file__).resolve().parents[3]
load_dotenv(PROJECT_ROOT / ".env")


class VectorStore:  # Milvus 存储：保存文本块、向量和来源信息
    def __init__(self):
        self.client = MilvusClient(
            uri=os.getenv("MILVUS_URI", "http://localhost:19530"),
            token=os.getenv("MILVUS_TOKEN", ""),
            db_name="default",
            timeout=30,
        )
        self.collection_name = os.getenv(
            "MILVUS_COLLECTION", "tech_docs_v1"
        )

    def upsert(self, chunks: list[Chunk], vectors: list[list[float]]) -> None:
        if len(chunks) != len(vectors):
            raise ValueError("文本块数量和向量数量必须一致")

        if not chunks:
            return

        # 第一次写入时创建集合，可以理解为创建一张表
        if not self.client.has_collection(self.collection_name):
            self.client.create_collection(
                collection_name=self.collection_name,
                dimension=len(vectors[0]),       # 使用实际向量维度
                primary_field_name="chunk_id",   # 用文本块 ID 作为主键
                id_type=DataType.VARCHAR,         # 主键是字符串
                max_length=64,
                auto_id=False,
                metric_type="COSINE",            # 后续使用余弦相似度检索
                enable_dynamic_field=True,       # 允许保存原文和来源等字段
                consistency_level="Strong",
            )

        # 一条记录对应一个文本块
        data = [
            {
                "chunk_id": chunk.chunk_id,
                "vector": vector,
                "text": chunk.text,
                "source_id": chunk.source_id,
                "source": chunk.source,
                "locator": chunk.locator,
            }
            for chunk, vector in zip(chunks, vectors)
        ]

        # 主键不存在就新增，已存在就更新
        self.client.upsert(
            collection_name=self.collection_name,
            data=data,
        )


if __name__ == "__main__":
    import asyncio

    from agent.rag.loading.loader import load_documents
    from agent.rag.chunking.splitter import split_documents_by_characters
    from agent.rag.embedding.embedder import Embedder

    async def main():
        documents = load_documents(PROJECT_ROOT / "data/raw/demo.md")
        chunks = split_documents_by_characters(documents)
        vectors = await Embedder().embed([chunk.text for chunk in chunks])

        store = VectorStore()
        try:
            store.upsert(chunks, vectors)
            print(f"写入完成，本次处理了 {len(chunks)} 个文本块")
        finally:
            store.client.close()

    asyncio.run(main())