import asyncio

from agent.rag.embedding.embedder import Embedder
from agent.rag.storage.vector_store import VectorStore
from agent.schemas import Evidence


async def retrieve(query, embedder, store, top_k=5):
    # 1. 把问题转换成向量
    vectors = await embedder.embed([query])

    # 2. 调用 Milvus，查找相似文本块
    results = store.client.search(
        collection_name=store.collection_name,
        data=vectors,
        anns_field="vector",
        limit=top_k,
        output_fields=["text", "source_id", "source", "locator"],
    )

    # 3. 整理原文和来源
    evidence_list = []

    for hit in results[0]:
        row = hit["entity"]
        chunk_id = str(hit["chunk_id"])  # 使用实际主键名

        evidence_list.append(
            Evidence(
                evidence_id=f"E-{chunk_id}",
                chunk_id=chunk_id,
                text=row["text"],
                source_id=row["source_id"],
                source=row["source"],
                locator=row["locator"],
            )
        )

    return evidence_list


if __name__ == "__main__":
    store = VectorStore()
    try:
        results = asyncio.run(
            retrieve("耗时任务应该怎么处理？", Embedder(), store, top_k=3)
        )
        for item in results:
            print(f"{item.source} {item.locator}\n{item.text}\n")
    finally:
        store.client.close()