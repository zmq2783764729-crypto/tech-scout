import asyncio

from agent.rag.embedding.embedder import Embedder
from agent.rag.storage.vector_store import VectorStore
from agent.schemas import Evidence


async def retrieve(query, embedder, store, top_k=5):
    vectors = await embedder.embed([query])

    results = store.client.search(
        collection_name=store.collection_name,
        data=vectors,
        anns_field="vector",
        limit=top_k * 3,
        output_fields=["text", "source_id", "source", "locator"],
    )

    evidence_list = []

    for hit in results[0]:
        row = hit["entity"]
        section = row["locator"].lower()

        # 跳过参考文献章节，兼容大写标题和章节编号。
        if any(word in section for word in (
            "references", "bibliography", "参考文献"
        )):
            continue

        chunk_id = str(hit["chunk_id"])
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

    return evidence_list[:top_k]


if __name__ == "__main__":
    question = "变分量子算法中的贫瘠高原（barren plateaus）是什么？"
    store = VectorStore()

    try:
        evidence_list = asyncio.run(
            retrieve(
                query=question,
                embedder=Embedder(),
                store=store,
                top_k=3,
            )
        )

        print(f"问题：{question}")
        print(f"找到 {len(evidence_list)} 条相关内容")

        for index, evidence in enumerate(evidence_list, start=1):
            print(f"\n========== 第 {index} 条 ==========")
            print(f"来源：{evidence.source}")
            print(f"位置：{evidence.locator}")
            print(f"原文：\n{evidence.text}")

    finally:
        store.client.close()