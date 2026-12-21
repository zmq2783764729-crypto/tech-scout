from agent.rag.embedding.embedder import Embedder
from agent.rag.reranking.reranker import rerank
from agent.rag.storage.vector_store import VectorStore
from agent.schemas import Evidence


async def retrieve(query, embedder, store, top_k=5):
    if not store.client.has_collection(collection_name=store.collection_name):
        return []
    vectors = await embedder.embed([query])

    # 先召回较多候选，给重排序模型提供选择空间。
    results = store.client.search(
        collection_name=store.collection_name,
        data=vectors,
        anns_field="vector",
        limit=20,
        output_fields=["text", "source_id", "source", "locator"],
    )

    evidence_list = []

    for hit in results[0]:
        row = hit["entity"]
        section = row["locator"].lower()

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

    # 全部候选参与重排，最后才选出 top_k 条。
    return await rerank(query, evidence_list, top_n=top_k)
