from agent.rag.embedding.embedder import Embedder
from agent.rag.reranking.reranker import rerank
from agent.rag.storage.vector_store import VectorStore
from agent.schemas import Evidence
from agent.telemetry import span


async def retrieve(query, embedder, store, top_k=5):

    # 集合不存在时直接返回
    if not store.client.has_collection(
        collection_name=store.collection_name
    ):
        return []

    # 用户问题向量化
    vectors = await embedder.embed([query])

    # 向量召回，同时进行用户权限过滤
    with span("milvus.search", "retriever") as step:
        results = store.client.search(
            collection_name=store.collection_name,
            data=vectors,
            anns_field="vector",
            filter=store.search_filter,
            limit=20,
            output_fields=[
                "text",
                "source_id",
                "source",
                "locator",
            ],
        )
        step["hits"] = len(results[0])

    evidence_list = []

    for hit in results[0]:

        row = hit["entity"]
        section = row["locator"].lower()

        # 过滤论文参考文献部分
        if any(
            word in section
            for word in (
                "references",
                "bibliography",
                "参考文献",
            )
        ):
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

    # 对当前用户召回的证据执行重排序
    return await rerank(
        query,
        evidence_list,
        top_n=top_k,
    )
