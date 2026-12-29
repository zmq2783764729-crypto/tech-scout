import asyncio
import os

from agent.rag.embedding.embedder import Embedder
from agent.rag.reranking.reranker import rerank
from agent.rag.retrieval.multi_query import expand, fuse
from agent.rag.storage.vector_store import VectorStore
from agent.schemas import Evidence
from agent.telemetry import span


async def retrieve(query: str, embedder: Embedder, store: VectorStore, top_k: int | None = None):
    if not await asyncio.to_thread(store.client.has_collection, collection_name=store.collection_name):
        return []

    enabled = os.getenv("RAG_MULTI_QUERY", "false").strip().lower() == "true"
    queries = await expand(query) if enabled else [query]
    vectors = await embedder.embed(queries)
    # 一次批量检索所有查询，共用当前用户的权限过滤条件。
    with span("milvus.search", "retriever", items=len(queries)) as step:
        groups = await asyncio.to_thread(
            store.client.search, collection_name=store.collection_name, data=vectors,
            anns_field="vector", filter=store.search_filter, limit=20,
            output_fields=["text", "source_id", "source", "locator"])
        rows, rankings = {}, []
        for hits in groups:
            keys = {}
            for hit in hits:
                row = hit["entity"]
                if not any(word in row["locator"].lower() for word in ("references", "bibliography", "参考文献")):
                    keys[str(hit["chunk_id"])] = row
            rows.update(keys)
            rankings.append(list(keys))
        selected = fuse(rankings)
        step["hits"] = len(selected)

    evidence = [Evidence(evidence_id=f"E-{key}", chunk_id=key, **rows[key]) for key in selected]
    return await rerank(query, evidence, top_n=top_k)
