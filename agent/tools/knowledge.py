"""知识库工具只返回真实证据，模型不能修改程序保存的原文和引用 ID。"""


class KnowledgeTools:
    def __init__(self, rag=None, evidence=None):
        self.rag = rag
        self.evidence = dict(evidence or {})
        self.retrieved = False

    async def retrieve_knowledge(self, query: str, top_k: int | None = None):
        self.retrieved = True
        hits = await self.rag.retrieve(query, top_k=top_k)
        self.evidence.update((item.evidence_id, item) for item in hits)
        return {"evidence": [item.model_dump() for item in hits]}

    async def read_evidence(self, evidence_id: str):
        if evidence_id not in self.evidence:
            raise ValueError("没有该证据 ID，请使用已获得的真实 ID")
        return self.evidence[evidence_id].model_dump()
