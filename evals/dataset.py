"""只读取随项目提供的虚构资料。标注引用文件名和原文，允许后续替换分块方式。"""

from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
from typing import Literal
from unittest.mock import patch

from pydantic import BaseModel, Field

from agent.rag.chunking.splitter import split_documents_by_recursive_characters
from agent.rag.loading import loader


ROOT = Path(__file__).resolve().parent
CORPUS = ROOT / "corpus"


class Reference(BaseModel):
    source: str
    quote: str = Field(min_length=1)

    def found_in(self, hits):
        return any(hit.source == self.source and self.quote in hit.text for hit in hits)


class Case(BaseModel):
    id: str
    split: Literal["dev", "test"]
    kind: Literal["fact", "compare", "missing", "condition"]
    question: str = Field(min_length=3)
    evidence: list[Reference]
    expected: str
    missing: str


def load_dataset():
    # 只在命令行评测进程的同步加载期间切换资料根目录，复用生产加载器。
    with patch.object(loader, "RAW_ROOT", CORPUS):
        documents = [doc for path in sorted(CORPUS.glob("*.md")) for doc in loader.load_documents(path)]
    sources = {doc.source: doc.text for doc in documents}
    cases = [Case.model_validate_json(line)
             for line in (ROOT / "cases.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    if not cases or len({case.id for case in cases}) != len(cases):
        raise ValueError("题库为空或存在重复题号")
    for case in cases:
        if (case.kind == "missing") != bool(case.missing) or (not case.evidence and not case.missing):
            raise ValueError(f"{case.id} 需要核对资料缺口和证据标注")
        for ref in case.evidence:
            if ref.quote not in sources.get(ref.source, ""):
                raise ValueError(f"{case.id} 的原文不存在于 {ref.source} 中：{ref.quote}")
    chunks = split_documents_by_recursive_characters(documents)
    print(f"{len(documents)} 份资料，{len(chunks)} 个文本块，{len(cases)} 道题，"
          f"分组 {dict(Counter(case.split for case in cases))}")
    return cases, chunks


def collection_name(chunks):
    # 内容、分块结果或模型变化时换集合，严禁与应用的集合重名。
    signature = [os.environ["EMBEDDING_MODEL"], os.environ["EMBEDDING_BASE_URL"],
                 *[chunk.chunk_id for chunk in chunks]]
    digest = sha256(json.dumps(signature).encode()).hexdigest()[:16]
    name = "tech_scout_eval_" + digest
    if name == os.getenv("MILVUS_COLLECTION", "tech_docs_v1"):
        raise ValueError("评测集合与日常知识库同名，请检查 MILVUS_COLLECTION。")
    return name


async def index_corpus(store, embedder, chunks):
    name = collection_name(chunks)
    store.collection_name = name
    expected = {chunk.chunk_id for chunk in chunks}
    existing = set()
    if store.client.has_collection(name):
        rows = store.client.query(collection_name=name, filter="", output_fields=["chunk_id"],
                                  limit=len(chunks) + 1, consistency_level="Strong")
        existing = {row["chunk_id"] for row in rows}
        if existing - expected:
            raise ValueError("评测集合中存在其他文本块，已停止写入。")
    pending = [chunk for chunk in chunks if chunk.chunk_id not in existing]
    if pending:
        vectors = await embedder.embed([chunk.text for chunk in pending])
        store.upsert(pending, vectors)
    print(f"评测集合 {name}，复用 {len(existing)} 块，新写入 {len(pending)} 块。")
