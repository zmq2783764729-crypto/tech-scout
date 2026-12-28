import argparse
import asyncio
from getpass import getpass
import os
from pathlib import Path

import httpx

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
from agent.telemetry import span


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

        with span("rag.chunk") as step:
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
            step["items"] = len(chunks)

        if not chunks:
            return 0

        # 所有策略都返回 Chunk，后续处理共用。
        vectors = await self.embedder.embed(
            [chunk.text for chunk in chunks]
        )
        with span("milvus.upsert", items=len(chunks)):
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


def main():
    """命令行与网页共用 FastAPI 身份认证、文档登记和入库流程。"""
    parser = argparse.ArgumentParser(description="将文件导入当前账号的私人知识库")
    parser.add_argument("path", type=Path)
    parser.add_argument("--strategy", choices=["recursive", "markdown", "semantic"])
    parser.add_argument("--ocr", action="store_true")
    args = parser.parse_args()
    if not args.path.is_file():
        parser.error("找不到要导入的文件")

    params = {"filename": args.path.name, "ocr": args.ocr}
    if args.strategy:
        params["strategy"] = args.strategy
    username = input("TechScout 用户名：").strip()
    try:
        with httpx.Client(base_url="http://127.0.0.1:8000", trust_env=False, timeout=600) as client:
            auth = client.post("/api/auth/login", json={"username": username, "password": getpass("密码：")})
            auth.raise_for_status()
            token = auth.json()["access_token"]
            with args.path.open("rb") as file:
                result = client.post(
                    "/api/knowledge/me/import", params=params, content=file,
                    headers={"Authorization": f"Bearer {token}", "Content-Type": "application/octet-stream"},
                )
            result.raise_for_status()
            data = result.json()
    except httpx.HTTPStatusError as exc:
        message = None
        if "application/json" in exc.response.headers.get("content-type", ""):
            message = exc.response.json().get("detail")
        parser.error(message if isinstance(message, str) else f"请求失败（HTTP {exc.response.status_code}）")
    except httpx.RequestError:
        parser.error("无法连接本地服务或请求超时，请确认 FastAPI 已启动并检查导入记录。")
    status = "已导入过" if data["duplicate"] else "导入完成"
    print(f"{status}，共 {data['document']['chunk_count']} 个文本块")


if __name__ == "__main__":
    main()
