"""本地资料导入：保存文件、调用现有 RAG、记录可重试的导入结果。"""

import asyncio
from datetime import datetime, timezone
from hashlib import file_digest, sha256
import os
from pathlib import Path
import re
from threading import Lock
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from backend.observability import observe
from agent.telemetry import span
from sqlalchemy.orm import Session

from agent.rag.embedding.embedder import Embedder
from agent.rag.loading.loader import RAW_ROOT
from agent.rag.pipeline import RAGPipeline
from agent.rag.storage.vector_store import PRIVATE_COLLECTION, VectorStore
from backend.database.connection import SessionLocal, get_db
from backend.models import User
from backend.repositories import document as doc_repo
from backend.router.auth import get_current_user, get_current_user_id

router = APIRouter(prefix="/api/knowledge", tags=["knowledge"])
MAX_FILE_BYTES = 2 * 1024 * 1024
MAX_PDF_BYTES = 20 * 1024 * 1024
SUPPORTED_EXTENSIONS = {".txt", ".md", ".pdf"}
ChunkStrategy = Literal["recursive", "markdown", "semantic"]
IMPORT_LOCK = Lock()
IMPORT_ERROR = "导入未完成，请确认文件可正常读取、Milvus 正在运行且 Embedding 配置可用后重试。"


def validate_filename(filename: str) -> None:
    """只接受单层文件名，避免 Windows 路径、设备名和备用数据流。"""
    invalid = re.search(r'[<>:"/\\|?*\x00-\x1f\x7f]', filename)
    device = re.fullmatch(
        r"CON|PRN|AUX|NUL|CLOCK\$|CONIN\$|CONOUT\$|COM[1-9¹²³]|LPT[1-9¹²³]",
        filename.split(".", 1)[0].rstrip(" ").upper(),
    )
    if not filename or len(filename) > 180 or invalid or device or filename.endswith((" ", ".")):
        raise HTTPException(400, "文件名无效，请使用普通的 TXT、Markdown 或 PDF 文件名。")
    if Path(filename).suffix.lower() not in SUPPORTED_EXTENSIONS:
        raise HTTPException(415, "目前只支持 .txt、.md 和 .pdf 文件。")


def digest_file(path: Path) -> str:
    with path.open("rb") as source:
        return file_digest(source, "sha256").hexdigest()


def ingest_document(
    path: Path,
    *,
    user_id: int,
    document_id: str,
    strategy: ChunkStrategy | None = None,
    ocr: bool = False,
) -> int:
    """执行文档分块、向量化和入库"""

    async def ingest():

        store = VectorStore(
            user_id=user_id,
            document_id=document_id,
        )

        try:
            pipeline = RAGPipeline(Embedder(), store, strategy)

            with span("rag.ingest"):
                return await pipeline.ingest(path, use_ocr=ocr)

        finally:
            store.client.close()

    return asyncio.run(ingest())


async def read_upload(request: Request, filename: str) -> bytes:
    validate_filename(filename)
    is_pdf = Path(filename).suffix.lower() == ".pdf"
    limit = MAX_PDF_BYTES if is_pdf else MAX_FILE_BYTES
    content = bytearray()
    async for part in request.stream():
        if len(content) + len(part) > limit:
            raise HTTPException(413, f"单个文件不能超过 {limit // 1024 // 1024} MiB。")
        content.extend(part)

    if is_pdf:
        # PDF 是二进制文件；实际的版面解析交给现有 RAG 流水线。
        if b"%PDF-" not in content[:1024]:
            raise HTTPException(400, "文件内容不是 PDF，请选择可正常打开的 PDF 文件。")
    else:
        try:
            text = content.decode("utf-8-sig")
        except UnicodeDecodeError:
            raise HTTPException(415, "文件编码应为 UTF-8，请转换编码后重新导入。") from None
        if not text.strip() or "\x00" in text:
            raise HTTPException(400, "请上传非空的纯文本资料。")
    return bytes(content)


def document_view(doc):
    """将数据库文档对象转换为接口返回数据"""

    imported_at = doc.imported_at
    # 导入时间统一写入 UTC。SQLite 读取时会丢失时区信息。
    if imported_at is not None and imported_at.tzinfo is None:
        imported_at = imported_at.replace(tzinfo=timezone.utc)

    return {
        "id": doc.id,
        "name": doc.filename,
        "status": doc.status,
        "chunk_count": doc.chunk_count,
        "size_bytes": doc.size_bytes,
        "imported_at": imported_at,
        "error": doc.error,
        "paper": doc.paper,
    }


def indexed_paper(user_id: int, filename: str, paper_id: str) -> dict | None:
    """仅复用本账号已成功导入、索引配置和原文件均未变化的论文。"""
    with SessionLocal() as db:
        doc = doc_repo.get_document(db, user_id, filename)
        if not doc or doc.status != "indexed" or (doc.paper or {}).get("paper_id") != paper_id:
            return None
        if doc.collection != PRIVATE_COLLECTION or doc.embedding_model != os.environ["EMBEDDING_MODEL"]:
            return None
        path = RAW_ROOT.resolve() / str(user_id) / doc.filename
        if path.is_file() and path.resolve() == path and digest_file(path) == doc.sha256:
            return document_view(doc)
    return None


def import_private(
    user_id: int,
    filename: str,
    content: bytes,
    paper: dict | None = None,
    *,
    strategy: ChunkStrategy | None = None,
    ocr: bool = False,
):
    """将文档导入当前用户的私人知识库"""

    if type(user_id) is not int or user_id <= 0:
        raise ValueError("文档必须归属登录用户")
    validate_filename(filename)

    digest = sha256(content).hexdigest()
    model = os.environ["EMBEDDING_MODEL"]

    with IMPORT_LOCK, SessionLocal() as db:

        # 1. 查询当前用户是否已经上传过该文件
        doc = doc_repo.get_document(db, user_id, filename)

        if doc:
            if doc.sha256 != digest:
                raise HTTPException(409, "同名文件内容不同，请更名后上传")

            if (
                doc.collection != PRIVATE_COLLECTION
                or doc.embedding_model != model
            ):
                raise HTTPException(409, "索引配置已变化，请先迁移索引")

            filename = doc.filename

        # 2. 每个用户拥有独立的文件目录
        folder = RAW_ROOT.resolve() / str(user_id)
        path = folder / filename

        if path.is_symlink() or path.resolve() != path:
            raise HTTPException(400, "文件路径无效")

        if path.exists():

            if not path.is_file() or digest_file(path) != digest:
                raise HTTPException(409, "本地文件冲突")

            if doc and doc.status == "indexed":
                if paper and not doc.paper:
                    doc.paper = paper
                    db.commit()
                return {
                    "document": document_view(doc),
                    "duplicate": True,
                }

        # 3. 创建PostgreSQL文档记录
        if doc is None:
            doc = doc_repo.create_document(
                db=db,
                user_id=user_id,
                filename=filename,
                sha256=digest,
                size_bytes=len(content),
                collection=PRIVATE_COLLECTION,
                embedding_model=model,
                paper=paper,
            )

        if paper:
            doc.paper = paper
        doc.status = "processing"
        doc.error = None
        db.commit()

        try:
            # 4. 保存原始文件
            folder.mkdir(parents=True, exist_ok=True)

            if not path.exists():
                with path.open("xb") as file:
                    file.write(content)

            # 5. 调用RAG流水线
            count = ingest_document(
                path,
                user_id=user_id,
                document_id=doc.id,
                strategy=strategy,
                ocr=ocr,
            )

            if count < 1:
                raise ValueError("文档没有有效分块")

        except Exception as exc:

            # 6. 记录导入失败，允许重新上传
            doc.status = "failed"
            doc.error = IMPORT_ERROR
            db.commit()

            raise HTTPException(503, IMPORT_ERROR) from exc

        # 7. 更新导入成功状态
        doc.status = "indexed"
        doc.chunk_count = count
        doc.imported_at = datetime.now(timezone.utc)

        db.commit()

        return {
            "document": document_view(doc),
            "duplicate": False,
        }


@router.get("/me/documents")
def my_documents(
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """查询当前用户的知识库文档"""

    docs = doc_repo.list_documents(db, user.id)

    return {
        "documents": [document_view(doc) for doc in docs],
        "max_file_bytes": MAX_FILE_BYTES,
        "max_pdf_bytes": MAX_PDF_BYTES,
    }


@router.post("/me/import")
async def upload_private(
    request: Request,
    response: Response,
    filename: str,
    user_id: int = Depends(get_current_user_id),
    strategy: ChunkStrategy | None = None,
    ocr: bool = False,
):
    """网页和命令行共用的私人文档入口。"""
    async with observe(user_id, "document_import", response) as trace:
        content = await read_upload(request, filename)
        result = await asyncio.to_thread(
            import_private, user_id, filename, content, strategy=strategy, ocr=ocr,
        )
        trace.root["outcome"] = "duplicate" if result["duplicate"] else "indexed"
        return result
