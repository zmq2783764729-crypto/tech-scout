"""本地资料导入：保存文件、调用现有 RAG、记录可重试的导入结果。"""

import asyncio
from datetime import datetime, timezone
from hashlib import file_digest, sha256
import json
import os
from pathlib import Path
import re
from threading import Lock

from fastapi import APIRouter, HTTPException, Request

from agent.rag.embedding.embedder import Embedder
from agent.rag.loading.loader import RAW_ROOT
from agent.rag.pipeline import RAGPipeline
from agent.rag.storage.vector_store import VectorStore

router = APIRouter(prefix="/api/knowledge", tags=["knowledge"])
MANIFEST_PATH = Path(__file__).resolve().parents[1] / "data/index/knowledge_imports.json"
MAX_FILE_BYTES = 2 * 1024 * 1024
MAX_PDF_BYTES = 20 * 1024 * 1024
SUPPORTED_EXTENSIONS = {".txt", ".md", ".pdf"}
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


def read_manifest() -> dict:
    if not MANIFEST_PATH.exists():
        return {}
    try:
        records = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        if not isinstance(records, dict) or not all(
            isinstance(key, str) and isinstance(value, dict)
            and isinstance(value.get("sha256"), str)
            and value.get("status") in {"indexed", "failed"}
            for key, value in records.items()
        ):
            raise ValueError("Invalid manifest")
        return records
    except (OSError, ValueError):
        raise HTTPException(503, "导入记录无法读取，请检查或修复记录文件后重试。") from None


def write_manifest(records: dict) -> None:
    try:
        MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
        temporary = MANIFEST_PATH.with_suffix(".tmp")
        temporary.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
        temporary.replace(MANIFEST_PATH)
    except OSError:
        raise HTTPException(503, "导入记录保存失败，请检查本地目录权限后重试。") from None


def current_collection() -> str:
    return os.getenv("MILVUS_COLLECTION", "tech_docs_v1")


def digest_file(path: Path) -> str:
    with path.open("rb") as source:
        return file_digest(source, "sha256").hexdigest()


def document_info(path: Path, record: dict | None) -> dict:
    status, error = "untracked", None
    if record:
        status, error = record["status"], record.get("error")
        if digest_file(path) != record["sha256"]:
            status, error = "changed", "本地文件已修改，请换一个文件名导入新版本。"
        elif record.get("collection") != current_collection():
            status, error = "untracked", "当前知识库集合没有该文件的导入记录。"
        elif record.get("embedding_model", "") != os.getenv("EMBEDDING_MODEL", ""):
            status, error = "changed", "向量模型已变化，请切换到新集合后重新导入。"
    return {
        "name": path.name,
        "size_bytes": path.stat().st_size,
        "status": status,
        "chunk_count": record.get("chunk_count") if record and status == "indexed" else None,
        "imported_at": record.get("imported_at") if record else None,
        "error": error,
        "paper": record.get("paper") if record else None,
    }


def list_documents() -> dict:
    records = read_manifest()
    try:
        paths = sorted(RAW_ROOT.iterdir(), key=lambda path: path.name.casefold()) if RAW_ROOT.exists() else []
        documents = [
            document_info(path, records.get(path.name.casefold()))
            for path in paths
            if path.is_file() and not path.is_symlink()
            and path.resolve().parent == RAW_ROOT.resolve()
            and path.suffix.lower() in SUPPORTED_EXTENSIONS
        ]
        return {
            "documents": documents,
            "max_file_bytes": MAX_FILE_BYTES,
            "max_pdf_bytes": MAX_PDF_BYTES,
        }
    except OSError:
        raise HTTPException(503, "本地资料无法读取，请检查资料目录权限。") from None


def ingest_document(path: Path) -> int:
    """在工作线程内运行现有异步流水线，不阻塞网页的事件循环。"""
    async def ingest():
        store = VectorStore()
        try:
            return await RAGPipeline(Embedder(), store).ingest(path)
        finally:
            store.client.close()

    return asyncio.run(ingest())


def import_document(filename: str, content: bytes) -> dict:
    # 当前单进程服务串行入库，避免重复请求并发写同一文件或导入记录。
    with IMPORT_LOCK:
        records = read_manifest()
        path = RAW_ROOT / filename
        if path.is_symlink() or path.resolve().parent != RAW_ROOT.resolve():
            raise HTTPException(400, "不能向资料目录以外的位置导入文件。")
        digest = sha256(content).hexdigest()
        record = records.get(filename.casefold())
        try:
            if path.exists() and (not path.is_file() or digest_file(path) != digest):
                raise HTTPException(409, "已有同名且内容不同的文件，请更名后导入。")
            if record and record["sha256"] != digest:
                raise HTTPException(409, "已有该文件的旧版导入记录，请更名后导入新版本。")
            if record and record.get("collection") == current_collection():
                if record.get("embedding_model", "") != os.getenv("EMBEDDING_MODEL", ""):
                    raise HTTPException(409, "向量模型已变化，请切换到新集合后重新导入。")
                if record["status"] == "indexed" and path.is_file():
                    return {"document": document_info(path, record), "duplicate": True}
            RAW_ROOT.mkdir(parents=True, exist_ok=True)
            if not path.exists():
                with path.open("xb") as target:
                    target.write(content)
        except OSError:
            raise HTTPException(503, "无法保存资料，请检查本地目录权限后重试。") from None

        record = {
            "sha256": digest, "collection": current_collection(),
            "embedding_model": os.getenv("EMBEDDING_MODEL", ""),
            "status": "failed", "chunk_count": None, "imported_at": None, "error": IMPORT_ERROR,
        }
        try:
            count = ingest_document(path)
            if not isinstance(count, int) or count < 1:
                raise ValueError("No indexed chunks")
        except Exception:
            records[filename.casefold()] = record
            write_manifest(records)
            raise HTTPException(503, IMPORT_ERROR) from None

        record.update(status="indexed", chunk_count=count, error=None,
                      imported_at=datetime.now(timezone.utc).isoformat())
        records[filename.casefold()] = record
        write_manifest(records)
        return {"document": document_info(path, record), "duplicate": False}


@router.get("/documents")
async def get_documents():
    return await asyncio.to_thread(list_documents)


@router.post("/import")
async def upload_document(request: Request, filename: str):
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
    return await asyncio.to_thread(import_document, filename, bytes(content))
