from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.models import KnowledgeDocument


def get_document(
    db: Session,
    user_id: int,
    filename: str,
) -> KnowledgeDocument | None:
    """查询当前用户的指定文档，用于文件查重"""

    statement = select(KnowledgeDocument).where(
        KnowledgeDocument.user_id == user_id,
        KnowledgeDocument.filename_key == filename.casefold(),
    )

    return db.scalar(statement)


def list_documents(
    db: Session,
    user_id: int,
) -> list[KnowledgeDocument]:
    """查询当前用户的所有知识库文档"""

    statement = (
        select(KnowledgeDocument)
        .where(KnowledgeDocument.user_id == user_id)
        .order_by(KnowledgeDocument.created_at.desc())
    )

    return list(db.scalars(statement))


def create_document(
    db: Session,
    user_id: int,
    filename: str,
    sha256: str,
    size_bytes: int,
    collection: str,
    embedding_model: str,
    paper: dict | None = None,
) -> KnowledgeDocument:
    """创建文档记录，初始状态为处理中"""

    document = KnowledgeDocument(
        user_id=user_id,
        filename=filename,
        filename_key=filename.casefold(),
        sha256=sha256,
        size_bytes=size_bytes,
        collection=collection,
        embedding_model=embedding_model,
        paper=paper,
    )

    db.add(document)
    db.flush()

    return document