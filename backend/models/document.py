from datetime import datetime
from uuid import uuid4

from sqlalchemy import (
    JSON,
    DateTime,
    ForeignKey,
    String,
    Text,
    UniqueConstraint,
    func,
)
from sqlalchemy.orm import Mapped, mapped_column

from backend.database.base import Base


class KnowledgeDocument(Base):
    """用户知识库文档表"""

    __tablename__ = "documents"

    # 同一个用户不能重复创建同名文档
    __table_args__ = (
        UniqueConstraint(
            "user_id",
            "filename_key",
            name="uq_documents_user_filename",
        ),
    )

    # 文档唯一ID
    id: Mapped[str] = mapped_column(
        String(36),
        primary_key=True,
        default=lambda: str(uuid4()),
    )

    # 文档所属用户
    user_id: Mapped[int] = mapped_column(
        ForeignKey("users.id")
    )

    # 原始文件名
    filename: Mapped[str] = mapped_column(String(180))

    # 标准化文件名，用于忽略大小写进行查重
    filename_key: Mapped[str] = mapped_column(Text)

    # 文件内容哈希
    sha256: Mapped[str] = mapped_column(String(64))

    # 文件大小，单位为字节
    size_bytes: Mapped[int]

    # Milvus集合名称
    collection: Mapped[str] = mapped_column(Text)

    # 使用的向量模型
    embedding_model: Mapped[str] = mapped_column(Text)

    # 导入状态：processing、indexed、failed
    status: Mapped[str] = mapped_column(
        String(20),
        default="processing",
    )

    # 文档分块数量
    chunk_count: Mapped[int | None]

    # 导入失败时的错误信息
    error: Mapped[str | None] = mapped_column(Text)

    # 论文元数据，例如标题、作者、arXiv编号
    paper: Mapped[dict | None] = mapped_column(JSON)

    # 文档创建时间
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
    )

    # 成功导入向量数据库的时间
    imported_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True)
    )