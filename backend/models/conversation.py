from datetime import datetime
from uuid import uuid4

from sqlalchemy import DateTime, ForeignKey, Integer, String, Text, func
from sqlalchemy.orm import Mapped, mapped_column, relationship

from backend.database.base import Base


class Conversation(Base):
    """会话表"""

    __tablename__ = "conversations"

    # 会话ID，使用UUID自动生成
    id: Mapped[str] = mapped_column(
        String(36),
        primary_key=True,
        default=lambda: str(uuid4()),
    )

    # 所属用户ID
    user_id: Mapped[int | None] = mapped_column(
        ForeignKey("users.id"),
        index=True,
        nullable=True,
    )

    # 兼容旧版浏览器会话
    owner: Mapped[str] = mapped_column(
        String(64),
        nullable=False,
        index=True,
    )

    # 会话标题
    title: Mapped[str] = mapped_column(
        String(100),
        nullable=False,
        default="新会话",
    )

    # 历史对话摘要，由大模型增量生成
    summary: Mapped[str] = mapped_column(
        Text,
        nullable=False,
        default="",
        server_default="",
    )

    # 已经完成摘要的最后一条消息ID
    summary_message_id: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
        default=0,
        server_default="0",
    )

    # 会话创建时间
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
    )

    # 关联所属用户
    user = relationship(
        "User",
        back_populates="conversations",
    )

    # 关联当前会话下的所有消息
    messages = relationship(
        "Message",
        back_populates="conversation",
        cascade="all, delete-orphan",
        order_by="Message.id",
    )