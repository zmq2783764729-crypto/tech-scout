from datetime import datetime

from sqlalchemy import DateTime, ForeignKey, String, Text, func
from sqlalchemy.orm import Mapped, mapped_column, relationship

from backend.database.base import Base


class Message(Base):
    """聊天消息表"""

    __tablename__ = "messages"

    # 消息ID
    id: Mapped[int] = mapped_column(primary_key=True)

    # 所属会话ID
    conversation_id: Mapped[str] = mapped_column(
        ForeignKey("conversations.id"),
        nullable=False,
        index=True,
    )

    # 消息角色：user / assistant
    role: Mapped[str] = mapped_column(
        String(20),
        nullable=False,
    )

    # 消息正文
    content: Mapped[str] = mapped_column(
        Text,
        nullable=False,
    )

    # 消息创建时间
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
    )

    # 关联所属会话
    conversation = relationship(
        "Conversation",
        back_populates="messages",
    )