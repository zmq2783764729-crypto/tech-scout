from datetime import datetime

from sqlalchemy import DateTime, ForeignKey, String, func
from sqlalchemy.orm import Mapped, mapped_column

from backend.database.base import Base


class UserPreference(Base):
    """用户长期记忆中的结构化偏好"""

    __tablename__ = "user_preferences"

    # 所属用户，删除用户时自动删除关联偏好
    user_id: Mapped[int] = mapped_column(
        ForeignKey("users.id", ondelete="CASCADE"),
        primary_key=True,
    )

    # 偏好名称，例如 language、answer_style
    key: Mapped[str] = mapped_column(
        String(50),
        primary_key=True,
    )

    # 偏好内容，例如 中文、简洁回答
    value: Mapped[str] = mapped_column(
        String(500),
        nullable=False,
    )

    # 最后更新时间
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        onupdate=func.now(),
        nullable=False,
    )