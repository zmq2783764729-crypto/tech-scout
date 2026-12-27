from datetime import datetime

from sqlalchemy import DateTime, String, func
from sqlalchemy.orm import Mapped, mapped_column, relationship

from backend.database.base import Base


class User(Base):
    """用户信息表"""

    # 数据库中的表名
    __tablename__ = "users"

    # 用户ID，主键，自动递增
    id: Mapped[int] = mapped_column(primary_key=True)

    # 用户名，最大长度50，不允许重复
    username: Mapped[str] = mapped_column(
        String(50),
        unique=True,
        nullable=False,
    )

    # 密码哈希值，不保存明文密码
    password_hash: Mapped[str] = mapped_column(
        String(255),
        nullable=False,
    )

    # 用户创建时间，由数据库自动生成
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
    )

    # 当前用户拥有的所有会话
    conversations = relationship(
        "Conversation",
        back_populates="user",
    )