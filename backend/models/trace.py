from datetime import datetime

from sqlalchemy import JSON, DateTime, ForeignKey, Index, String
from sqlalchemy.orm import Mapped, mapped_column

from backend.database.base import Base


class RunTrace(Base):
    """只保存本次运行的统计和时间线，不复制用户消息或资料。"""

    __tablename__ = "run_traces"
    __table_args__ = (Index("ix_run_traces_user_time", "user_id", "created_at"),)

    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    summary: Mapped[dict] = mapped_column(JSON)
    steps: Mapped[list] = mapped_column(JSON)
