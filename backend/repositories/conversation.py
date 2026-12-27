from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.models import Conversation


def create_conversation(
    db: Session,
    user_id: int,
    title: str = "新会话",
) -> Conversation:
    """创建当前用户的会话"""

    conversation = Conversation(
        user_id=user_id,
        owner=f"user:{user_id}",  # 暂时兼容旧版会话表
        title=title,
    )

    db.add(conversation)
    db.flush()

    return conversation


def get_conversation(
    db: Session,
    user_id: int,
    conversation_id: str,
) -> Conversation | None:
    """根据会话ID查询当前用户的指定会话"""

    statement = select(Conversation).where(
        Conversation.id == conversation_id,
        Conversation.user_id == user_id,
    )

    return db.scalar(statement)


def list_conversations(
    db: Session,
    user_id: int,
) -> list[Conversation]:
    """查询当前用户的所有会话，按创建时间倒序排列"""

    statement = (
        select(Conversation)
        .where(Conversation.user_id == user_id)
        .order_by(Conversation.created_at.desc())
    )

    return list(db.scalars(statement))


def rename_conversation(
    db: Session,
    conversation: Conversation,
    title: str,
) -> Conversation:
    """修改已验证归属的会话标题"""

    conversation.title = title
    db.flush()

    return conversation


def delete_conversation(
    db: Session,
    conversation: Conversation,
) -> None:
    """删除已验证归属的会话及其关联消息"""

    db.delete(conversation)
    db.flush()