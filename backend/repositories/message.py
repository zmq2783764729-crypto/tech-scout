from typing import Literal

from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.models import Conversation, Message


def create_message(
    db: Session,
    conversation: Conversation,
    role: Literal["user", "assistant"],
    content: str,
) -> Message:
    """保存用户消息或AI回答"""

    message = Message(
        conversation_id=conversation.id,
        role=role,
        content=content,
    )

    db.add(message)
    db.flush()

    return message


def list_messages(
    db: Session,
    conversation: Conversation,
) -> list[Message]:
    """获取指定会话的全部消息，用于前端展示历史记录"""

    statement = (
        select(Message)
        .where(Message.conversation_id == conversation.id)
        .order_by(Message.id.asc())
    )

    return list(db.scalars(statement))


def get_recent_messages(
    db: Session,
    conversation: Conversation,
    limit: int = 10,
) -> list[Message]:
    """获取最近的历史消息，用于构建Agent短期记忆"""

    statement = (
        select(Message)
        .where(Message.conversation_id == conversation.id)
        .order_by(Message.id.desc())
        .limit(limit)
    )

    messages = list(db.scalars(statement))

    # 恢复正常的对话顺序
    messages.reverse()

    return messages