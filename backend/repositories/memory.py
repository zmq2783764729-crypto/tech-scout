from sqlalchemy import select, update
from sqlalchemy.orm import Session

from backend.models import Conversation, Message


def get_unsummarized_messages(db: Session, conversation: Conversation) -> list[dict]:
    """读取该会话中尚未被摘要覆盖的消息，按原顺序返回"""

    statement = (
        select(Message.id, Message.role, Message.content)
        .where(
            Message.conversation_id == conversation.id,
            Message.id > conversation.summary_message_id,
        )
        .order_by(Message.id)
    )

    return [dict(row) for row in db.execute(statement).mappings()]


def get_memory_context(db: Session, conversation: Conversation) -> dict:
    """传入已验证归属的会话，保存生成摘要前的状态"""

    return {
        "conversation_id": conversation.id,
        "user_id": conversation.user_id,
        "summary": conversation.summary,
        "summary_message_id": conversation.summary_message_id,
        "messages": get_unsummarized_messages(db, conversation),
    }


def update_summary(
    db: Session,
    memory: dict,
    summary: str,
    new_message_id: int,
) -> bool:
    """更新摘要和摘要进度，允许单独压缩旧摘要"""

    old_id = memory["summary_message_id"]

    # 禁止保存空摘要或回退摘要进度
    if not summary.strip() or new_message_id < old_id:
        return False

    # 进度前移时，只能停在本次读取到的一条助手回答上
    if new_message_id > old_id:
        valid = any(
            msg["id"] == new_message_id and msg["role"] == "assistant"
            for msg in memory["messages"]
        )

        if not valid:
            return False

    # 使用乐观锁，避免并发请求覆盖已经更新的摘要
    statement = (
        update(Conversation)
        .where(
            Conversation.id == memory["conversation_id"],
            Conversation.user_id == memory["user_id"],
            Conversation.summary_message_id == old_id,
            Conversation.summary == memory["summary"],
        )
        .values(
            summary=summary.strip(),
            summary_message_id=new_message_id,
        )
    )

    return db.execute(statement).rowcount == 1