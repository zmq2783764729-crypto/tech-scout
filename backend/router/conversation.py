from uuid import UUID
from backend.memory.manager import build_memory
from fastapi import APIRouter, Depends, HTTPException, Response
from agent.telemetry import span
from backend.observability import observe
from sqlalchemy.orm import Session

from sqlalchemy import select
from sqlalchemy.exc import SQLAlchemyError
from starlette.concurrency import run_in_threadpool

from agent.schemas import ResearchRequest, ResearchReport
from backend.router.api import create_research
from backend.router.auth import get_current_user
from backend.database.connection import get_db
from backend.models import User, Conversation
from backend.repositories import conversation as conversation_repo
from backend.repositories import message as message_repo
from backend.schemas.conversation import (
    ConversationCreate,
    ConversationUpdate,
    ConversationResponse,
    MessageResponse,
)

from openai import APIError

from agent.runtime import (
    AgentOutputError,
    ToolLoopError,
    user_preferences,
)

from backend.memory.preference_manager import remember_preferences
from backend.repositories.user_preference import list_preferences


router = APIRouter(
    prefix="/api/chats",
    tags=["会话管理"],
)


def get_current_conversation(
    conversation_id: UUID,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> Conversation:
    """查询会话并验证当前用户是否拥有该会话"""

    conversation = conversation_repo.get_conversation(
        db,
        current_user.id,
        str(conversation_id),
    )

    if conversation is None:
        raise HTTPException(
            status_code=404,
            detail="会话不存在",
        )

    return conversation


@router.post("", response_model=ConversationResponse, status_code=201)
def create_chat(
    data: ConversationCreate,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """创建新会话"""

    conversation = conversation_repo.create_conversation(
        db,
        current_user.id,
        data.title,
    )

    db.commit()

    return conversation


@router.get("", response_model=list[ConversationResponse])
def list_chats(
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """获取当前用户的所有会话"""

    return conversation_repo.list_conversations(
        db,
        current_user.id,
    )


@router.get("/{conversation_id}/messages", response_model=list[MessageResponse])
def get_messages(
    db: Session = Depends(get_db),
    conversation: Conversation = Depends(get_current_conversation),
):
    """获取指定会话的历史消息"""

    return message_repo.list_messages(db, conversation)


@router.patch("/{conversation_id}", response_model=ConversationResponse)
def rename_chat(
    data: ConversationUpdate,
    db: Session = Depends(get_db),
    conversation: Conversation = Depends(get_current_conversation),
):
    """修改会话标题"""

    conversation_repo.rename_conversation(
        db,
        conversation,
        data.title,
    )

    db.commit()

    return conversation


@router.delete("/{conversation_id}", status_code=204)
def delete_chat(
    db: Session = Depends(get_db),
    conversation: Conversation = Depends(get_current_conversation),
):
    """删除会话及其关联消息"""

    conversation_repo.delete_conversation(db, conversation)

    db.commit()

def save_chat_turn(
    db: Session,
    user_id: int,
    conversation_id: str,
    question: str,
    answer: str,
):
    """将一轮完整的用户提问和AI回答保存到数据库"""

    with db.begin():

        # 再次验证会话归属，防止Agent运行期间会话被删除
        statement = (
            select(Conversation)
            .where(
                Conversation.id == conversation_id,
                Conversation.user_id == user_id,
            )
            .with_for_update()
        )

        conversation = db.scalar(statement)

        if conversation is None:
            raise HTTPException(
                status_code=404,
                detail="会话不存在",
            )

        # 保存用户问题
        message_repo.create_message(
            db=db,
            conversation=conversation,
            role="user",
            content=question,
        )

        # 保存AI回答
        message_repo.create_message(
            db=db,
            conversation=conversation,
            role="assistant",
            content=answer,
        )


def load_preferences(db: Session, user_id: int) -> dict[str, str]:
    """读取当前用户的长期偏好，并结束查询事务"""

    with db.begin():
        return {
            item.key: item.value
            for item in list_preferences(db, user_id)
        }


@router.post(
    "/{conversation_id}/research",
    response_model=ResearchReport,
)
async def chat_research(
    request: ResearchRequest,
    response: Response,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
    conversation: Conversation = Depends(get_current_conversation),
):
    """结合短期记忆和长期记忆执行Agent研究"""

    async with observe(current_user.id, "research", response) as trace:
        report = await run_chat(request, db, current_user.id, conversation)
        trace.route = report.route
        trace.root.update(outcome=report.status, warnings=len(report.warnings))
        return report


async def run_chat(request: ResearchRequest, db: Session, user_id: int, conversation: Conversation):
    conversation_id = conversation.id

    # 将JWT认证得到的用户身份传递给Agent
    request._user_id = user_id

    # 1. 构建当前会话的短期记忆
    with span("memory.history"):
        memory = await build_memory(db, conversation)

    request.set_history(
        memory["summary"],
        memory["messages"],
    )

    # 2. 自动提取并更新用户长期偏好
    try:
        with span("memory.preferences"):
            await remember_preferences(db, user_id, request.question)

    except (APIError, AgentOutputError, ToolLoopError, SQLAlchemyError, KeyError):
        memory["warnings"].append(
            "偏好更新失败，本轮仍尝试读取已有偏好。"
        )

    # 3. 加载用户长期偏好
    try:
        prefs = await run_in_threadpool(
            load_preferences,
            db,
            user_id,
        )

    except SQLAlchemyError:
        prefs = {}
        memory["warnings"].append("长期偏好读取失败。")

    # 4. 将长期偏好注入当前请求上下文
    token = user_preferences.set(prefs)

    try:
        # 5. 执行多Agent工作流
        report = await create_research(request)

    finally:
        # 无论执行成功还是失败，都清理当前偏好
        user_preferences.reset(token)

    # 6. 保留用户原始问题和记忆模块警告
    report.question = request.question
    report.warnings.extend(memory["warnings"])

    # 7. 保存本轮问答
    try:
        with span("history.save"):
            await run_in_threadpool(
                save_chat_turn, db, user_id, conversation_id, request.question, report.markdown,
            )

    except SQLAlchemyError:
        report.warnings.append(
            "研究已完成，但本轮对话保存失败，请及时保存研究结果。"
        )

    return report
