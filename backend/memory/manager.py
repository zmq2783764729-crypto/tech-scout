from openai import APIError
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session
from starlette.concurrency import run_in_threadpool

from agent.runtime import AgentOutputError, ToolLoopError
from backend.memory.summary import generate_summary
from backend.memory.token_counter import count_history_tokens, count_tokens
from backend.memory.window import split_history
from backend.models import Conversation
from backend.repositories.memory import get_memory_context, update_summary


# 历史记忆触发压缩的阈值
HISTORY_LIMIT = 12000

# 单次摘要处理的新增消息正文上限
BATCH_LIMIT = 8000


async def compress(summary: str, messages: list[dict]) -> str:
    """分批压缩过长的输入，前一批的摘要传给下一批"""

    # 防止旧摘要本身过长
    if count_tokens(summary) > BATCH_LIMIT:
        messages = [{"role": "assistant", "content": summary}] + messages
        summary = ""

    # 消息长度符合要求，直接生成摘要
    if count_history_tokens("", messages) <= BATCH_LIMIT:
        return await generate_summary(summary, messages)

    if len(messages) > 1:

        # 优先按照完整问答划分批次
        mid = len(messages) // 2

        if mid > 1 and mid % 2:
            mid -= 1

        left = messages[:mid]
        right = messages[mid:]

    else:
        # 单条研究报告也超过限制时，拆分正文
        msg = messages[0]
        text = msg["content"]
        mid = len(text) // 2

        left = [dict(msg, content=text[:mid])]
        right = [dict(msg, content=text[mid:])]

    # 递归压缩，上一批摘要作为下一批输入
    partial = await compress(summary, left)

    return await compress(partial, right)


def save_summary(
    db: Session,
    memory: dict,
    summary: str,
    last_id: int,
) -> bool:
    """在短事务中同时提交摘要和摘要进度"""

    with db.begin():
        return update_summary(db, memory, summary, last_id)


async def build_memory(
    db: Session,
    conversation: Conversation,
) -> dict:
    """构建当前会话的记忆上下文，在身份验证后、写入数据前调用"""

    # 读取数据库中的历史摘要和未压缩消息
    memory = await run_in_threadpool(
        get_memory_context, db, conversation
    )

    # 结束只读事务，释放数据库连接
    await run_in_threadpool(db.rollback)

    summary = memory["summary"]

    # 根据Token预算划分历史消息
    needed, old, recent = await run_in_threadpool(
        split_history,
        summary,
        memory["messages"],
        HISTORY_LIMIT,
    )

    # 初始化返回的上下文
    context = {
        "summary": summary,
        "messages": recent,
        "warnings": [],
    }

    # 未超过上下文预算，直接返回
    if not needed:
        return context

    # 生成新的增量摘要
    try:
        context["summary"] = await compress(summary, old)

    except (APIError, AgentOutputError, ToolLoopError, KeyError):

        # 摘要失败时，避免继续使用超限的旧摘要
        if count_history_tokens(summary, recent) > HISTORY_LIMIT:
            context["summary"] = ""

        context["warnings"].append(
            "摘要生成失败，本轮历史可能不完整。"
        )

        return context

    # 获取本次摘要覆盖的最后一条消息ID
    last_id = old[-1]["id"] if old else memory["summary_message_id"]

    # 更新数据库
    try:
        saved = await run_in_threadpool(
            save_summary,
            db,
            memory,
            context["summary"],
            last_id,
        )

        if not saved:
            context["warnings"].append(
                "会话状态已变化，本轮摘要未覆盖数据库。"
            )

    except SQLAlchemyError:
        context["warnings"].append(
            "本轮摘要未能保存，下次将重新生成。"
        )

    return context