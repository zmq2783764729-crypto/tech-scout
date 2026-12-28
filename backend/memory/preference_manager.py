from sqlalchemy.orm import Session
from starlette.concurrency import run_in_threadpool

from backend.memory.extractor import (
    QUOTED,
    PreferenceCandidate,
    extract_preferences,
)
from backend.repositories import user_preference as repo


# 可能表达长期偏好的提示词，用于初步筛选
MEMORY_HINTS = (
    "以后",
    "今后",
    "从现在起",
    "记住",
    "默认",
    "每次",
    "长期",
    "偏好",
)


def save_preferences(
    db: Session,
    user_id: int,
    candidates: list[PreferenceCandidate],
) -> dict[str, str]:
    """比较已有偏好，在同一事务中保存本次变更"""

    # 记录每条记忆的处理结果
    actions = {}

    with db.begin():

        # 一次性查询用户已有的全部偏好
        existing = {
            item.key: item.value
            for item in repo.list_preferences(db, user_id)
        }

        for item in candidates:

            # 获取该类型的旧偏好
            old_value = existing.get(item.key)

            # 内容相同，跳过重复写入
            if old_value == item.value:
                actions[item.key] = "NOOP"
                continue

            # 新增或更新用户偏好
            repo.upsert_preference(
                db,
                user_id,
                item.key,
                item.value,
            )

            # 判断本次操作属于新增还是更新
            actions[item.key] = (
                "ADD" if old_value is None else "UPDATE"
            )

    return actions


async def remember_preferences(
    db: Session,
    user_id: int,
    question: str,
) -> dict[str, str]:
    """自动识别并保存用户明确表达的长期偏好"""

    # 排除引号和代码块中的内容
    text = QUOTED.sub(" ", question)

    # 规则预筛选，减少不必要的大模型调用
    if not any(hint in text for hint in MEMORY_HINTS):
        return {}

    # 大模型提取候选记忆
    candidates = await extract_preferences(question)

    # 未提取到有效记忆
    if not candidates:
        return {}

    # 在线程池中执行数据库操作
    return await run_in_threadpool(
        save_preferences,
        db,
        user_id,
        candidates,
    )