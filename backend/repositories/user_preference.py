from sqlalchemy import delete, func, select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session

from backend.models import UserPreference


def get_preference(
    db: Session,
    user_id: int,
    key: str,
) -> UserPreference | None:
    """根据用户ID和偏好名称查询单条记忆"""

    return db.get(UserPreference, (user_id, key))


def list_preferences(
    db: Session,
    user_id: int,
) -> list[UserPreference]:
    """获取当前用户的全部长期偏好"""

    statement = (
        select(UserPreference)
        .where(UserPreference.user_id == user_id)
        .order_by(UserPreference.key)
    )

    return list(db.scalars(statement))


def upsert_preference(
    db: Session,
    user_id: int,
    key: str,
    value: str,
) -> UserPreference:
    """保存用户偏好，不存在则插入，存在则更新"""

    # 构建插入语句
    statement = insert(UserPreference).values(
        user_id=user_id,
        key=key,
        value=value,
    )

    # 联合主键冲突时更新已有偏好
    statement = statement.on_conflict_do_update(
        index_elements=[
            UserPreference.user_id,
            UserPreference.key,
        ],
        set_={
            "value": statement.excluded.value,
            "updated_at": func.now(),
        },
    ).returning(UserPreference)

    # 返回最新的偏好对象
    return db.scalars(
        statement,
        execution_options={"populate_existing": True},
    ).one()


def delete_preference(
    db: Session,
    user_id: int,
    key: str,
) -> bool:
    """删除当前用户的指定长期记忆"""

    statement = delete(UserPreference).where(
        UserPreference.user_id == user_id,
        UserPreference.key == key,
    )

    return db.execute(statement).rowcount == 1