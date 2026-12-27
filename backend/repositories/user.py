from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.models import User


def get_user_by_id(db: Session, user_id: int) -> User | None:
    """根据用户ID查询用户"""

    return db.get(User, user_id)


def get_user_by_username(db: Session, username: str) -> User | None:
    """根据用户名查询用户，用于注册查重和登录"""

    statement = select(User).where(User.username == username)

    return db.scalar(statement)


def create_user(db: Session, username: str, password_hash: str) -> User:
    """创建用户，接收已经完成哈希处理的密码"""

    user = User(
        username=username,
        password_hash=password_hash,
    )

    # 将用户对象添加到数据库会话
    db.add(user)

    # 执行插入操作，获取数据库自动生成的用户ID
    db.flush()

    return user