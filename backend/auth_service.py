from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from backend.core.security import hash_password, verify_password
from backend.core.token import create_access_token
from backend.models import User
from backend.repositories.user import create_user, get_user_by_username
from backend.schemas.user import UserRegister, UserLogin


# 用户不存在时也执行一次密码验证，减少响应耗时差异
DUMMY_HASH = hash_password("unused-dummy-password")


class UsernameAlreadyExists(Exception):
    """用户名已存在"""


class InvalidCredentials(Exception):
    """用户名或密码错误"""


def register_user(db: Session, data: UserRegister) -> User:
    """用户注册"""

    try:
        with db.begin():

            if get_user_by_username(db, data.username):
                raise UsernameAlreadyExists()

            password_hash = hash_password(data.password)

            user = create_user(
                db=db,
                username=data.username,
                password_hash=password_hash,
            )

        return user

    except IntegrityError as exc:
        if getattr(exc.orig, "sqlstate", None) == "23505":
            if exc.orig.diag.constraint_name == "users_username_key":
                raise UsernameAlreadyExists() from exc

        raise


def login_user(db: Session, data: UserLogin) -> str:
    """用户登录，验证成功后返回Token"""

    # 根据用户名查询用户
    user = get_user_by_username(db, data.username)

    # 获取密码哈希
    password_hash = user.password_hash if user else DUMMY_HASH

    # 验证密码
    password_valid = verify_password(data.password, password_hash)

    if not user or not password_valid:
        raise InvalidCredentials()

    # 生成Token
    return create_access_token(user.id)