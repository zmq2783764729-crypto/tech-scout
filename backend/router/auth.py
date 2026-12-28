import jwt

from fastapi import APIRouter, Depends, HTTPException
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from sqlalchemy.orm import Session

from backend.auth_service import (
    register_user,
    login_user,
    UsernameAlreadyExists,
    InvalidCredentials,
)
from backend.core.token import decode_access_token
from backend.database.connection import get_db
from backend.models import User
from backend.repositories.user import get_user_by_id
from backend.schemas.user import (
    UserRegister,
    UserResponse,
    UserLogin,
    TokenResponse,
)


router = APIRouter(
    prefix="/api/auth",
    tags=["用户认证"],
)

# 从请求头中提取Bearer Token
bearer = HTTPBearer(auto_error=False)


def get_current_user(
    credentials: HTTPAuthorizationCredentials | None = Depends(bearer),
    db: Session = Depends(get_db),
) -> User:
    """获取当前登录用户"""

    auth_error = HTTPException(
        status_code=401,
        detail="登录凭证无效或已过期",
        headers={"WWW-Authenticate": "Bearer"},
    )

    # 检查是否携带Token
    if credentials is None:
        raise auth_error

    # 验证Token并解析用户ID
    try:
        user_id = decode_access_token(credentials.credentials)
    except (jwt.InvalidTokenError, ValueError, TypeError):
        raise auth_error

    # 查询用户是否仍然存在
    user = get_user_by_id(db, user_id)

    if user is None:
        raise auth_error

    return user


def get_current_user_id(
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> int:
    """为耗时操作取出登录用户 ID，提前释放认证查询的数据库连接。"""
    user_id = user.id
    db.rollback()
    return user_id


@router.post("/register", response_model=UserResponse, status_code=201)
def register(data: UserRegister, db: Session = Depends(get_db)):
    """用户注册"""

    try:
        return register_user(db, data)

    except UsernameAlreadyExists:
        raise HTTPException(
            status_code=409,
            detail="用户名已存在",
        )


@router.post("/login", response_model=TokenResponse)
def login(data: UserLogin, db: Session = Depends(get_db)):
    """用户登录"""

    try:
        token = login_user(db, data)

        return TokenResponse(access_token=token)

    except InvalidCredentials:
        raise HTTPException(
            status_code=401,
            detail="用户名或密码错误",
        )


@router.get("/me", response_model=UserResponse)
def get_me(current_user: User = Depends(get_current_user)):
    """获取当前登录用户信息"""

    return current_user
