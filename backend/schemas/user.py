from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field, StringConstraints
from typing import Annotated


class UserRegister(BaseModel):
    """用户注册请求"""

    username: Annotated[
        str,
        StringConstraints(strip_whitespace=True, min_length=3, max_length=50)
    ]

    password: str = Field(min_length=8, max_length=128)


class UserResponse(BaseModel):
    """返回给前端的用户信息"""

    model_config = ConfigDict(from_attributes=True)

    id: int
    username: str
    created_at: datetime

class UserLogin(BaseModel):
    """用户登录请求"""

    username: Annotated[
        str,
        StringConstraints(strip_whitespace=True, min_length=3, max_length=50)
    ]

    password: str = Field(min_length=8, max_length=128)


class TokenResponse(BaseModel):
    """登录成功后返回的令牌"""

    access_token: str
    token_type: str = "bearer"