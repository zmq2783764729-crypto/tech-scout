from datetime import datetime
from typing import Annotated

from pydantic import BaseModel, ConfigDict, StringConstraints


# 会话标题，去除首尾空格，限制长度
Title = Annotated[
    str,
    StringConstraints(strip_whitespace=True, min_length=1, max_length=100)
]


class ConversationCreate(BaseModel):
    """创建会话请求"""

    title: Title = "新会话"


class ConversationUpdate(BaseModel):
    """修改会话标题请求"""

    title: Title


class ConversationResponse(BaseModel):
    """会话响应"""

    model_config = ConfigDict(from_attributes=True)

    id: str
    title: str
    created_at: datetime


class MessageResponse(BaseModel):
    """历史消息响应"""

    model_config = ConfigDict(from_attributes=True)

    id: int
    role: str
    content: str
    created_at: datetime