from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


# 允许存储的长期记忆类型
PreferenceKey = Literal[
    "language",
    "programming_language",
    "answer_style",
    "research_interest",
]


class PreferenceWrite(BaseModel):
    """新增或修改用户偏好"""

    model_config = ConfigDict(
        str_strip_whitespace=True,
        extra="forbid",
    )

    value: str = Field(min_length=1, max_length=500)


class PreferenceResponse(BaseModel):
    """用户偏好响应"""

    model_config = ConfigDict(from_attributes=True)

    key: str
    value: str
    updated_at: datetime