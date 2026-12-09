"""模型适配边界。先接一个模型服务，不实现多供应商切换平台。"""

from typing import Protocol, TypeVar

from pydantic import BaseModel

ResponseT = TypeVar("ResponseT", bound=BaseModel)


class LLMClient(Protocol):
    async def generate(
        self, *, system: str, user: str, response_type: type[ResponseT]
    ) -> ResponseT:
        """调用模型并用 Pydantic 校验结构；失败时有限重试，由你实现适配器。"""
        ...
