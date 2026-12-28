"""单次研究请求的上下文变量，隔离不同用户的并发请求。"""

from contextvars import ContextVar
import logging


# 当前请求产生的警告
warnings: ContextVar[list[str] | None] = ContextVar(
    "research_warnings",
    default=None,
)

# 当前请求的工具调用记录
tool_calls: ContextVar[list[dict] | None] = ContextVar(
    "tool_calls",
    default=None,
)

# 当前用户的长期偏好
user_preferences: ContextVar[dict[str, str] | None] = ContextVar(
    "user_preferences",
    default=None,
)


class AgentOutputError(ValueError):
    """模型输出经一次纠正后仍未通过校验。"""


class ToolLoopError(ValueError):
    """模型未能在工具调用或总时长上限内结束。"""


def warn(message: str) -> None:
    logging.getLogger("techscout").warning(message)

    items = warnings.get()

    if items is not None and message not in items:
        items.append(message)