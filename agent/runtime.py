"""单次研究请求的降级提示；并发子任务共享列表，不串到其他请求。"""

from contextvars import ContextVar
import logging

warnings: ContextVar[list[str] | None] = ContextVar("research_warnings", default=None)
tool_calls: ContextVar[list[dict] | None] = ContextVar("tool_calls", default=None)


class AgentOutputError(ValueError):
    """模型输出在一次纠正后仍未通过校验。"""


class ToolLoopError(ValueError):
    """模型未能在工具调用或总时长上限内结束。"""


def warn(message: str) -> None:
    logging.getLogger("techscout").warning(message)
    items = warnings.get()
    if items is not None and message not in items:
        items.append(message)
