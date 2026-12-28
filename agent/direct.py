"""通用回答节点：按需调用通用工具，不打开知识库或生成虚构引用。"""

from typing import Literal

from pydantic import BaseModel, Field

from agent.schemas import ResearchReport
from agent.tools.registry import build_tools

SYSTEM_PROMPT = """你是个人技术助手的通用回答节点。
未指定语言和风格时，默认用中文简洁回答。
当前日期、现在几点、今天星期几等必须调用 get_current_time，
以返回的北京时间为准并标明时区。
仅使用提供的工具；没有实时天气、新闻等接口时，说明无法实时查询，不编造结果。
缺少必要信息时，status 为 needs_clarification，answer 给出具体补充问题。
需要实时接口但当前工具不支持，或必要工具失败时，
status 为 insufficient_evidence，说明限制。
其他可回答的问题 status 为 completed。
普通问候无需调用工具，不要给日常回答添加资料引用。
涉及用户未提供的本地文档事实时，说明应改用知识库或研究模式，
不能假装读过文件。"""


class DirectAnswer(BaseModel):
    answer: str = Field(min_length=1)
    status: Literal["completed", "needs_clarification", "insufficient_evidence"] = "completed"
    limitations: list[str] = Field(default_factory=list)


async def answer_direct(request, llm) -> ResearchReport:
    def validate(result):
        if not result.answer.strip():
            raise ValueError("通用回答不能为空")

    result = await llm.generate(role="direct", tools=build_tools(), system=SYSTEM_PROMPT,
                                user=request.prompt_question, response_type=DirectAnswer, validate=validate)
    return ResearchReport(question=request.question, route="direct", status=result.status,
                          markdown=result.answer, limitations=result.limitations)
