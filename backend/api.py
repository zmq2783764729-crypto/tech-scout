import logging

from fastapi import APIRouter, HTTPException
from openai import APIError, APITimeoutError
from pymilvus import MilvusException

from agent.runtime import AgentOutputError, ToolLoopError
from agent.schemas import ResearchReport, ResearchRequest
from backend.services import ResearchService

router = APIRouter()
research_service = ResearchService()


def execution_error(exc: Exception) -> HTTPException:
    # TaskGroup 的异常可能包裹了真正的模型或数据库错误。
    if isinstance(exc, ExceptionGroup):
        return execution_error(exc.exceptions[0])
    if isinstance(exc, NotImplementedError):
        return HTTPException(501, {"code": "AGENT_NOT_IMPLEMENTED", "message": str(exc)})
    if isinstance(exc, APITimeoutError):
        status, code, message = 504, "MODEL_TIMEOUT", "模型请求超时，请稍后重试。"
    elif isinstance(exc, APIError):
        status, code, message = 503, "MODEL_UNAVAILABLE", "模型服务不可用，请检查角色模型配置、额度，以及是否支持 Chat Completions 工具调用。"
    elif isinstance(exc, MilvusException):
        status, code, message = 503, "KNOWLEDGE_UNAVAILABLE", "无法访问知识库，请确认 Milvus 正在运行。"
    elif isinstance(exc, ToolLoopError):
        status, code, message = 502, "TOOL_LOOP_STOPPED", "本轮模型与工具调用达到次数或时长上限，请缩小问题范围后重试。"
    elif isinstance(exc, AgentOutputError):
        status, code, message = 502, "INVALID_AGENT_OUTPUT", "模型经一次纠正仍未生成有效结果，请调整问题后重试。"
    elif isinstance(exc, KeyError):
        status, code, message = 503, "CONFIGURATION_ERROR", "服务配置不完整，请检查 .env 中的模型配置。"
    else:
        status, code, message = 500, "RESEARCH_FAILED", "研究未能完成，请稍后重试或查看后端日志。"
    return HTTPException(status, {"code": code, "message": message})


@router.get("/health", tags=["health"])
async def health() -> dict[str, str]:
    return {"status": "ok"}


@router.post("/api/research", response_model=ResearchReport, tags=["research"])
async def create_research(request: ResearchRequest) -> ResearchReport:
    try:
        return await research_service.run(request)
    except Exception as exc:
        logging.getLogger("techscout").exception("研究执行失败")
        raise execution_error(exc) from exc
