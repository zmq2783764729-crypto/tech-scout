"""统一注册、参数校验和执行；角色权限、联网权限由代码控制。"""

import asyncio
from dataclasses import dataclass
from typing import Callable

from pydantic import BaseModel, ConfigDict, Field

from agent.runtime import tool_calls, warn
from agent.telemetry import span
from agent.tools.common import get_current_time
from agent.tools.knowledge import KnowledgeTools
from agent.tools.papers import PaperError, PaperSource, paper_listing, search_papers, validate_id

ROLES = ("planner", "researcher", "reviewer", "writer", "direct")


class Arguments(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class RetrievalArguments(Arguments):
    query: str = Field(min_length=1, max_length=2000)
    top_k: int | None = Field(default=None, ge=1, le=5, strict=True, description="默认省略，按相关性动态选取。仅需固定数量时传 1～5。")


class SearchArguments(Arguments):
    query: str = Field(min_length=1, max_length=300)
    limit: int = Field(default=3, ge=1, le=5, strict=True)
    source: PaperSource = "openalex"


class PaperArguments(Arguments):
    paper_id: str = Field(min_length=1, max_length=80)


class EvidenceArguments(Arguments):
    evidence_id: str = Field(min_length=1, max_length=100)


@dataclass
class Tool:
    description: str
    arguments: type[BaseModel]
    handler: Callable
    roles: tuple[str, ...]
    timeout: int


class ToolRegistry:
    def __init__(self, knowledge=None):
        self.knowledge = knowledge or KnowledgeTools()
        self.entries = {}

    def register(self, name, description, arguments, handler, roles=ROLES, timeout=60):
        if name in self.entries:
            raise ValueError(f"工具名称重复：{name}")
        self.entries[name] = Tool(description, arguments, handler, roles, timeout)

    def schemas(self, role):
        return [{"type": "function", "function": {"name": name, "description": tool.description,
                 "parameters": tool.arguments.model_json_schema()}}
                for name, tool in self.entries.items() if role in tool.roles]

    async def execute(self, role, name, raw_arguments):
        success = False
        try:
            with span(name if name in self.entries else "unknown_tool", "tool", role=role):
                tool = self.entries.get(name)
                if tool is None or role not in tool.roles:
                    raise ValueError("当前角色无权使用该工具")
                if len(raw_arguments) > 4096:
                    raise ValueError("工具参数过长")
                arguments = tool.arguments.model_validate_json(raw_arguments)
                result = await asyncio.wait_for(tool.handler(**arguments.model_dump()), timeout=tool.timeout)
                success = True
                return result
        except PaperError as exc:
            warn(str(exc))
            return {"error": str(exc)}
        except ValueError:
            return {"error": "工具名称、参数或前置条件不满足，请核对工具说明和已返回的真实 ID。"}
        except Exception:
            warn(f"工具 {name} 未完成，请查看已有资料或稍后重试。")
            return {"error": "工具执行失败，请不要声称已完成该操作，也不要编造工具结果。"}
        finally:
            trace = tool_calls.get()
            if trace is not None:
                trace.append({"role": role, "name": name, "success": success})


def build_tools(*, rag=None, evidence=None, use_web=False, paper_importer=None, paper_budget=None):
    """所有角色使用同一注册入口；每个研究任务分别保存自己真正检索到的证据。"""
    knowledge = KnowledgeTools(rag, evidence)
    registry = ToolRegistry(knowledge)
    registry.register("get_current_time", "获取当前 UTC 和北京时间（UTC+08:00）；日期时间问题按需使用。", Arguments, get_current_time)
    if evidence is not None or rag is not None:
        registry.register("read_evidence", "按已有证据 ID 读取完整原文、来源和页码；不能读取任意文件。",
                          EvidenceArguments, knowledge.read_evidence)
    if rag is not None:
        registry.register("retrieve_knowledge", "检索本地知识库，返回可引用的原文及 ID。自行选择查询词；论文导入后需重新检索。",
                          RetrievalArguments, knowledge.retrieve_knowledge, ("researcher",), timeout=90)
    if use_web:
        found = set()
        budget = paper_budget if paper_budget is not None else {"remaining": 1, "lock": asyncio.Lock()}

        async def search(query, limit=3, source="openalex"):
            links = {}
            papers = await search_papers(query, limit, source, pdf_links=links)
            result = paper_listing(papers, links)
            found.update(result["importable_ids"])
            return {**result, "note": "摘要不能作为全文证据。仅可尝试导入 importable_ids 中的论文。"}

        async def import_paper(paper_id):
            validate_id(paper_id)
            if paper_id not in found:
                raise PaperError("请先搜索并选择 importable_ids 中可导入的论文 ID。")
            if paper_importer is None:
                raise ValueError("当前入口未配置论文导入服务")
            async with budget["lock"]:
                if budget["remaining"] <= 0:
                    raise ValueError("本次请求的论文导入额度已用完")
                budget["remaining"] -= 1  # 并发任务共享额度；失败也不自动重复下载。
                result = await paper_importer(paper_id)
                return {"document": result["document"], "duplicate": result["duplicate"],
                        "next_step": "现在调用 retrieve_knowledge 检索全文证据。"}

        registry.register("search_papers", "默认在 OpenAlex 检索期刊文章及综述，用户指定预印本时选 arxiv。使用英文主题词或论文 ID。",
                          SearchArguments, search, ("researcher",))
        registry.register("import_paper", "从 importable_ids 选择一篇，下载公开 PDF 并写入向量库。整个请求最多尝试导入一次。",
                          PaperArguments, import_paper, ("researcher",), timeout=300)
    return registry
