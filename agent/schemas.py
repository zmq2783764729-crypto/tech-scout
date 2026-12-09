"""所有 Agent 通过这些结构传递结果，避免只传递无约束的长文本。"""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class ResearchRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    question: str = Field(min_length=3, max_length=2000)
    knowledge_base_id: str = Field(default="default", pattern=r"^[A-Za-z0-9_-]{1,64}$")
    use_web: bool = False
    max_subtasks: int = Field(default=3, ge=1, le=5)
    max_review_rounds: int = Field(default=1, ge=0, le=2)


class ResearchTask(BaseModel):
    task_id: str
    topic: str
    questions: list[str] = Field(min_length=1)
    queries: list[str] = Field(min_length=1)


class ResearchPlan(BaseModel):
    objective: str
    tasks: list[ResearchTask] = Field(min_length=1, max_length=5)
    outline: list[str] = Field(min_length=1)


class Document(BaseModel):
    source_id: str
    source: str
    locator: str  # 文件章节 / 行号 / PDF 页码；不能在分块时丢失。
    text: str


class Chunk(Document):
    chunk_id: str


class Evidence(Chunk):
    evidence_id: str


class Finding(BaseModel):
    claim: str
    evidence_ids: list[str] = Field(min_length=1)


class ResearchResult(BaseModel):
    task_id: str
    findings: list[Finding] = Field(default_factory=list)
    evidence: list[Evidence] = Field(default_factory=list)
    missing_information: list[str] = Field(default_factory=list)


class ReviewFeedback(BaseModel):
    decision: Literal["pass", "research_again", "insufficient"]
    missing_points: list[str] = Field(default_factory=list)
    retry_task_ids: list[str] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)


class ResearchReport(BaseModel):
    question: str
    status: Literal["completed", "insufficient_evidence"]
    markdown: str
    evidence: list[Evidence] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
