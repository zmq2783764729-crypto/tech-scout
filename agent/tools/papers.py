"""arXiv 工具：检索元数据、下载公开 PDF；保存及向量入库由后端复用现有流水线。"""

import asyncio
from contextlib import asynccontextmanager
import re
import time
import xml.etree.ElementTree as ET

import httpx
from pydantic import BaseModel, computed_field

API_URL = "https://export.arxiv.org/api/query"
MAX_PDF_BYTES = 20 * 1024 * 1024
ID_PATTERN = r"(?:\d{4}\.\d{4,5}|[a-z-]+(?:\.[A-Z]{2})?/\d{7})(?:v\d+)?"
REQUEST_LOCK = asyncio.Lock()
last_request = 0.0


class PaperError(ValueError):
    """可直接展示给用户的论文服务错误。"""


def validate_id(paper_id: str) -> str:
    if not re.fullmatch(ID_PATTERN, paper_id):
        raise PaperError("arXiv ID 无效，例如 2005.11401 或 2005.11401v4。")
    return paper_id


class Paper(BaseModel):
    paper_id: str
    title: str
    authors: list[str]
    summary: str
    published: str

    @computed_field
    @property
    def page_url(self) -> str:
        return f"https://arxiv.org/abs/{validate_id(self.paper_id)}"


@asynccontextmanager
async def request_slot():
    """单进程只保留一个在途请求；请求间隔至少 3 秒。"""
    global last_request
    async with REQUEST_LOCK:
        await asyncio.sleep(max(0, 3 - (time.monotonic() - last_request)))
        try:
            yield
        finally:
            last_request = time.monotonic()


def new_client():
    return httpx.AsyncClient(timeout=40, follow_redirects=False, limits=httpx.Limits(max_connections=1),
                             headers={"User-Agent": "TechScout/0.1 (personal academic research)"})


async def search_papers(query: str, limit: int = 5) -> list[Paper]:
    """英文主题词或 arXiv ID 检索，返回最多 5 篇；不使用模型编造论文信息。"""
    query = query.strip()
    if not query or len(query) > 300 or not 1 <= limit <= 5:
        raise PaperError("请输入 1～300 字符的英文检索词或 arXiv ID，每次最多 5 篇。")
    params = {"max_results": limit}
    if re.fullmatch(ID_PATTERN, query):
        params["id_list"] = query
    else:
        params.update(search_query=query if ":" in query else f"all:{query}", sortBy="relevance")
    try:
        async with new_client() as client:
            async with request_slot(), client.stream("GET", API_URL, params=params) as response:
                response.raise_for_status()
                content = bytearray()
                async for part in response.aiter_bytes():
                    if len(content) + len(part) > 2 * 1024 * 1024:
                        raise PaperError("论文检索响应过大，请缩小检索范围。")
                    content.extend(part)
        root = ET.fromstring(content)
        if root.tag != "{http://www.w3.org/2005/Atom}feed":
            raise PaperError("arXiv 返回了非预期的检索结果，请稍后重试。")
        ns = {"a": "http://www.w3.org/2005/Atom"}
        papers = []
        for entry in root.findall("a:entry", ns)[:limit]:
            paper_id = validate_id((entry.findtext("a:id", "", ns)).split("/abs/")[-1])
            clean = lambda path: " ".join(entry.findtext(path, "", ns).split())
            papers.append(Paper(paper_id=paper_id, title=clean("a:title"), summary=clean("a:summary"),
                                authors=[" ".join(a.findtext("a:name", "", ns).split())
                                         for a in entry.findall("a:author", ns)],
                                published=clean("a:published")))
        return papers
    except (httpx.HTTPError, ET.ParseError):
        raise PaperError("arXiv 检索暂时不可用，请稍后重试或手动下载 PDF 后导入。") from None


async def download_pdf(paper_id: str) -> bytes:
    """只下载 arXiv 官方 PDF，限制大小，并逐次检查重定向，禁止任意地址下载。"""
    url = httpx.URL(f"https://arxiv.org/pdf/{validate_id(paper_id)}")
    try:
        async with new_client() as client:
            for _ in range(4):
                if (url.scheme != "https" or url.host not in {"arxiv.org", "export.arxiv.org"}
                        or url.userinfo or url.port not in (None, 443) or not url.path.startswith("/pdf/")):
                    raise PaperError("论文下载被重定向到非官方 PDF 地址，已停止下载。")
                async with request_slot(), client.stream("GET", url) as response:
                    if response.is_redirect:
                        url = response.url.join(response.headers["location"])
                        continue
                    response.raise_for_status()
                    content = bytearray()
                    async for part in response.aiter_bytes():
                        if len(content) + len(part) > MAX_PDF_BYTES:
                            raise PaperError("论文 PDF 超过 20 MiB，请选择较小的论文。")
                        content.extend(part)
                    if b"%PDF-" not in content[:1024]:
                        raise PaperError("未取得有效 PDF，arXiv 可能正在限流，请稍后重试。")
                    return bytes(content)
        raise PaperError("论文下载重定向次数过多，请稍后重试。")
    except (httpx.HTTPError, KeyError):
        raise PaperError("论文下载失败，请检查网络后重试，或手动下载 PDF 后导入。") from None
