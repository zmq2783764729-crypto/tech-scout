"""OpenAlex 期刊检索与 arXiv 检索。下载地址仅从可信元数据解析，不接受用户或模型传入的 URL。"""

import asyncio
from contextlib import asynccontextmanager, nullcontext
import json
import os
import re
import time
from typing import Literal
import xml.etree.ElementTree as ET

import httpx
from pydantic import BaseModel, computed_field

API_URL = "https://export.arxiv.org/api/query"
OPENALEX_URL = "https://api.openalex.org/works"
PaperSource = Literal["openalex", "arxiv"]
WORK_ID = r"W[0-9]{1,18}"
# 仅允许已知出版平台和开放存档的 HTTPS 地址，重定向也做相同检查。
PDF_HOSTS = {
    "jmlr.org", "www.jmlr.org", "aclanthology.org", "direct.mit.edu", "dl.acm.org",
    "ieeexplore.ieee.org", "link.springer.com", "www.nature.com", "www.sciencedirect.com",
    "journals.plos.org", "www.frontiersin.org", "www.mdpi.com", "mdpi-res.com",
    "pmc.ncbi.nlm.nih.gov", "cdn.ncbi.nlm.nih.gov", "academic.oup.com",
    "onlinelibrary.wiley.com", "journals.sagepub.com", "www.tandfonline.com",
    "www.science.org", "www.jair.org", "jair.org", "peerj.com",
}
MAX_PDF_BYTES = 20 * 1024 * 1024
ID_PATTERN = r"(?:\d{4}\.\d{4,5}|[a-z-]+(?:\.[A-Z]{2})?/\d{7})(?:v\d+)?"
REQUEST_LOCK = asyncio.Lock()
last_request = 0.0


class PaperError(ValueError):
    """可直接展示给用户的论文服务错误。"""


def validate_id(paper_id: str) -> str:
    if re.fullmatch(WORK_ID, paper_id.upper()):
        return paper_id.upper()
    if not re.fullmatch(ID_PATTERN, paper_id):
        raise PaperError("请输入 OpenAlex 论文 ID（W 加数字）或 arXiv ID。")
    return paper_id


class Paper(BaseModel):
    paper_id: str
    title: str
    authors: list[str]
    summary: str
    published: str
    journal: str | None = None

    @computed_field
    @property
    def page_url(self) -> str:
        key = validate_id(self.paper_id)
        return f"https://openalex.org/{key}" if key.startswith("W") else f"https://arxiv.org/abs/{key}"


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


async def read_limited(response, limit: int, message: str) -> bytes:
    content = bytearray()
    async for part in response.aiter_bytes():
        if len(content) + len(part) > limit:
            raise PaperError(message)
        content.extend(part)
    return bytes(content)


def trusted_pdf(url: httpx.URL) -> bool:
    return (url.scheme == "https" and url.host in PDF_HOSTS
            and not url.userinfo and url.port in (None, 443))


def paper_listing(papers: list[Paper], links: dict) -> dict:
    """网页与 Agent 共享导入条件，返回 ID 列表，避免将 PDF 地址暴露给模型。"""
    return {"papers": [p.model_dump() for p in papers],
            "importable_ids": [p.paper_id for p in papers if not p.paper_id.startswith("W") or p.paper_id in links]}


def journal_papers(works, links) -> list[Paper]:
    """还原 OpenAlex 的倒排摘要。下载地址仅在本次请求内使用，不写入 Paper。"""
    papers = []
    for work in works:
        source = (work.get("primary_location") or {}).get("source") or {}
        key = (work.get("id") or "").rsplit("/", 1)[-1]
        if (not re.fullmatch(WORK_ID, key) or source.get("type") != "journal"
                or work.get("type") not in ("article", "review") or work.get("is_retracted") or not work.get("title")):
            continue
        index = work.get("abstract_inverted_index") or {}
        tokens = sorted((pos, word) for word, positions in index.items() for pos in positions)
        authors = [(item.get("author") or {}).get("display_name") for item in work.get("authorships") or []]
        papers.append(Paper(paper_id=key, title=work["title"], authors=[a for a in authors if a],
                            published=work.get("publication_date") or "", journal=source.get("display_name"),
                            summary=" ".join(word for _, word in tokens)))
        for loc in work.get("locations") or []:
            if loc.get("is_oa") and loc.get("pdf_url") and loc.get("version") != "submittedVersion":
                try:
                    url = httpx.URL(loc["pdf_url"])
                except httpx.InvalidURL:
                    continue
                if trusted_pdf(url):
                    links[key] = url
                    break
    return papers


async def search_openalex(query, limit, links):
    key = query.upper() if re.fullmatch(WORK_ID, query.upper()) else None
    url = f"{OPENALEX_URL}/{key}" if key else OPENALEX_URL
    params = {"select": "id,title,type,authorships,publication_date,primary_location,abstract_inverted_index,locations,is_retracted"}
    if not key:
        params.update(search=query, per_page=limit,
                      filter="primary_location.source.type:journal,type:article|review,is_retracted:false")
    if api_key := os.getenv("OPENALEX_API_KEY", "").strip():
        params["api_key"] = api_key
    try:
        async with new_client() as client, client.stream("GET", url, params=params) as response:
            if key and response.status_code == 404:
                return []
            if response.status_code == 429:
                raise PaperError("OpenAlex 请求受限，请稍后重试或检查 .env 中的 OPENALEX_API_KEY 及可用额度。")
            if response.status_code in (401, 403):
                raise PaperError("OpenAlex 拒绝了请求，请检查 OPENALEX_API_KEY 是否有效。")
            response.raise_for_status()
            data = await read_limited(response, 2 * 1024**2, "OpenAlex 响应过大，请减少返回篇数。")
        body = json.loads(data)
        works = [body] if key else body["results"]
        if not isinstance(works, list):
            raise TypeError
        papers = journal_papers(works[:limit], links)
        return [p for p in papers if not key or p.paper_id == key]
    except PaperError:
        raise
    except (httpx.HTTPError, ValueError, KeyError, TypeError, AttributeError):
        raise PaperError("OpenAlex 检索暂时不可用，请稍后重试或手动上传 PDF。") from None


async def search_papers(query: str, limit: int = 5, source: PaperSource = "openalex",
                        *, pdf_links: dict | None = None) -> list[Paper]:
    """关键词默认查期刊，显式论文 ID 优先于来源选择。"""
    query = query.strip()
    if not query or len(query) > 300 or not 1 <= limit <= 5:
        raise PaperError("请输入 1～300 字符的检索词或论文 ID，每次最多 5 篇。")
    if re.fullmatch(WORK_ID, query.upper()) or (source == "openalex" and not re.fullmatch(ID_PATTERN, query)):
        return await search_openalex(query, limit, pdf_links if pdf_links is not None else {})
    params = {"max_results": limit}
    if re.fullmatch(ID_PATTERN, query):
        params["id_list"] = query
    else:
        params.update(search_query=query if ":" in query else f"all:{query}", sortBy="relevance")
    try:
        async with new_client() as client:
            async with request_slot(), client.stream("GET", API_URL, params=params) as response:
                response.raise_for_status()
                content = await read_limited(response, 2 * 1024**2, "论文检索响应过大，请缩小检索范围。")
        root = ET.fromstring(content)
        if root.tag != "{http://www.w3.org/2005/Atom}feed":
            raise PaperError("arXiv 返回了非预期的检索结果，请稍后重试。")
        ns = {"a": "http://www.w3.org/2005/Atom"}
        papers = []
        for entry in root.findall("a:entry", ns)[:limit]:
            paper_id = validate_id((entry.findtext("a:id", "", ns)).split("/abs/")[-1])
            if paper_id.startswith("W"):
                continue
            clean = lambda path: " ".join(entry.findtext(path, "", ns).split())
            papers.append(Paper(paper_id=paper_id, title=clean("a:title"), summary=clean("a:summary"),
                                authors=[" ".join(a.findtext("a:name", "", ns).split())
                                         for a in entry.findall("a:author", ns)],
                                published=clean("a:published")))
        return papers
    except (httpx.HTTPError, ET.ParseError):
        raise PaperError("arXiv 检索暂时不可用，请稍后重试或手动下载 PDF 后导入。") from None


async def download_pdf(paper_id: str, *, pdf_links: dict | None = None) -> bytes:
    """OpenAlex 只用服务端按 ID 复查的开放地址，arXiv 只访问官方 PDF。"""
    key = validate_id(paper_id)
    journal = key.startswith("W")
    url = (pdf_links or {}).get(key) if journal else httpx.URL(f"https://arxiv.org/pdf/{key}")
    if not url:
        raise PaperError("没有可自动下载的开放 PDF，请打开论文详情获取全文后手动上传。")
    try:
        async with new_client() as client:
            for _ in range(4):
                if journal:
                    if not trusted_pdf(url):
                        raise PaperError("下载地址不在支持范围内，请手动上传 PDF。")
                elif (url.scheme != "https" or url.host not in {"arxiv.org", "export.arxiv.org"}
                      or url.userinfo or url.port not in (None, 443) or not url.path.startswith("/pdf/")):
                    raise PaperError("论文下载被重定向到非官方 PDF 地址，已停止下载。")
                async with (nullcontext() if journal else request_slot()), client.stream("GET", url) as response:
                    if response.is_redirect:
                        url = response.url.join(response.headers["location"])
                        continue
                    response.raise_for_status()
                    content = await read_limited(response, MAX_PDF_BYTES, "论文 PDF 超过 20 MiB，请选择较小的论文。")
                    if b"%PDF-" not in content[:1024]:
                        raise PaperError("未取得有效 PDF，请稍后重试或手动上传。")
                    return content
        raise PaperError("论文下载重定向次数过多，请稍后重试。")
    except (httpx.HTTPError, httpx.InvalidURL, KeyError):
        raise PaperError("论文下载失败，请检查网络后重试，或手动下载 PDF 后导入。") from None
