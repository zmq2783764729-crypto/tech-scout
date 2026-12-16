import argparse
from hashlib import file_digest, sha256
from pathlib import Path
import re

import tiktoken
from docling.datamodel.base_models import ConversionStatus, InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions
from docling.document_converter import DocumentConverter, PdfFormatOption
from docling_core.transforms.chunker.hybrid_chunker import HybridChunker
from docling_core.transforms.chunker.tokenizer.openai import OpenAITokenizer

from agent.rag.loading.loader import RAW_ROOT
from agent.schemas import Chunk


def split_pdf_by_structure(  # 论文 PDF：按文档结构分块，超长内容按 Token 限长
    path: Path,
    max_tokens: int = 512,
    use_ocr: bool = False,
    include_references: bool = False,
) -> list[Chunk]:
    """适合章节、正文、表格混合的论文 PDF，文件放在 data/raw 下。

    数字版论文默认直接读取文字，扫描版可开启 OCR。
    保留章节和 PDF 页码，表格拆分时重复表头。
    Token 用 cl100k_base 估算，效果依赖版面及公式解析质量。
    """
    path = Path(path).resolve()

    if not path.is_file():
        raise FileNotFoundError(f"找不到文件：{path}")
    if path.suffix.lower() != ".pdf":
        raise ValueError("此函数只接受 PDF")
    if max_tokens <= 0:
        raise ValueError("max_tokens 必须大于 0")

    source = path.relative_to(RAW_ROOT.resolve()).as_posix()

    # 用文件内容生成论文 ID。
    with path.open("rb") as file:
        digest = file_digest(file, "sha256").hexdigest()
    source_id = "pdf-" + digest[:24]

    # 先解析页面结构和阅读顺序，再进行分块。
    options = PdfPipelineOptions()
    options.do_ocr = use_ocr
    options.do_table_structure = True

    converter = DocumentConverter(format_options={
        InputFormat.PDF: PdfFormatOption(pipeline_options=options)
    })

    result = converter.convert(path)

    if result.status != ConversionStatus.SUCCESS:
        raise RuntimeError(f"PDF 未完整解析，状态为 {result.status}")

    document = result.document

    # 保存解析结构，其中保留原始元素及位置信息，方便排查。
    parsed_path = RAW_ROOT.parent / "index" / "pdf" / f"{source_id}.json"
    parsed_path.parent.mkdir(parents=True, exist_ok=True)
    document.save_as_json(parsed_path)

    # 这里只做本地 Token 计数，不调用 OpenAI 模型。
    tokenizer = OpenAITokenizer(
        tokenizer=tiktoken.get_encoding("cl100k_base"),
        max_tokens=max_tokens,
    )

    chunker = HybridChunker(
        tokenizer=tokenizer,
        merge_peers=True,
        repeat_table_header=True,
    )

    chunks = []

    for index, part in enumerate(chunker.chunk(dl_doc=document), start=1):
        headings = part.meta.headings or []

        # 按识别到的章节标题过滤参考文献。
        # 完整内容仍然保存在前面的解析 JSON 中。
        if not include_references and any(
            re.fullmatch(
                r"(?:\d+[.\d]*\s*)?(?:references|bibliography|参考文献)",
                heading.strip(),
                flags=re.IGNORECASE,
            )
            for heading in headings
        ):
            continue

        if not part.text.strip():
            continue

        # 附加已识别的标题上下文，方便单独检索时理解这一块。
        text = chunker.contextualize(chunk=part)

        # 页码来自 PDF 原始元素，不使用文本行号代替。
        pages = sorted({
            position.page_no
            for item in part.meta.doc_items
            for position in item.prov
        })

        if not pages:
            raise ValueError(f"第 {index} 个块缺少 PDF 页码，请检查解析结果")

        if tokenizer.count_tokens(text) > max_tokens:
            raise ValueError(
                f"第 {index} 个块的标题或内容过长，"
                "请检查或调整 max_tokens"
            )

        section = " > ".join(headings) or "未识别章节"
        page_text = ",".join(map(str, pages))
        locator = f"PDF页 {page_text} | {section} | 块{index}"

        identity = f"{source}:{digest}:{index}:{locator}:{text}"

        chunks.append(Chunk(
            source_id=source_id,
            source=source,
            locator=locator,
            text=text,
            chunk_id="chunk-" + sha256(identity.encode()).hexdigest()[:24],
        ))

    if not chunks:
        raise ValueError("没有提取到可用文本，请检查 PDF 或尝试开启 OCR")

    return chunks


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="解析并查看论文 PDF 分块")
    parser.add_argument("path", type=Path)
    parser.add_argument("--ocr", action="store_true")
    args = parser.parse_args()

    chunks = split_pdf_by_structure(args.path, use_ocr=args.ocr)

    print(f"生成了 {len(chunks)} 个文本块")

    for chunk in chunks[:3]:
        print(f"\n来源：{chunk.source}\n位置：{chunk.locator}")
        print(chunk.text[:500])