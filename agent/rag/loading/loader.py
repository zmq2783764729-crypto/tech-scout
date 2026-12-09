from hashlib import sha256
from pathlib import Path

from agent.schemas import Document

RAW_ROOT = Path(__file__).resolve().parents[3] / "data" / "raw"


def load_documents(path: Path) -> list[Document]:
    path = path.resolve()

    if not path.is_file():
        raise FileNotFoundError(f"找不到文件：{path}")

    if path.suffix.lower() not in {".txt", ".md"}:
        raise ValueError("目前只支持 TXT 和 Markdown")

    source = path.relative_to(RAW_ROOT.resolve()).as_posix()
    text = path.read_text(encoding="utf-8-sig")

    if not text.strip():
        return []

    source_id = "doc-" + sha256(
        source.encode("utf-8")
    ).hexdigest()[:16]

    document = Document(
        source_id=source_id,
        source=source,
        locator=f"L1-L{len(text.splitlines())}",
        text=text,
    )

    return [document]