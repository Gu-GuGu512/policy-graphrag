import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

_STRIP_RE = re.compile(
    r"[\s　，。；：！？、（）《》〈〉“”‘’【】·,.;:!?()<>\"'`~@#$%^&*+=|\\/—…\-]+"
)
_CJK_RE = re.compile(r"[一-鿿]+")
_ASCII_RE = re.compile(r"[a-z0-9]+")


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).lower()
    return _STRIP_RE.sub("", text)


def tokens(text: str) -> list[str]:
    text = unicodedata.normalize("NFKC", text).lower()
    out: list[str] = []
    for run in _CJK_RE.findall(text):
        if len(run) == 1:
            out.append(run)
        else:
            out.extend(run[i : i + 2] for i in range(len(run) - 1))
    out.extend(_ASCII_RE.findall(text))
    return out


@dataclass
class Section:
    doc: str
    title: str
    order: int
    text: str


@dataclass
class Document:
    doc_id: str
    title: str
    sections: list[Section] = field(default_factory=list)


def parse_doc(path: Path) -> Document:
    lines = path.read_text(encoding="utf-8").splitlines()
    doc_id = path.stem.split("-", 1)[0]
    title = ""
    sections: list[Section] = []
    current_title = None
    current_lines: list[str] = []

    def flush():
        if current_title is not None:
            sections.append(
                Section(
                    doc=doc_id,
                    title=current_title,
                    order=len(sections),
                    text="\n".join(current_lines).strip(),
                )
            )

    for line in lines:
        if line.startswith("# "):
            title = line[2:].strip()
        elif line.startswith("## "):
            flush()
            current_title = line[3:].strip()
            current_lines = []
        elif current_title is not None:
            current_lines.append(line)
    flush()
    return Document(doc_id=doc_id, title=title, sections=sections)


def parse_docs(docs_dir: Path) -> list[Document]:
    return [parse_doc(p) for p in sorted(docs_dir.glob("D*.md"))]


def split_text(text: str, max_chars: int) -> list[str]:
    paragraphs = [p.strip() for p in text.split("\n") if p.strip()]
    chunks: list[str] = []
    buf = ""
    for para in paragraphs:
        if buf and len(buf) + len(para) + 1 > max_chars:
            chunks.append(buf)
            buf = para
        else:
            buf = f"{buf}\n{para}" if buf else para
    if buf:
        chunks.append(buf)
    return chunks


@dataclass
class Chunk:
    chunk_id: str
    doc: str
    section: str
    text: str


def build_chunks(docs: list[Document], max_chars: int) -> list[Chunk]:
    chunks: list[Chunk] = []
    for doc in docs:
        for section in doc.sections:
            parts = split_text(section.text, max_chars)
            for i, part in enumerate(parts):
                chunks.append(
                    Chunk(
                        chunk_id=f"{section.doc}#{section.title}#{i}",
                        doc=section.doc,
                        section=section.title,
                        text=part,
                    )
                )
    return chunks
