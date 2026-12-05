"""Page-aware policy document loading and deterministic text chunking."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
from pathlib import Path
import re


@dataclass(frozen=True)
class PolicyChunk:
    policy_id: str
    source_document: str
    page: int
    section: str
    chunk_id: str
    policy_hash: str
    text: str

    def to_dict(self) -> dict:
        return asdict(self)


def _heading(line: str) -> str | None:
    line = line.strip()
    if re.match(r"^#{1,6}\s+", line):
        return re.sub(r"^#{1,6}\s+", "", line).strip()
    # Common headings from extracted Indian policy PDFs.
    if len(line) <= 120 and line and (line.isupper() or re.match(r"^(section|chapter|part)\s+\d", line, re.I)):
        return line
    if (len(line) <= 90 and len(line.split()) <= 12 and not re.search(r"[.!?;]$", line)
            and any(character.isalpha() for character in line) and line.istitle()):
        return line
    return None


def _window_text(text: str, limit: int, overlap: int) -> list[str]:
    """Window a section at whitespace boundaries without exceeding the size target."""
    windows = []
    start = 0
    while start < len(text):
        end = min(len(text), start + limit)
        if end < len(text):
            boundary = text.rfind("\n\n", start + limit // 2, end)
            if boundary < 0:
                boundary = text.rfind(" ", start + limit // 2, end)
            if boundary > start:
                end = boundary
        value = text[start:end].strip()
        if value:
            windows.append(value)
        if end >= len(text):
            break
        start = max(start + 1, end - overlap)
        while start < end and text[start].isspace():
            start += 1
    return windows


def _chunk_page(page_text: str, page: int, policy_id: str, source_document: str,
                policy_hash: str, max_chars: int, overlap: int) -> list[PolicyChunk]:
    sections: list[tuple[str, list[str]]] = []
    current_section = f"Page {page}"
    section_lines: list[str] = []
    for raw in page_text.splitlines(keepends=True):
        title = _heading(raw)
        if title:
            if section_lines:
                sections.append((current_section, section_lines))
                section_lines = []
            current_section = title
        else:
            section_lines.append(raw)
    if section_lines:
        sections.append((current_section, section_lines))

    result: list[PolicyChunk] = []
    page_chunk = 0
    for section, parts in sections:
        section_text = "".join(parts)
        for value in _window_text(section_text, max_chars, overlap):
            page_chunk += 1
            result.append(PolicyChunk(policy_id, source_document, page, section,
                                      f"{policy_id}_p{page}_c{page_chunk}", policy_hash, value))
    return result


def load_and_chunk_document(path: str | Path, policy_id: str | None = None,
                            source_document: str | None = None, *,
                            max_chars: int = 1100, overlap: int = 150) -> list[PolicyChunk]:
    """Load PDF/Markdown/plain text and return page-preserving overlapping chunks."""
    file_path = Path(path)
    suffix = file_path.suffix.lower()
    if suffix not in {".pdf", ".md", ".txt"}:
        raise ValueError("Unsupported policy document type; upload a PDF, Markdown, or text file")
    if max_chars <= 0 or overlap < 0 or overlap >= max_chars:
        raise ValueError("max_chars must be positive and overlap must be between zero and max_chars")
    raw = file_path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    policy_id = policy_id or file_path.stem
    source_document = source_document or file_path.name
    if suffix == ".pdf":
        try:
            from pypdf import PdfReader
        except ImportError as exc:
            raise ImportError("Install pypdf to ingest PDF policy documents") from exc
        try:
            reader = PdfReader(str(file_path))
            pages = [(page_number, page.extract_text() or "")
                     for page_number, page in enumerate(reader.pages, 1)]
        except Exception as exc:
            raise ValueError(f"Could not read policy PDF: {exc}") from exc
        if not pages or not any(text.strip() for _, text in pages):
            raise ValueError("This PDF contains no extractable text. Scanned image-only PDFs require OCR, which is out of scope.")
    else:
        try:
            text = raw.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise ValueError("Policy text files must be UTF-8 encoded") from exc
        markers = list(re.finditer(r"(?m)^\[PAGE (\d+)\][ \t]*\r?$", text))
        if markers:
            pages = []
            for index, marker in enumerate(markers):
                end = markers[index + 1].start() if index + 1 < len(markers) else len(text)
                pages.append((int(marker.group(1)), text[marker.end():end]))
        else:
            pages = [(1, text)]
    chunks = []
    for page_num, text in pages:
        chunks.extend(_chunk_page(text, page_num, policy_id, source_document, digest, max_chars, overlap))
    if not chunks:
        raise ValueError("Policy document contains no extractable text")
    return chunks


def load_policy_chunks(path: str | Path, policy_id: str | None = None,
                       source_document: str | None = None, **kwargs) -> list[dict]:
    """Convenience API returning JSON-serializable chunk dictionaries."""
    return [chunk.to_dict() for chunk in load_and_chunk_document(path, policy_id, source_document, **kwargs)]

