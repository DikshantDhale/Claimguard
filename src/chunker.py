from dataclasses import dataclass
import hashlib
import re


@dataclass(frozen=True)
class PolicyChunk:
    chunk_id: str
    source_document: str
    page: int
    section: str
    text: str


def compute_file_hash(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as policy_file:
        for block in iter(lambda: policy_file.read(65536), b""):
            digest.update(block)
    return digest.hexdigest()


def _paragraphs(text: str) -> list[tuple[int, int, str]]:
    return [
        (match.start(), match.end(), match.group())
        for match in re.finditer(r"\S.*?(?=\n[ \t]*\n|\Z)", text, re.S)
    ]


def _chunk_section(text: str) -> list[str]:
    paragraphs = _paragraphs(text)
    if not paragraphs:
        return []
    chunks: list[str] = []
    first = last = 0
    words = 0
    for index, (start, end, paragraph) in enumerate(paragraphs):
        count = len(paragraph.split())
        if index > first and (words >= 120 or words + count > 250):
            chunks.append(text[paragraphs[first][0]:paragraphs[last][1]])
            first, words = index, 0
        last = index
        words += count
    chunks.append(text[paragraphs[first][0]:paragraphs[last][1]])
    return chunks


def load_and_chunk_policy(
    policy_path: str = "data/policy_v1.md", source_document: str = "policy_v1"
) -> tuple[list[PolicyChunk], str]:
    with open(policy_path, "r", encoding="utf-8", newline="") as policy_file:
        text = policy_file.read()
    policy_hash = compute_file_hash(policy_path)
    lines = list(re.finditer(r"[^\n]*(?:\n|\Z)", text))
    page = None
    section = None
    body_start = 0
    sections: list[tuple[int, str, str]] = []

    def save(end: int) -> None:
        if page is not None and section is not None:
            sections.append((page, section, text[body_start:end]))

    for line in lines:
        value = line.group().rstrip("\r\n")
        marker = re.fullmatch(r"\[PAGE (\d+)\]", value)
        heading = re.fullmatch(r"## (Section .+)", value)
        if marker:
            save(line.start())
            page, section = int(marker.group(1)), None
            body_start = line.end()
        elif heading and page is not None:
            save(line.start())
            section = heading.group(1)
            body_start = line.end()
    save(len(text))

    chunks: list[PolicyChunk] = []
    page_counts: dict[int, int] = {}
    for page_number, section_name, body in sections:
        for chunk_text in _chunk_section(body):
            page_counts[page_number] = page_counts.get(page_number, 0) + 1
            chunks.append(PolicyChunk(
                chunk_id=f"{source_document}_p{page_number}_c{page_counts[page_number]}",
                source_document=source_document,
                page=page_number,
                section=section_name,
                text=chunk_text,
            ))
    return chunks, policy_hash
