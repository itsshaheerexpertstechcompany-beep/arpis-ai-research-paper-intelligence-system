
from typing import Any

from app.retrieval.metadata_filters import get_publication_year


def chunk_text(text: str, chunk_size: int = 1000, overlap: int = 200) -> list[str]:
    """Divide text into overlapping chunks."""

    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero.")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("Invalid overlap value.")

    text = " ".join(text.split())
    if not text:
        return []

    chunks = []
    start = 0

    while start < len(text):
        end = min(start + chunk_size, len(text))

        if end < len(text):
            boundary = text.rfind(" ", start, end)
            if boundary > start:
                end = boundary

        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)

        if end >= len(text):
            break

        start = end - overlap

    return chunks


def chunk_paper(
    sections_data: dict[str, Any],
    chunk_size: int = 1000,
    overlap: int = 200,
    paper_id: int | None = None,
    publication_date: Any = None,
    publication_year: int | None = None,
) -> list[dict[str, Any]]:
    """Create searchable chunks with paper metadata and accurate page citations."""

    if publication_year is None:
        publication_year = get_publication_year(publication_date)

    chunks = []
    chunk_id = 0

    for section in sections_data.get("sections", {}).values():
        page_texts = section.get("page_texts", [])

        if page_texts:
            source_pages = page_texts
        else:
            source_pages = [{
                "page_number": section.get("start_page"),
                "text": section.get("text", ""),
            }]

        for page_entry in source_pages:
            page_number = page_entry.get("page_number")
            page_text = page_entry.get("text", "")

            if not page_text.strip():
                continue

            for content in chunk_text(page_text, chunk_size, overlap):
                chunk_id += 1

                chunks.append({
                    "chunk_id": chunk_id,
                    "paper_id": paper_id,
                    "publication_year": publication_year,
                    "filename": sections_data.get("filename", ""),
                    "section": section.get("heading", ""),
                    "section_type": section.get("section_type", ""),
                    "start_page": page_number,
                    "end_page": page_number,
                    "text": content,
                })

    return chunks
