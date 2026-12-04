
import re
from typing import Any


SECTION_TYPES = {
    "abstract": "abstract",
    "introduction": "introduction",
    "background": "related_work",
    "related work": "related_work",
    "literature review": "related_work",
    "methodology": "methodology",
    "methods": "methodology",
    "method": "methodology",
    "approach": "methodology",
    "model architecture": "methodology",
    "encoder and decoder stacks": "methodology",
    "attention": "methodology",
    "scaled dot-product attention": "methodology",
    "multi-head attention": "methodology",
    "applications of attention in our model": "methodology",
    "position-wise feed-forward networks": "methodology",
    "embeddings and softmax": "methodology",
    "experiments": "experiments",
    "experimental setup": "experiments",
    "evaluation": "experiments",
    "results": "results",
    "findings": "results",
    "discussion": "discussion",
    "limitations": "limitations",
    "conclusion": "conclusion",
    "conclusions": "conclusion",
    "future work": "future_work",
    "future directions": "future_work",
    "why self-attention": "analysis",
    "training": "training",
    "model variations": "experiments",
    "regularization": "methodology",
    "references": "references",
    "bibliography": "references",
    "acknowledgements": "acknowledgements",
    "acknowledgments": "acknowledgements",
}


INLINE_SUBSECTION_HEADINGS = (
    "training data and batching",
    "hardware and schedule",
)


def normalize_heading(text: str) -> str:
    """Normalize numbered and multiline headings."""

    text = " ".join(text.split())

    text = re.sub(
        r"^\d+(?:\.\d+)*\.?\s*",
        "",
        text,
    )

    return text.strip(" .:-\t")


def identify_section_heading(
    text: str,
) -> dict[str, str] | None:
    """Identify recognized numbered and unnumbered headings."""

    cleaned = " ".join(text.split())

    if not cleaned or len(cleaned) > 100:
        return None

    heading = normalize_heading(cleaned)
    section_type = SECTION_TYPES.get(heading.lower())

    if section_type is None:
        return None

    return {
        "heading": heading,
        "section_type": section_type,
    }


def remove_inline_subsection_headings(text: str) -> str:
    """Remove known numbered subsection labels embedded in text."""

    for heading in INLINE_SUBSECTION_HEADINGS:
        pattern = (
            r"(?<!\w)"
            r"\d+(?:\.\d+)*\.?\s+"
            + re.escape(heading)
            + r"(?=\s|[:.-]|$)"
        )

        text = re.sub(
            pattern,
            "",
            text,
            flags=re.IGNORECASE,
        )

    return text.strip()


def is_page_number(text: str) -> bool:
    """Detect standalone page numbers."""

    return bool(re.fullmatch(r"\s*\d+\s*", text))


def is_footnote(text: str) -> bool:
    """Detect likely numbered footnotes."""

    return bool(re.match(r"^\s*\d+\s*[A-Z]", text))


def is_document_noise(text: str) -> bool:
    """Detect publication metadata and author footnotes."""

    text = text.strip()

    patterns = [
        r"^arXiv:\s*\d{4}\.\d{4,5}",
        r"^[Ã¢Ë†â€”*Ã¢â‚¬ Ã¢â‚¬Â¡]",
        r"^\d+(?:st|nd|rd|th)\s+Conference\b",
    ]

    return any(
        re.search(pattern, text, re.IGNORECASE)
        for pattern in patterns
    )


def is_table_caption(text: str) -> bool:
    """Detect standalone table and figure captions."""

    return bool(
        re.match(
            r"^\s*(?:table|figure|fig\.)\s*\d+[a-z]?\s*[:.]",
            text,
            re.IGNORECASE,
        )
    )


def is_reference_content(text: str) -> bool:
    """Detect numbered bibliography entries."""

    return bool(re.match(r"^\s*\[\d+\]\s+", text))


def make_section_key(
    heading: str,
    index: int,
) -> str:
    """Create a unique section key."""

    key = re.sub(
        r"[^a-z0-9]+",
        "_",
        heading.lower(),
    ).strip("_")

    return f"{key}_{index}"


def get_page_blocks(
    page: dict[str, Any],
) -> list[dict[str, Any]]:
    """Get layout-aware PDF blocks with a text fallback."""

    blocks = page.get("blocks")

    if blocks is not None:
        return blocks

    return [
        {"text": line, "bbox": {}}
        for line in page.get("text", "").splitlines()
        if line.strip()
    ]


def extract_sections(
    pdf_data: dict[str, Any],
) -> dict[str, Any]:
    """
    Extract research sections while preserving page-level text.

    If no recognized research sections exist, preserve the document
    as a general section so academic notes and other PDFs remain
    searchable.

    Existing recognized research sections retain their original
    extraction behavior and page-level citation information.
    """

    sections = {}
    current_section = None
    references_reached = False

    # Collect text outside recognized sections.
    # This is used only if no recognized sections are found.
    fallback_page_texts = []

    for page in pdf_data.get("pages", []):

        if references_reached:
            break

        page_number = page.get("page_number")

        for block in get_page_blocks(page):

            text = block.get("text", "").strip()

            if not text:
                continue

            text = remove_inline_subsection_headings(text)

            if not text:
                continue

            detected = identify_section_heading(text)

            if detected:

                heading = detected["heading"]
                section_type = detected["section_type"]

                if section_type == "references":
                    references_reached = True
                    current_section = None
                    break

                section_key = make_section_key(
                    heading,
                    len(sections) + 1,
                )

                current_section = section_key

                sections[current_section] = {
                    "heading": heading,
                    "section_type": section_type,
                    "text": "",
                    "start_page": page_number,
                    "end_page": page_number,
                    "page_texts": [],
                }

                continue

            if is_page_number(text):
                continue

            if is_footnote(text):
                continue

            if is_document_noise(text):
                continue

            if is_table_caption(text):
                continue

            if is_reference_content(text):
                continue

            if current_section:

                section = sections[current_section]

                if section["text"]:
                    section["text"] += "\n\n"

                section["text"] += text
                section["end_page"] = page_number

                page_entries = section["page_texts"]

                if (
                    not page_entries
                    or page_entries[-1]["page_number"] != page_number
                ):
                    page_entries.append({
                        "page_number": page_number,
                        "text": text,
                    })
                else:
                    page_entries[-1]["text"] += "\n\n" + text

            else:

                # Preserve content when no recognized heading
                # has been encountered.
                if (
                    not fallback_page_texts
                    or fallback_page_texts[-1]["page_number"] != page_number
                ):
                    fallback_page_texts.append({
                        "page_number": page_number,
                        "text": text,
                    })
                else:
                    fallback_page_texts[-1]["text"] += "\n\n" + text

    # If no recognized research sections exist, create one
    # general section containing the document's searchable text.
    if not sections and fallback_page_texts:

        combined_text = "\n\n".join(
            entry["text"]
            for entry in fallback_page_texts
        )

        sections["document_content"] = {
            "heading": "Document Content",
            "section_type": "general",
            "text": combined_text,
            "start_page": fallback_page_texts[0]["page_number"],
            "end_page": fallback_page_texts[-1]["page_number"],
            "page_texts": fallback_page_texts,
        }

    return {
        "filename": pdf_data.get("filename", ""),
        "sections": sections,
        "section_count": len(sections),
    }
