from typing import Any


def get_publication_year(value: Any) -> int | None:
    """Extract a four-digit publication year from a date or year."""

    if value is None:
        return None

    text = str(value).strip()

    if len(text) >= 4 and text[:4].isdigit():
        year = int(text[:4])
        if 1000 <= year <= 9999:
            return year

    return None


def matches_metadata_filters(
    chunk: dict[str, Any],
    paper_id: int | None = None,
    publication_year: int | None = None,
    section: str | None = None,
    section_type: str | None = None,
) -> bool:
    """Check whether a chunk satisfies all supplied metadata filters."""

    if paper_id is not None:
        try:
            if int(chunk.get("paper_id")) != int(paper_id):
                return False
        except (TypeError, ValueError):
            return False

    if publication_year is not None:
        chunk_year = get_publication_year(
            chunk.get("publication_year")
        )

        if chunk_year != int(publication_year):
            return False

    if section is not None:
        chunk_section = str(
            chunk.get("section", "")
        ).strip().casefold()

        if str(section).strip().casefold() not in chunk_section:
            return False

    if section_type is not None:
        chunk_type = str(
            chunk.get("section_type", "")
        ).strip().casefold()

        if chunk_type != str(section_type).strip().casefold():
            return False

    return True
