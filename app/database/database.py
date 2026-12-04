
import json
import sqlite3
from pathlib import Path
from typing import Any

from app.config import DATA_DIR, MAX_PAPERS


DATABASE_PATH = DATA_DIR / "arpis.db"


class PaperCapacityError(Exception):
    """Raised when the ARPIS paper library reaches its capacity."""

    pass


def get_connection() -> sqlite3.Connection:
    """Create and return a connection to the ARPIS database."""

    DATABASE_PATH.parent.mkdir(parents=True, exist_ok=True)

    connection = sqlite3.connect(
        DATABASE_PATH,
        timeout=30,
    )

    connection.row_factory = sqlite3.Row

    return connection


def initialize_database() -> None:
    """Create the papers table and safely migrate existing databases."""

    with get_connection() as connection:

        connection.execute("""
            CREATE TABLE IF NOT EXISTS papers (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                arxiv_id TEXT UNIQUE,
                title TEXT NOT NULL,
                authors TEXT,
                abstract TEXT,
                published TEXT,
                categories TEXT,
                filename TEXT,
                total_pages INTEGER,
                metadata_source TEXT,
                sections_json TEXT DEFAULT '{}',
                research_intelligence_json TEXT DEFAULT '{}',
                pdf_sha256 TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)

        existing_columns = {
            row["name"]
            for row in connection.execute(
                "PRAGMA table_info(papers)"
            ).fetchall()
        }

        migrations = {
            "sections_json": "TEXT DEFAULT '{}'",
            "research_intelligence_json": "TEXT DEFAULT '{}'",
            "pdf_sha256": "TEXT",
        }

        for column, definition in migrations.items():

            if column not in existing_columns:
                connection.execute(
                    f"ALTER TABLE papers ADD COLUMN "
                    f"{column} {definition}"
                )

        connection.execute("""
            CREATE UNIQUE INDEX IF NOT EXISTS
            idx_papers_pdf_sha256
            ON papers(pdf_sha256)
            WHERE pdf_sha256 IS NOT NULL
              AND pdf_sha256 != ''
        """)

        connection.commit()


def find_paper_by_arxiv_id(
    arxiv_id: str,
) -> dict[str, Any] | None:
    """Find an existing paper by its arXiv identifier."""

    if not arxiv_id:
        return None

    initialize_database()

    with get_connection() as connection:

        row = connection.execute("""
            SELECT *
            FROM papers
            WHERE arxiv_id = ?
        """, (arxiv_id,)).fetchone()

    return decode_paper(row) if row else None


def find_paper_by_pdf_hash(
    pdf_sha256: str,
) -> dict[str, Any] | None:
    """Find an existing paper by its PDF SHA-256 hash."""

    if not pdf_sha256:
        return None

    initialize_database()

    with get_connection() as connection:

        row = connection.execute("""
            SELECT *
            FROM papers
            WHERE pdf_sha256 = ?
        """, (pdf_sha256,)).fetchone()

    return decode_paper(row) if row else None


def set_paper_pdf_hash(
    paper_id: int,
    pdf_sha256: str,
) -> None:
    """Attach a hash to an existing record if it has no hash yet."""

    if not pdf_sha256:
        raise ValueError("PDF hash cannot be empty.")

    initialize_database()

    with get_connection() as connection:

        connection.execute("""
            UPDATE papers
            SET pdf_sha256 = ?
            WHERE id = ?
              AND (pdf_sha256 IS NULL OR pdf_sha256 = '')
        """, (pdf_sha256, paper_id))


def insert_paper(metadata: dict[str, Any]) -> int:
    """
    Insert or update a research paper.

    Enforces MAX_PAPERS inside an immediate SQLite transaction
    to prevent concurrent insertions from exceeding capacity.
    """

    initialize_database()

    title = metadata.get("title") or "Unknown Title"
    arxiv_id = metadata.get("arxiv_id")
    pdf_sha256 = metadata.get("pdf_sha256")

    authors = json.dumps(
        metadata.get("authors", []),
        ensure_ascii=False,
    )

    categories = json.dumps(
        metadata.get("categories", []),
        ensure_ascii=False,
    )

    sections = json.dumps(
        metadata.get("sections", {}),
        ensure_ascii=False,
    )

    intelligence = json.dumps(
        metadata.get("research_intelligence", {}),
        ensure_ascii=False,
    )

    values = (
        title,
        authors,
        metadata.get("abstract", ""),
        metadata.get("published"),
        categories,
        metadata.get("filename", ""),
        metadata.get("total_pages", 0),
        metadata.get("metadata_source", "PDF"),
        sections,
        intelligence,
        pdf_sha256,
    )

    with get_connection() as connection:

        connection.execute("BEGIN IMMEDIATE")

        if arxiv_id:

            existing = connection.execute("""
                SELECT id
                FROM papers
                WHERE arxiv_id = ?
            """, (arxiv_id,)).fetchone()

            if existing:

                connection.execute("""
                    UPDATE papers SET
                        title = ?,
                        authors = ?,
                        abstract = ?,
                        published = ?,
                        categories = ?,
                        filename = ?,
                        total_pages = ?,
                        metadata_source = ?,
                        sections_json = ?,
                        research_intelligence_json = ?,
                        pdf_sha256 = COALESCE(
                            ?, pdf_sha256
                        )
                    WHERE id = ?
                """, (*values, existing["id"]))

                return existing["id"]

        paper_count = connection.execute("""
            SELECT COUNT(*) AS total
            FROM papers
        """).fetchone()["total"]

        if paper_count >= MAX_PAPERS:

            raise PaperCapacityError(
                f"Paper library capacity reached: "
                f"{paper_count}/{MAX_PAPERS}. "
                "Cannot add another paper."
            )

        if arxiv_id:

            cursor = connection.execute("""
                INSERT INTO papers (
                    arxiv_id,
                    title,
                    authors,
                    abstract,
                    published,
                    categories,
                    filename,
                    total_pages,
                    metadata_source,
                    sections_json,
                    research_intelligence_json,
                    pdf_sha256
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (arxiv_id, *values))

        else:

            cursor = connection.execute("""
                INSERT INTO papers (
                    title,
                    authors,
                    abstract,
                    published,
                    categories,
                    filename,
                    total_pages,
                    metadata_source,
                    sections_json,
                    research_intelligence_json,
                    pdf_sha256
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, values)

        return cursor.lastrowid


def insert_new_paper(
    metadata: dict[str, Any],
) -> tuple[int, bool]:
    """
    Insert a genuinely new paper without updating existing records.

    Returns:
        (paper_id, True): A new paper was inserted.
        (existing_paper_id, False): A duplicate already exists.

    Duplicate detection and capacity enforcement happen inside
    one immediate SQLite transaction.
    """

    initialize_database()

    arxiv_id = metadata.get("arxiv_id")
    pdf_sha256 = metadata.get("pdf_sha256")

    title = metadata.get("title") or "Unknown Title"

    authors = json.dumps(
        metadata.get("authors", []),
        ensure_ascii=False,
    )

    categories = json.dumps(
        metadata.get("categories", []),
        ensure_ascii=False,
    )

    sections = json.dumps(
        metadata.get("sections", {}),
        ensure_ascii=False,
    )

    intelligence = json.dumps(
        metadata.get("research_intelligence", {}),
        ensure_ascii=False,
    )

    values = (
        title,
        authors,
        metadata.get("abstract", ""),
        metadata.get("published"),
        categories,
        metadata.get("filename", ""),
        metadata.get("total_pages", 0),
        metadata.get("metadata_source", "PDF"),
        sections,
        intelligence,
        pdf_sha256,
    )

    with get_connection() as connection:

        connection.execute("BEGIN IMMEDIATE")

        # Check existing arXiv records.
        if arxiv_id:

            existing = connection.execute("""
                SELECT id
                FROM papers
                WHERE arxiv_id = ?
            """, (arxiv_id,)).fetchone()

            if existing:
                return existing["id"], False

        # Check identical PDF content.
        if pdf_sha256:

            existing = connection.execute("""
                SELECT id
                FROM papers
                WHERE pdf_sha256 = ?
            """, (pdf_sha256,)).fetchone()

            if existing:
                return existing["id"], False

        # Enforce the library capacity.
        paper_count = connection.execute("""
            SELECT COUNT(*) AS total
            FROM papers
        """).fetchone()["total"]

        if paper_count >= MAX_PAPERS:

            raise PaperCapacityError(
                f"Paper library capacity reached: "
                f"{paper_count}/{MAX_PAPERS}. "
                "Cannot add another paper."
            )

        if arxiv_id:

            cursor = connection.execute("""
                INSERT INTO papers (
                    arxiv_id,
                    title,
                    authors,
                    abstract,
                    published,
                    categories,
                    filename,
                    total_pages,
                    metadata_source,
                    sections_json,
                    research_intelligence_json,
                    pdf_sha256
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (arxiv_id, *values))

        else:

            cursor = connection.execute("""
                INSERT INTO papers (
                    title,
                    authors,
                    abstract,
                    published,
                    categories,
                    filename,
                    total_pages,
                    metadata_source,
                    sections_json,
                    research_intelligence_json,
                    pdf_sha256
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, values)

        return cursor.lastrowid, True


def delete_paper(paper_id: int) -> bool:
    """Delete a paper record by its database ID."""

    initialize_database()

    with get_connection() as connection:

        cursor = connection.execute("""
            DELETE FROM papers
            WHERE id = ?
        """, (paper_id,))

        return cursor.rowcount > 0


def decode_paper(row: sqlite3.Row) -> dict[str, Any]:
    """Convert database JSON fields into Python objects."""

    paper = dict(row)

    for field in (
        "authors",
        "categories",
        "sections_json",
        "research_intelligence_json",
    ):

        raw_value = paper.get(field)

        try:
            paper[field] = json.loads(raw_value or "{}")

        except (json.JSONDecodeError, TypeError):
            paper[field] = {}

    paper["sections"] = paper.pop("sections_json")

    paper["research_intelligence"] = paper.pop(
        "research_intelligence_json"
    )

    return paper


def get_paper_count() -> int:
    """Return the total number of papers in the database."""

    initialize_database()

    with get_connection() as connection:

        row = connection.execute("""
            SELECT COUNT(*) AS total
            FROM papers
        """).fetchone()

    return row["total"]


def get_all_papers() -> list[dict[str, Any]]:
    """Retrieve all research papers stored in the database."""

    initialize_database()

    with get_connection() as connection:

        rows = connection.execute("""
            SELECT *
            FROM papers
            ORDER BY id ASC
        """).fetchall()

    return [decode_paper(row) for row in rows]


def search_papers(query: str) -> list[dict[str, Any]]:
    """Search papers by title, authors, or abstract."""

    query = query.strip()

    if not query:
        return []

    initialize_database()

    search_term = f"%{query}%"

    with get_connection() as connection:

        rows = connection.execute("""
            SELECT *
            FROM papers
            WHERE title LIKE ?
               OR authors LIKE ?
               OR abstract LIKE ?
            ORDER BY id ASC
        """, (
            search_term,
            search_term,
            search_term,
        )).fetchall()

    return [decode_paper(row) for row in rows]


if __name__ == "__main__":

    initialize_database()

    print(f"ARPIS database ready: {DATABASE_PATH}")

    papers = get_all_papers()

    print(f"Stored papers: {len(papers)}/{MAX_PAPERS}")
