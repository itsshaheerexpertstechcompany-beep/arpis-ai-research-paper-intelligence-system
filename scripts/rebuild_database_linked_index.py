
import sys
import json
from pathlib import Path
from collections import Counter

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from app.database.database import get_all_papers
from app.ingestion.pdf_reader import extract_pdf
from app.intelligence.section_extractor import extract_sections
from app.retrieval.retriever import ResearchRetriever


PDF_DIRECTORIES = [
    PROJECT_ROOT / "data" / "papers",
    PROJECT_ROOT / "data" / "sample",
]

OUTPUT_DIRECTORY = (
    PROJECT_ROOT / "data" / "vector_store_step10_candidate1"
)


def find_pdf(filename: str) -> Path | None:
    """Find a PDF by its database filename."""

    if not filename:
        return None

    matches = []

    for directory in PDF_DIRECTORIES:
        if directory.exists():
            matches.extend(
                path for path in directory.glob("*.pdf")
                if path.name.lower() == filename.lower()
            )

    unique_matches = sorted(set(matches))

    if len(unique_matches) > 1:
        raise ValueError(
            f"Multiple PDFs found for database filename: {filename}"
        )

    return unique_matches[0] if unique_matches else None


def main():
    print("=" * 70)
    print("ARPIS DATABASE-LINKED INDEX BUILDER")
    print("=" * 70)

    if OUTPUT_DIRECTORY.exists() and any(OUTPUT_DIRECTORY.iterdir()):
        raise FileExistsError(
            f"Output directory already contains files: {OUTPUT_DIRECTORY}\n"
            "Choose a new candidate directory. Existing data was not changed."
        )

    papers = get_all_papers()

    if not papers:
        raise RuntimeError("No database records were found.")

    print(f"\nDatabase records: {len(papers)}")

    retriever = ResearchRetriever()

    indexed_papers = []
    skipped_papers = []
    failed_papers = []

    for paper in papers:
        paper_id = paper.get("id")
        title = paper.get("title", "Untitled")
        filename = paper.get("filename", "")
        publication_date = paper.get("published")

        print("\n" + "-" * 70)
        print(f"Paper ID: {paper_id}")
        print(f"Title: {title}")
        print(f"Filename: {filename}")

        try:
            if not filename:
                skipped_papers.append({
                    "paper_id": paper_id,
                    "reason": "Database record has no PDF filename.",
                })
                print("SKIPPED: No PDF filename.")
                continue

            pdf_path = find_pdf(filename)

            if pdf_path is None:
                skipped_papers.append({
                    "paper_id": paper_id,
                    "reason": "Matching PDF was not found.",
                })
                print("SKIPPED: Matching PDF not found.")
                continue

            pdf_data = extract_pdf(pdf_path)
            sections_data = extract_sections(pdf_data)

            chunk_count = retriever.index_paper(
                sections_data=sections_data,
                paper_id=int(paper_id),
                publication_date=publication_date,
            )

            if chunk_count <= 0:
                raise ValueError("No searchable chunks were generated.")

            indexed_papers.append({
                "paper_id": int(paper_id),
                "title": title,
                "filename": filename,
                "chunk_count": chunk_count,
            })

            print(f"Indexed chunks: {chunk_count}")
            print("Status: SUCCESS")

        except Exception as error:
            failed_papers.append({
                "paper_id": paper_id,
                "filename": filename,
                "error": str(error),
            })
            print(f"FAILED: {error}")

    if not indexed_papers:
        raise RuntimeError(
            "No papers were indexed. No new index was saved."
        )

    # Validate all chunks before saving.
    chunks = retriever.vector_store.chunks

    paper_ids = Counter(
        chunk.get("paper_id") for chunk in chunks
    )

    for paper in indexed_papers:
        expected_id = paper["paper_id"]

        if paper_ids.get(expected_id, 0) != paper["chunk_count"]:
            raise ValueError(
                f"Chunk ID validation failed for paper {expected_id}."
            )

    if any(chunk.get("paper_id") is None for chunk in chunks):
        raise ValueError("Some chunks have missing paper IDs.")

    if len(chunks) != retriever.vector_store.index.ntotal:
        raise ValueError(
            "FAISS index and chunk metadata counts do not match."
        )

    OUTPUT_DIRECTORY.mkdir(parents=True, exist_ok=True)

    retriever.save(OUTPUT_DIRECTORY)

    # Verify saved files and metadata.
    index_file = OUTPUT_DIRECTORY / "arpis.index"
    chunks_file = OUTPUT_DIRECTORY / "chunks.json"
    keyword_file = OUTPUT_DIRECTORY / "keyword_chunks.json"

    for path in (index_file, chunks_file, keyword_file):
        if not path.exists() or path.stat().st_size == 0:
            raise RuntimeError(f"Saved index file is missing or empty: {path}")

    with chunks_file.open("r", encoding="utf-8") as file:
        saved_chunks = json.load(file)

    if len(saved_chunks) != len(chunks):
        raise ValueError("Saved chunk count does not match active index.")

    if any(chunk.get("paper_id") is None for chunk in saved_chunks):
        raise ValueError("Saved metadata contains missing paper IDs.")

    print("\n" + "=" * 70)
    print("DATABASE-LINKED INDEX BUILD RESULTS")
    print("=" * 70)

    print(f"Database records: {len(papers)}")
    print(f"Successfully indexed: {len(indexed_papers)}")
    print(f"Skipped: {len(skipped_papers)}")
    print(f"Failed: {len(failed_papers)}")
    print(f"Total chunks: {len(saved_chunks)}")
    print(f"Paper ID distribution: {Counter(c['paper_id'] for c in saved_chunks)}")
    print(f"Output directory: {OUTPUT_DIRECTORY}")

    print("\nIndexed papers:")
    for paper in indexed_papers:
        print(paper)

    print("\nSkipped papers:")
    for paper in skipped_papers:
        print(paper)

    print("\nFailed papers:")
    for paper in failed_papers:
        print(paper)

    print("\nIndex files:")
    for path in (index_file, chunks_file, keyword_file):
        print(f"{path.name}: {path.stat().st_size:,} bytes")

    print("\nINDEX BUILD COMPLETED AND SAVED.")
    

if __name__ == "__main__":
    main()
