
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from app.ingestion.pdf_reader import extract_pdf
from app.intelligence.section_extractor import extract_sections
from app.retrieval.retriever import ResearchRetriever


PDF_DIRECTORIES = [
    PROJECT_ROOT / "data" / "papers",
    PROJECT_ROOT / "data" / "sample",
]

OUTPUT_DIRECTORY = (
    PROJECT_ROOT / "data" / "vector_store_step6_candidate2"
)


def main():
    pdf_files = []

    for directory in PDF_DIRECTORIES:
        if directory.exists():
            pdf_files.extend(directory.glob("*.pdf"))

    # Avoid processing the same file path twice.
    pdf_files = sorted(set(pdf_files))

    if not pdf_files:
        print("ERROR: No PDF files found.")
        return

    print(f"Found {len(pdf_files)} PDF file(s).")

    retriever = ResearchRetriever()

    successful = 0
    failed = []

    for number, pdf_path in enumerate(pdf_files, start=1):
        print("\n" + "=" * 70)
        print(f"Processing {number}/{len(pdf_files)}: {pdf_path.name}")
        print("=" * 70)

        try:
            pdf_data = extract_pdf(pdf_path)
            sections_data = extract_sections(pdf_data)

            page_count = sum(
                len(section.get("page_texts", []))
                for section in sections_data["sections"].values()
            )

            chunk_count = retriever.index_paper(sections_data)

            if chunk_count == 0:
                raise ValueError(
                    "No searchable chunks were generated."
                )

            successful += 1

            print(f"Sections: {sections_data['section_count']}")
            print(f"Page entries: {page_count}")
            print(f"Chunks indexed: {chunk_count}")

        except Exception as error:
            failed.append({
                "filename": pdf_path.name,
                "error": str(error),
            })

            print(f"FAILED: {error}")

    if successful == 0:
        print("\nNo PDFs were indexed successfully.")
        return

    OUTPUT_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True,
    )

    retriever.save(OUTPUT_DIRECTORY)

    print("\n" + "=" * 70)
    print("PAGE-AWARE INDEX REBUILD COMPLETED")
    print("=" * 70)
    print(f"PDFs found: {len(pdf_files)}")
    print(f"Successfully indexed: {successful}")
    print(f"Failed: {len(failed)}")
    print(f"Output: {OUTPUT_DIRECTORY}")

    for item in failed:
        print(f"\nFailed file: {item['filename']}")
        print(f"Reason: {item['error']}")

    print("\nNew index files:")

    for filename in [
        "arpis.index",
        "chunks.json",
        "keyword_chunks.json",
    ]:
        path = OUTPUT_DIRECTORY / filename
        print(f"{filename}: {'Created' if path.exists() else 'MISSING'}")


if __name__ == "__main__":
    main()
