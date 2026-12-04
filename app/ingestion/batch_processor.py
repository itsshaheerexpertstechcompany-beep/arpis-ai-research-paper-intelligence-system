
import hashlib
import time
from pathlib import Path
from typing import Any, Callable

from app.config import PAPERS_DIR, MAX_PAPERS
from app.ingestion.pdf_reader import extract_pdf
from app.ingestion.metadata_extractor import extract_metadata
from app.ingestion.metadata_store import save_metadata
from app.database.database import (
    insert_new_paper as insert_paper,
    find_paper_by_arxiv_id,
    find_paper_by_pdf_hash,
    get_paper_count,
    delete_paper,
    PaperCapacityError,
)
from app.intelligence.section_extractor import extract_sections
from app.intelligence.research_analyzer import extract_research_intelligence


class IndexingFailure(RuntimeError):
    """Raised when a new paper cannot be safely indexed."""


ProgressCallback = Callable[[dict[str, Any]], None]


def _report_progress(
    callback: ProgressCallback | None,
    *,
    stage: str,
    message: str,
    fraction: float,
    completed: int = 0,
    total: int = 0,
    filename: str | None = None,
) -> None:
    """Report progress without allowing UI errors to interrupt ingestion."""

    if callback is None:
        return

    update = {
        "stage": stage,
        "message": message,
        "fraction": max(0.0, min(float(fraction), 1.0)),
        "completed": completed,
        "total": total,
        "filename": filename,
    }

    try:
        callback(update)
    except Exception as error:
        print(f"Progress callback failed: {error}")


def _load_active_retriever():
    """Load the active retrieval system only when needed."""

    from app.retrieval.retriever import ResearchRetriever

    return ResearchRetriever.load_active()


def _publish_index_generation(retriever):
    """Publish one validated index generation."""

    from app.retrieval.index_manager import publish_generation

    return publish_generation(retriever)


def calculate_pdf_hash(file_path: str | Path) -> str:
    """Calculate a SHA-256 hash for a PDF."""

    sha256 = hashlib.sha256()

    with open(file_path, "rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            sha256.update(block)

    return sha256.hexdigest()


def _rollback_created_papers(
    created_records: list[dict[str, Any]],
) -> list[str]:
    """Remove only records and metadata created by this batch."""

    rollback_errors = []

    for record in reversed(created_records):

        saved_path = record.get("saved_path")
        database_id = record.get("database_id")

        if saved_path is not None:

            try:
                path = Path(saved_path)

                if path.exists():
                    path.unlink()

                    print(
                        f"JSON rollback successful: {path.name}"
                    )

            except Exception as error:
                rollback_errors.append(
                    f"JSON rollback failed for {saved_path}: {error}"
                )

        if database_id is not None:

            try:
                deleted = delete_paper(database_id)

                if deleted:
                    print(
                        "Database rollback successful for "
                        f"paper ID {database_id}"
                    )
                else:
                    rollback_errors.append(
                        "Database record could not be found "
                        f"during rollback: {database_id}"
                    )

            except Exception as error:
                rollback_errors.append(
                    f"Database rollback failed for "
                    f"paper ID {database_id}: {error}"
                )

    return rollback_errors


def process_papers(
    directory: str | Path = PAPERS_DIR,
    progress_callback: ProgressCallback | None = None,
) -> dict[str, Any]:
    """
    Process PDFs with duplicate detection, capacity enforcement,
    database rollback, automatic indexing, and generation publishing.

    A single new index generation is published after all successfully
    indexed papers in the batch have been processed.

    Progress updates are optional. Existing callers can continue
    using process_papers(directory) without any changes.
    """

    directory = Path(directory)

    if not directory.exists():
        raise FileNotFoundError(
            f"Paper directory not found: {directory}"
        )

    pdf_files = sorted(directory.glob("*.pdf"))
    total_files = len(pdf_files)

    _report_progress(
        progress_callback,
        stage="preparing",
        message="Preparing PDF ingestion...",
        fraction=0.0,
        completed=0,
        total=total_files,
    )

    results = []
    failures = []
    skipped_duplicates = []
    skipped_capacity = []

    # Records created during this batch.
    # They are not reported as successful until publication succeeds.
    created_records = []

    # Metadata for the final successful response.
    pending_results = []

    retriever = None
    index_failure = None

    last_arxiv_request = 0.0
    paper_count = get_paper_count()

    for index, pdf_path in enumerate(pdf_files, start=1):

        file_base = (
            (index - 1) / total_files
            if total_files
            else 0.0
        )

        print(
            f"\nProcessing {index}/{total_files}: "
            f"{pdf_path.name}"
        )

        _report_progress(
            progress_callback,
            stage="processing",
            message=(
                f"Processing PDF {index}/{total_files}: "
                f"{pdf_path.name}"
            ),
            fraction=file_base,
            completed=index - 1,
            total=total_files,
            filename=pdf_path.name,
        )

        database_id = None
        database_record_created = False
        saved_path = None

        try:
            # Step 1: Calculate PDF hash.
            pdf_sha256 = calculate_pdf_hash(pdf_path)

            # Step 2: Check identical PDF content.
            existing_hash_match = find_paper_by_pdf_hash(
                pdf_sha256
            )

            if existing_hash_match:

                skipped_duplicates.append({
                    "filename": pdf_path.name,
                    "reason": "Identical PDF content already exists",
                    "existing_paper_id": existing_hash_match["id"],
                    "existing_title": existing_hash_match["title"],
                })

                print(
                    "Skipped duplicate PDF: "
                    f"{existing_hash_match['title']}"
                )

                continue

            # Step 3: Check library capacity.
            if paper_count >= MAX_PAPERS:

                skipped_capacity.append({
                    "filename": pdf_path.name,
                    "reason": (
                        f"Paper library is full "
                        f"({paper_count}/{MAX_PAPERS})"
                    ),
                })

                print(
                    "Skipped: paper library capacity reached."
                )

                continue

            # Step 4: Extract PDF content.
            pdf_data = extract_pdf(pdf_path)

            # Step 5: Respect arXiv request spacing.
            if "arXiv:" in pdf_data["full_text"]:

                if last_arxiv_request:

                    elapsed = (
                        time.monotonic() - last_arxiv_request
                    )

                    wait_time = max(0, 3 - elapsed)

                    if wait_time:
                        time.sleep(wait_time)

            # Step 6: Extract metadata.
            metadata = extract_metadata(pdf_data)

            if metadata.get("arxiv_id"):
                last_arxiv_request = time.monotonic()

            # Step 7: Check arXiv duplicates.
            arxiv_id = metadata.get("arxiv_id")

            if arxiv_id:

                existing_arxiv_match = find_paper_by_arxiv_id(
                    arxiv_id
                )

                if existing_arxiv_match:

                    skipped_duplicates.append({
                        "filename": pdf_path.name,
                        "reason": "arXiv identifier already exists",
                        "existing_paper_id": existing_arxiv_match["id"],
                        "existing_title": existing_arxiv_match["title"],
                    })

                    print(
                        "Skipped existing arXiv paper: "
                        f"{existing_arxiv_match['title']}"
                    )

                    continue

            # Step 8: Attach PDF hash.
            metadata["pdf_sha256"] = pdf_sha256

            # Step 9: Extract sections.
            sections_data = extract_sections(pdf_data)

            # Step 10: Extract research intelligence.
            intelligence = extract_research_intelligence(
                sections_data
            )

            metadata["sections"] = sections_data["sections"]
            metadata["research_intelligence"] = intelligence

            # Step 11: Insert a new database record.
            database_id, database_record_created = insert_paper(
                metadata
            )

            if not database_record_created:

                skipped_duplicates.append({
                    "filename": pdf_path.name,
                    "reason": "Paper already exists in the database",
                    "existing_paper_id": database_id,
                })

                print(
                    "Skipped duplicate discovered during insertion."
                )

                continue

            # Step 12: Save metadata JSON.
            metadata["database_id"] = database_id

            saved_path = save_metadata(metadata)

            metadata["saved_path"] = str(saved_path)

            # Track this new record immediately so that a later
            # indexing or publication failure can roll it back.
            created_record = {
                "database_id": database_id,
                "saved_path": saved_path,
            }

            created_records.append(created_record)

            paper_count += 1

            print(f"JSON saved: {Path(saved_path).name}")
            print(f"Database record ID: {database_id}")

            # Step 13: Load the active retriever once per batch.
            if retriever is None:

                try:
                    retriever = _load_active_retriever()

                except Exception as error:
                    raise IndexingFailure(
                        f"Could not load the active index: {error}"
                    ) from error

            # Step 14: Index using the actual database ID.
            try:

                if progress_callback is None:

                    # Preserve the original call for existing callers
                    # and tests that do not request progress updates.
                    indexed_chunks = retriever.index_paper(
                        sections_data=sections_data,
                        paper_id=int(database_id),
                        publication_date=metadata.get("published"),
                    )

                else:

                    def report_embedding_progress(update):
                        embedding_fraction = float(
                            update.get("fraction", 0.0)
                        )

                        # Reserve the final 5% for publication.
                        local_fraction = (
                            0.20 + 0.75 * embedding_fraction
                        )

                        overall_fraction = (
                            file_base
                            + local_fraction / total_files
                        )

                        _report_progress(
                            progress_callback,
                            stage="embedding",
                            message=(
                                f"PDF {index}/{total_files}: "
                                f"{update.get('message', 'Generating embeddings')}"
                            ),
                            fraction=overall_fraction,
                            completed=int(
                                update.get("completed", 0)
                            ),
                            total=int(
                                update.get("total", 0)
                            ),
                            filename=pdf_path.name,
                        )

                    indexed_chunks = retriever.index_paper(
                        sections_data=sections_data,
                        paper_id=int(database_id),
                        publication_date=metadata.get("published"),
                        progress_callback=report_embedding_progress,
                    )

            except Exception as error:
                raise IndexingFailure(
                    f"Indexing failed for paper ID "
                    f"{database_id}: {error}"
                ) from error

            if indexed_chunks <= 0:
                raise IndexingFailure(
                    f"Paper ID {database_id} produced no searchable chunks."
                )

            # Keep the result pending until the generation
            # is successfully published.
            pending_results.append(metadata)

            _report_progress(
                progress_callback,
                stage="indexed",
                message=(
                    f"Indexed PDF {index}/{total_files}: "
                    f"{pdf_path.name}"
                ),
                fraction=(
                    file_base + 0.95 / total_files
                    if total_files
                    else 1.0
                ),
                completed=index,
                total=total_files,
                filename=pdf_path.name,
            )

            print(
                f"Indexed paper ID {database_id}: "
                f"{indexed_chunks} chunks"
            )

            print(
                f"Sections identified: "
                f"{sections_data['section_count']}"
            )

            print(
                f"Library capacity: {paper_count}/{MAX_PAPERS}"
            )

        except PaperCapacityError as error:

            skipped_capacity.append({
                "filename": pdf_path.name,
                "reason": str(error),
            })

            paper_count = get_paper_count()

            print(
                f"Capacity reached while processing "
                f"{pdf_path.name}: {error}"
            )

        except IndexingFailure as error:

            index_failure = {
                "filename": pdf_path.name,
                "error": str(error),
            }

            print(
                f"Batch indexing aborted: {error}"
            )

            # Do not continue using a potentially mutated
            # in-memory retriever after an indexing failure.
            break

        except Exception as error:

            rollback_errors = []

            # Remove JSON created during this attempt.
            if saved_path is not None:

                try:
                    path = Path(saved_path)

                    if path.exists():
                        path.unlink()

                        print(
                            "JSON rollback successful: "
                            f"{path.name}"
                        )

                except Exception as cleanup_error:

                    rollback_errors.append(
                        f"JSON rollback failed: {cleanup_error}"
                    )

            # Delete only a record confirmed as newly inserted.
            if database_record_created and database_id is not None:

                try:
                    deleted = delete_paper(database_id)

                    if deleted:
                        paper_count = max(0, paper_count - 1)

                        print(
                            "Database rollback successful for "
                            f"paper ID {database_id}"
                        )

                    else:
                        rollback_errors.append(
                            "New database record could not be found "
                            f"for rollback: {database_id}"
                        )

                except Exception as cleanup_error:

                    rollback_errors.append(
                        f"Database rollback failed: {cleanup_error}"
                    )

            failure_details = {
                "filename": pdf_path.name,
                "error": str(error),
            }

            if rollback_errors:
                failure_details["rollback_errors"] = rollback_errors

            failures.append(failure_details)

            print(f"Failed: {pdf_path.name} - {error}")

            for rollback_error in rollback_errors:
                print(rollback_error)

    # Step 15: Finalize progress before publication or rollback.
    _report_progress(
        progress_callback,
        stage="finalizing",
        message="Finalizing ingestion and validating index...",
        fraction=0.98,
        completed=total_files,
        total=total_files,
    )

    # Step 16: Abort and roll back all newly created records
    # if any indexing operation failed.
    if index_failure is not None:

        rollback_errors = _rollback_created_papers(
            created_records
        )

        paper_count = get_paper_count()

        if rollback_errors:
            index_failure["rollback_errors"] = rollback_errors

        failures.append(index_failure)

        print(
            "Batch indexing failed. "
            "No new index generation was activated."
        )

    # Step 17: Publish exactly one generation if new papers
    # were successfully indexed and no indexing failure occurred.
    elif retriever is not None and created_records:

        try:
            _publish_index_generation(retriever)

            results.extend(pending_results)

            print(
                "Batch index generation published successfully."
            )

        except Exception as error:

            rollback_errors = _rollback_created_papers(
                created_records
            )

            paper_count = get_paper_count()

            failure_details = {
                "filename": "<batch publication>",
                "error": (
                    "Index generation publication failed: "
                    f"{error}"
                ),
            }

            if rollback_errors:
                failure_details["rollback_errors"] = rollback_errors

            failures.append(failure_details)

            print(
                "Publication failed. "
                "No new index generation was activated."
            )

    _report_progress(
        progress_callback,
        stage="complete",
        message="PDF ingestion complete.",
        fraction=1.0,
        completed=total_files,
        total=total_files,
    )

    return {
        "total_files": len(pdf_files),
        "successful": len(results),
        "skipped_duplicates": len(skipped_duplicates),
        "skipped_capacity": len(skipped_capacity),
        "failed": len(failures),
        "results": results,
        "duplicates": skipped_duplicates,
        "capacity_skips": skipped_capacity,
        "failures": failures,
    }
