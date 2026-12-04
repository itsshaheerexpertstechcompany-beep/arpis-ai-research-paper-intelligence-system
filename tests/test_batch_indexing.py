
from pathlib import Path

import app.ingestion.batch_processor as batch_processor


def prepare_batch(monkeypatch, tmp_path, filenames):
    """Prepare isolated PDF files and mock ingestion dependencies."""

    for filename in filenames:
        (tmp_path / filename).write_bytes(
            f"Unique PDF content for {filename}".encode()
        )

    inserted_ids = []
    deleted_ids = []

    def fake_insert_paper(metadata):
        database_id = 100 + len(inserted_ids) + 1
        inserted_ids.append(database_id)
        return database_id, True

    monkeypatch.setattr(
        batch_processor,
        "find_paper_by_pdf_hash",
        lambda pdf_hash: None,
    )

    monkeypatch.setattr(
        batch_processor,
        "find_paper_by_arxiv_id",
        lambda arxiv_id: None,
    )

    monkeypatch.setattr(
        batch_processor,
        "get_paper_count",
        lambda: 0,
    )

    monkeypatch.setattr(
        batch_processor,
        "insert_paper",
        fake_insert_paper,
    )

    monkeypatch.setattr(
        batch_processor,
        "delete_paper",
        lambda database_id: (
            deleted_ids.append(database_id) or True
        ),
    )

    monkeypatch.setattr(
        batch_processor,
        "extract_pdf",
        lambda path: {
            "full_text": "Test research paper content",
            "source_filename": Path(path).name,
        },
    )

    monkeypatch.setattr(
        batch_processor,
        "extract_metadata",
        lambda pdf_data: {
            "arxiv_id": None,
            "title": f"Test Paper: {pdf_data['source_filename']}",
            "authors": ["Test Author"],
            "abstract": "Test abstract",
            "categories": [],
            "filename": pdf_data["source_filename"],
            "total_pages": 5,
            "metadata_source": "PDF",
        },
    )

    monkeypatch.setattr(
        batch_processor,
        "extract_sections",
        lambda pdf_data: {
            "sections": {
                "Introduction": {
                    "text": "This is test research content."
                }
            },
            "section_count": 1,
        },
    )

    monkeypatch.setattr(
        batch_processor,
        "extract_research_intelligence",
        lambda sections: {},
    )

    monkeypatch.setattr(
        batch_processor,
        "save_metadata",
        lambda metadata: (
            tmp_path / f"{metadata['filename']}.json"
        ),
    )

    monkeypatch.setattr(
        batch_processor,
        "MAX_PAPERS",
        500,
    )

    return inserted_ids, deleted_ids


def test_new_papers_are_automatically_indexed_and_published_once(
    monkeypatch,
    tmp_path,
):
    """All new papers should be indexed and published in one generation."""

    inserted_ids, deleted_ids = prepare_batch(
        monkeypatch,
        tmp_path,
        ["paper_one.pdf", "paper_two.pdf"],
    )

    class FakeRetriever:
        def __init__(self):
            self.indexed_papers = []

        def index_paper(
            self,
            sections_data,
            paper_id=None,
            publication_date=None,
        ):
            self.indexed_papers.append({
                "paper_id": paper_id,
                "publication_date": publication_date,
            })
            return 4

    fake_retriever = FakeRetriever()
    loaded_retrievers = []
    published_retrievers = []

    def fake_load_retriever():
        loaded_retrievers.append(True)
        return fake_retriever

    def fake_publish_generation(retriever):
        published_retrievers.append(retriever)
        return tmp_path / "generation_000003"

    monkeypatch.setattr(
        batch_processor,
        "_load_active_retriever",
        fake_load_retriever,
    )

    monkeypatch.setattr(
        batch_processor,
        "_publish_index_generation",
        fake_publish_generation,
    )

    result = batch_processor.process_papers(tmp_path)

    assert result["successful"] == 2
    assert result["failed"] == 0
    assert result["skipped_duplicates"] == 0

    assert len(inserted_ids) == 2
    assert len(fake_retriever.indexed_papers) == 2

    assert [
        item["paper_id"]
        for item in fake_retriever.indexed_papers
    ] == inserted_ids

    assert len(loaded_retrievers) == 1
    assert len(published_retrievers) == 1
    assert published_retrievers[0] is fake_retriever

    assert deleted_ids == []


def test_indexing_failure_rolls_back_new_database_record(
    monkeypatch,
    tmp_path,
):
    """An indexing failure must roll back the new database record."""

    inserted_ids, deleted_ids = prepare_batch(
        monkeypatch,
        tmp_path,
        ["index_failure.pdf"],
    )

    class FakeRetriever:
        def index_paper(
            self,
            sections_data,
            paper_id=None,
            publication_date=None,
        ):
            raise RuntimeError("Simulated indexing failure")

    fake_retriever = FakeRetriever()
    published_generations = []

    monkeypatch.setattr(
        batch_processor,
        "_load_active_retriever",
        lambda: fake_retriever,
    )

    monkeypatch.setattr(
        batch_processor,
        "_publish_index_generation",
        lambda retriever: published_generations.append(retriever),
    )

    result = batch_processor.process_papers(tmp_path)

    assert result["successful"] == 0
    assert result["failed"] == 1

    assert inserted_ids == [101]
    assert deleted_ids == [101]

    assert published_generations == []

    assert "Indexing failed" in result["failures"][0]["error"]


def test_publication_failure_rolls_back_all_new_records(
    monkeypatch,
    tmp_path,
):
    """A failed generation publication must roll back every new record."""

    inserted_ids, deleted_ids = prepare_batch(
        monkeypatch,
        tmp_path,
        ["paper_one.pdf", "paper_two.pdf"],
    )

    class FakeRetriever:
        def index_paper(
            self,
            sections_data,
            paper_id=None,
            publication_date=None,
        ):
            return 4

    fake_retriever = FakeRetriever()

    monkeypatch.setattr(
        batch_processor,
        "_load_active_retriever",
        lambda: fake_retriever,
    )

    def fail_publication(retriever):
        raise RuntimeError("Simulated generation publication failure")

    monkeypatch.setattr(
        batch_processor,
        "_publish_index_generation",
        fail_publication,
    )

    result = batch_processor.process_papers(tmp_path)

    assert result["successful"] == 0
    assert result["failed"] == 1

    assert inserted_ids == [101, 102]

    # Rollback should happen in reverse insertion order.
    assert deleted_ids == [102, 101]

    assert "publication failed" in (
        result["failures"][0]["error"].lower()
    )


def test_duplicate_paper_does_not_load_or_publish_index(
    monkeypatch,
    tmp_path,
):
    """A duplicate PDF must not trigger indexing or publication."""

    (tmp_path / "duplicate.pdf").write_bytes(
        b"Already registered PDF content"
    )

    monkeypatch.setattr(
        batch_processor,
        "find_paper_by_pdf_hash",
        lambda pdf_hash: {
            "id": 2,
            "title": "Existing Paper",
        },
    )

    monkeypatch.setattr(
        batch_processor,
        "get_paper_count",
        lambda: 1,
    )

    def unexpected_index_load():
        raise AssertionError(
            "Retriever should not load for duplicate papers"
        )

    def unexpected_publish(retriever):
        raise AssertionError(
            "Index should not publish for duplicate papers"
        )

    monkeypatch.setattr(
        batch_processor,
        "_load_active_retriever",
        unexpected_index_load,
    )

    monkeypatch.setattr(
        batch_processor,
        "_publish_index_generation",
        unexpected_publish,
    )

    result = batch_processor.process_papers(tmp_path)

    assert result["successful"] == 0
    assert result["skipped_duplicates"] == 1
    assert result["failed"] == 0
