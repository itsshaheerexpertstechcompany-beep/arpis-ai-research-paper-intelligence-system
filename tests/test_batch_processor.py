
import hashlib

import app.database.database as database
import app.ingestion.batch_processor as batch_processor


def setup_test_database(monkeypatch, tmp_path):
    """Use an isolated SQLite database for each test."""

    test_database = tmp_path / "test_arpis.db"

    monkeypatch.setattr(
        database,
        "DATABASE_PATH",
        test_database,
    )

    database.initialize_database()

    return test_database


def set_test_capacity(monkeypatch, capacity):
    """Set a small capacity for integration tests."""

    monkeypatch.setattr(database, "MAX_PAPERS", capacity)
    monkeypatch.setattr(batch_processor, "MAX_PAPERS", capacity)


def test_calculate_pdf_hash(tmp_path):
    """Verify SHA-256 calculation."""

    pdf = tmp_path / "sample.pdf"
    content = b"ARPIS PDF hash test content"

    pdf.write_bytes(content)

    expected_hash = hashlib.sha256(content).hexdigest()
    actual_hash = batch_processor.calculate_pdf_hash(pdf)

    assert actual_hash == expected_hash


def test_identical_pdf_is_skipped(monkeypatch, tmp_path):
    """A PDF with an existing hash must be skipped."""

    setup_test_database(monkeypatch, tmp_path)

    pdf = tmp_path / "renamed_paper.pdf"
    pdf.write_bytes(b"same PDF content")

    pdf_hash = batch_processor.calculate_pdf_hash(pdf)

    database.insert_paper({
        "arxiv_id": "existing-hash-paper",
        "title": "Existing Paper",
        "filename": "original.pdf",
        "pdf_sha256": pdf_hash,
    })

    result = batch_processor.process_papers(tmp_path)

    assert result["successful"] == 0
    assert result["skipped_duplicates"] == 1
    assert result["failed"] == 0
    assert result["duplicates"][0]["reason"] == (
        "Identical PDF content already exists"
    )
    assert len(database.get_all_papers()) == 1


def test_existing_arxiv_id_is_skipped(monkeypatch, tmp_path):
    """An existing arXiv ID must be skipped even with a different hash."""

    setup_test_database(monkeypatch, tmp_path)

    pdf = tmp_path / "different_bytes.pdf"
    pdf.write_bytes(b"different PDF content")

    database.insert_paper({
        "arxiv_id": "1706.03762",
        "title": "Attention Is All You Need",
        "filename": "original.pdf",
        "pdf_sha256": "existing-hash",
    })

    monkeypatch.setattr(
        batch_processor,
        "extract_pdf",
        lambda path: {"full_text": "arXiv: 1706.03762"},
    )

    monkeypatch.setattr(
        batch_processor,
        "extract_metadata",
        lambda pdf_data: {
            "arxiv_id": "1706.03762",
            "title": "Attention Is All You Need",
        },
    )

    result = batch_processor.process_papers(tmp_path)

    assert result["successful"] == 0
    assert result["skipped_duplicates"] == 1
    assert result["failed"] == 0
    assert result["duplicates"][0]["reason"] == (
        "arXiv identifier already exists"
    )
    assert len(database.get_all_papers()) == 1


def test_new_paper_is_inserted_and_then_skipped(monkeypatch, tmp_path):
    """A new paper should be inserted once and skipped on the next run."""

    setup_test_database(monkeypatch, tmp_path)

    pdf = tmp_path / "new_research_paper.pdf"
    pdf.write_bytes(b"new unique research paper content")

    monkeypatch.setattr(
        batch_processor,
        "extract_pdf",
        lambda path: {"full_text": "New research paper content"},
    )

    monkeypatch.setattr(
        batch_processor,
        "extract_metadata",
        lambda pdf_data: {
            "arxiv_id": None,
            "title": "A New Research Paper",
            "authors": ["Test Author"],
            "abstract": "A test abstract",
            "categories": [],
            "filename": "new_research_paper.pdf",
            "total_pages": 5,
            "metadata_source": "PDF",
        },
    )

    monkeypatch.setattr(
        batch_processor,
        "extract_sections",
        lambda pdf_data: {
            "sections": {},
            "section_count": 0,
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
        lambda metadata: tmp_path / "test_metadata.json",
    )

    class FakeRetriever:
        def index_paper(
            self,
            sections_data,
            paper_id=None,
            publication_date=None,
        ):
            assert paper_id is not None
            return 3

    monkeypatch.setattr(
        batch_processor,
        "_load_active_retriever",
        lambda: FakeRetriever(),
    )

    monkeypatch.setattr(
        batch_processor,
        "_publish_index_generation",
        lambda retriever: tmp_path / "fake_generation",
    )

    first_result = batch_processor.process_papers(tmp_path)

    assert first_result["successful"] == 1
    assert first_result["skipped_duplicates"] == 0
    assert first_result["failed"] == 0

    stored_papers = database.get_all_papers()

    assert len(stored_papers) == 1
    assert stored_papers[0]["title"] == "A New Research Paper"
    assert stored_papers[0]["pdf_sha256"] == (
        batch_processor.calculate_pdf_hash(pdf)
    )

    second_result = batch_processor.process_papers(tmp_path)

    assert second_result["successful"] == 0
    assert second_result["skipped_duplicates"] == 1
    assert second_result["failed"] == 0

    assert len(database.get_all_papers()) == 1


def test_full_library_skips_new_papers(monkeypatch, tmp_path):
    """A full library must skip new PDFs without extracting them."""

    setup_test_database(monkeypatch, tmp_path)
    set_test_capacity(monkeypatch, 1)

    database.insert_paper({
        "arxiv_id": "already-stored",
        "title": "Stored Paper",
        "filename": "stored.pdf",
    })

    pdf = tmp_path / "new_paper.pdf"
    pdf.write_bytes(b"new paper content")

    def extraction_should_not_run(path):
        raise AssertionError("PDF extraction should not run at full capacity")

    monkeypatch.setattr(
        batch_processor,
        "extract_pdf",
        extraction_should_not_run,
    )

    result = batch_processor.process_papers(tmp_path)

    assert result["successful"] == 0
    assert result["skipped_capacity"] == 1
    assert result["failed"] == 0
    assert database.get_paper_count() == 1


def test_duplicate_pdf_is_skipped_when_library_is_full(
    monkeypatch,
    tmp_path,
):
    """Identical PDFs must still be detected when capacity is full."""

    setup_test_database(monkeypatch, tmp_path)
    set_test_capacity(monkeypatch, 1)

    pdf = tmp_path / "duplicate.pdf"
    pdf.write_bytes(b"same PDF content")

    pdf_hash = batch_processor.calculate_pdf_hash(pdf)

    database.insert_paper({
        "arxiv_id": "stored-duplicate",
        "title": "Already Stored Paper",
        "filename": "original.pdf",
        "pdf_sha256": pdf_hash,
    })

    result = batch_processor.process_papers(tmp_path)

    assert result["successful"] == 0
    assert result["skipped_duplicates"] == 1
    assert result["skipped_capacity"] == 0
    assert result["failed"] == 0
    assert database.get_paper_count() == 1


def test_capacity_error_during_insert_is_not_a_failure(
    monkeypatch,
    tmp_path,
):
    """A capacity race during insertion must be handled safely."""

    setup_test_database(monkeypatch, tmp_path)
    set_test_capacity(monkeypatch, 1)

    pdf = tmp_path / "race_condition_paper.pdf"
    pdf.write_bytes(b"unique paper content")

    monkeypatch.setattr(
        batch_processor,
        "extract_pdf",
        lambda path: {"full_text": "Test research paper"},
    )

    monkeypatch.setattr(
        batch_processor,
        "extract_metadata",
        lambda pdf_data: {
            "arxiv_id": None,
            "title": "Capacity Race Test",
            "authors": ["Test Author"],
            "abstract": "Test abstract",
            "categories": [],
            "filename": "race_condition_paper.pdf",
            "total_pages": 3,
            "metadata_source": "PDF",
        },
    )

    monkeypatch.setattr(
        batch_processor,
        "extract_sections",
        lambda pdf_data: {
            "sections": {},
            "section_count": 0,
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
        lambda metadata: tmp_path / "test_metadata.json",
    )

    def simulate_capacity_race(metadata):
        raise database.PaperCapacityError(
            "Paper library capacity reached."
        )

    monkeypatch.setattr(
        batch_processor,
        "insert_paper",
        simulate_capacity_race,
    )

    result = batch_processor.process_papers(tmp_path)

    assert result["successful"] == 0
    assert result["skipped_capacity"] == 1
    assert result["failed"] == 0
    assert database.get_paper_count() == 0
