
from pathlib import Path

import app.ingestion.batch_processor as batch_processor


def prepare_batch(monkeypatch, tmp_path):
    """Prepare a controlled one-PDF batch without using the real database."""

    papers_dir = tmp_path / "papers"
    papers_dir.mkdir()

    pdf_path = papers_dir / "sample.pdf"
    pdf_path.write_bytes(b"sample PDF content")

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
        "extract_pdf",
        lambda path: {
            "full_text": "A sample research paper.",
        },
    )

    monkeypatch.setattr(
        batch_processor,
        "extract_metadata",
        lambda pdf_data: {
            "title": "Sample Research Paper",
            "arxiv_id": None,
            "filename": "sample.pdf",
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

    return papers_dir


def test_database_record_is_rolled_back_when_json_save_fails(
    monkeypatch,
    tmp_path,
):
    papers_dir = prepare_batch(monkeypatch, tmp_path)

    deleted_ids = []

    monkeypatch.setattr(
        batch_processor,
        "insert_paper",
        lambda metadata: (101, True),
    )

    monkeypatch.setattr(
        batch_processor,
        "save_metadata",
        lambda metadata: (_ for _ in ()).throw(
            OSError("Simulated JSON write failure")
        ),
    )

    monkeypatch.setattr(
        batch_processor,
        "delete_paper",
        lambda paper_id: deleted_ids.append(paper_id) or True,
    )

    result = batch_processor.process_papers(papers_dir)

    assert result["successful"] == 0
    assert result["failed"] == 1
    assert deleted_ids == [101]

    assert (
        result["failures"][0]["error"]
        == "Simulated JSON write failure"
    )


def test_existing_database_record_is_never_deleted(
    monkeypatch,
    tmp_path,
):
    papers_dir = prepare_batch(monkeypatch, tmp_path)

    deleted_ids = []
    save_calls = []

    monkeypatch.setattr(
        batch_processor,
        "insert_paper",
        lambda metadata: (55, False),
    )

    monkeypatch.setattr(
        batch_processor,
        "delete_paper",
        lambda paper_id: deleted_ids.append(paper_id) or True,
    )

    monkeypatch.setattr(
        batch_processor,
        "save_metadata",
        lambda metadata: save_calls.append(metadata),
    )

    result = batch_processor.process_papers(papers_dir)

    assert result["successful"] == 0
    assert result["failed"] == 0
    assert result["skipped_duplicates"] == 1

    assert deleted_ids == []
    assert save_calls == []
