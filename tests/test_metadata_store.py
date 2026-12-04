
import json

from app.ingestion.metadata_store import save_metadata


def test_different_papers_with_same_filename_do_not_overwrite(tmp_path):
    first_metadata = {
        "filename": "research_paper.pdf",
        "pdf_sha256": "a" * 64,
        "title": "First Research Paper",
    }

    second_metadata = {
        "filename": "research_paper.pdf",
        "pdf_sha256": "b" * 64,
        "title": "Second Research Paper",
    }

    first_path = save_metadata(first_metadata, tmp_path)
    second_path = save_metadata(second_metadata, tmp_path)

    assert first_path != second_path
    assert first_path.exists()
    assert second_path.exists()

    with first_path.open("r", encoding="utf-8") as file:
        first_saved = json.load(file)

    with second_path.open("r", encoding="utf-8") as file:
        second_saved = json.load(file)

    assert first_saved["title"] == "First Research Paper"
    assert second_saved["title"] == "Second Research Paper"


def test_saving_same_paper_updates_existing_metadata(tmp_path):
    original_metadata = {
        "filename": "research_paper.pdf",
        "pdf_sha256": "c" * 64,
        "title": "Original Title",
    }

    updated_metadata = {
        "filename": "research_paper.pdf",
        "pdf_sha256": "c" * 64,
        "title": "Updated Title",
    }

    original_path = save_metadata(original_metadata, tmp_path)
    updated_path = save_metadata(updated_metadata, tmp_path)

    assert original_path == updated_path

    with updated_path.open("r", encoding="utf-8") as file:
        saved_metadata = json.load(file)

    assert saved_metadata["title"] == "Updated Title"


def test_papers_without_hash_do_not_overwrite(tmp_path):
    first_metadata = {
        "filename": "paper.pdf",
        "title": "First Paper",
    }

    second_metadata = {
        "filename": "paper.pdf",
        "title": "Second Paper",
    }

    first_path = save_metadata(first_metadata, tmp_path)
    second_path = save_metadata(second_metadata, tmp_path)

    assert first_path != second_path

    with first_path.open("r", encoding="utf-8") as file:
        first_saved = json.load(file)

    with second_path.open("r", encoding="utf-8") as file:
        second_saved = json.load(file)

    assert first_saved["title"] == "First Paper"
    assert second_saved["title"] == "Second Paper"


def test_unicode_metadata_is_preserved(tmp_path):
    metadata = {
        "filename": "paper.pdf",
        "pdf_sha256": "d" * 64,
        "title": "تحقیق اور مصنوعی ذہانت",
    }

    output_path = save_metadata(metadata, tmp_path)

    raw_content = output_path.read_text(encoding="utf-8")

    with output_path.open("r", encoding="utf-8") as file:
        saved_metadata = json.load(file)

    assert "تحقیق اور مصنوعی ذہانت" in raw_content
    assert saved_metadata["title"] == metadata["title"]
