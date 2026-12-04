
import pytest

import app.database.database as database


def setup_test_database(monkeypatch, tmp_path):
    """Create an isolated database with a configurable capacity."""

    test_database = tmp_path / "test_arpis.db"

    monkeypatch.setattr(
        database,
        "DATABASE_PATH",
        test_database,
    )

    monkeypatch.setattr(
        database,
        "MAX_PAPERS",
        500,
    )

    database.initialize_database()

    return test_database


def make_paper(index):
    return {
        "arxiv_id": None,
        "title": f"Research Paper {index}",
        "authors": ["Test Author"],
        "abstract": "Test abstract",
        "categories": [],
        "filename": f"paper_{index}.pdf",
        "total_pages": 5,
        "metadata_source": "PDF",
    }


def test_accepts_500th_paper(monkeypatch, tmp_path):
    setup_test_database(monkeypatch, tmp_path)

    for index in range(499):
        database.insert_paper(make_paper(index))

    assert len(database.get_all_papers()) == 499

    database.insert_paper(make_paper(499))

    assert len(database.get_all_papers()) == 500


def test_rejects_501st_paper(monkeypatch, tmp_path):
    setup_test_database(monkeypatch, tmp_path)

    for index in range(500):
        database.insert_paper(make_paper(index))

    assert len(database.get_all_papers()) == 500

    with pytest.raises(database.PaperCapacityError):
        database.insert_paper(make_paper(500))

    assert len(database.get_all_papers()) == 500


def test_existing_arxiv_paper_can_update_at_capacity(
    monkeypatch,
    tmp_path,
):
    setup_test_database(monkeypatch, tmp_path)

    database.insert_paper({
        **make_paper(0),
        "arxiv_id": "1706.03762",
    })

    for index in range(1, 500):
        database.insert_paper(make_paper(index))

    assert len(database.get_all_papers()) == 500

    updated_id = database.insert_paper({
        "arxiv_id": "1706.03762",
        "title": "Updated Research Paper",
        "authors": ["Updated Author"],
    })

    papers = database.get_all_papers()

    assert updated_id == 1
    assert len(papers) == 500
    assert papers[0]["title"] == "Updated Research Paper"


def test_capacity_error_does_not_corrupt_database(
    monkeypatch,
    tmp_path,
):
    setup_test_database(monkeypatch, tmp_path)

    for index in range(500):
        database.insert_paper(make_paper(index))

    with pytest.raises(database.PaperCapacityError):
        database.insert_paper(make_paper(501))

    papers = database.get_all_papers()

    assert len(papers) == 500
    assert papers[-1]["title"] == "Research Paper 499"
