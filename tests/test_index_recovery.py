
import json
from pathlib import Path
from types import SimpleNamespace

import faiss
import numpy as np
import pytest

from app.retrieval.retriever import ResearchRetriever


def make_valid_generation(
    root: Path,
    generation_name: str,
) -> Path:
    """Create a small, structurally valid FAISS generation."""

    generation_dir = root / "generations" / generation_name
    generation_dir.mkdir(parents=True, exist_ok=True)

    chunk = {
        "paper_id": 1,
        "chunk_id": 1,
        "filename": "test_paper.pdf",
        "publication_year": 2024,
        "section": "Introduction",
        "section_type": "introduction",
        "start_page": 1,
        "end_page": 1,
        "text": "Artificial intelligence research.",
    }

    chunks = [chunk]

    index = faiss.IndexFlatIP(384)
    embedding = np.zeros((1, 384), dtype=np.float32)
    embedding[0][0] = 1.0
    index.add(embedding)

    faiss.write_index(
        index,
        str(generation_dir / "arpis.index"),
    )

    (generation_dir / "chunks.json").write_text(
        json.dumps(chunks),
        encoding="utf-8",
    )

    (generation_dir / "keyword_chunks.json").write_text(
        json.dumps(chunks),
        encoding="utf-8",
    )

    return generation_dir


def install_fake_loader(monkeypatch):
    """Avoid loading the real sentence-transformer model."""

    loaded_generations = []

    def fake_load(
        cls,
        directory,
        model_name="sentence-transformers/all-MiniLM-L6-v2",
    ):
        directory = Path(directory)
        loaded_generations.append(directory.name)

        return SimpleNamespace(
            vector_store=SimpleNamespace(
                index=SimpleNamespace(ntotal=1)
            )
        )

    monkeypatch.setattr(
        ResearchRetriever,
        "load",
        classmethod(fake_load),
    )

    return loaded_generations


def test_load_active_uses_valid_current_even_if_newer_generation_exists(
    tmp_path,
    monkeypatch,
):
    root = tmp_path / "vector_store"

    make_valid_generation(root, "generation_000001")
    make_valid_generation(root, "generation_000002")

    (root / "CURRENT").write_text(
        "generation_000001",
        encoding="ascii",
    )

    loaded = install_fake_loader(monkeypatch)

    retriever = ResearchRetriever.load_active(root=root)

    assert retriever.vector_store.index.ntotal == 1
    assert loaded == ["generation_000001"]

    assert (
        (root / "CURRENT").read_text(encoding="ascii").strip()
        == "generation_000001"
    )


def test_load_active_recovers_when_current_is_missing(
    tmp_path,
    monkeypatch,
):
    root = tmp_path / "vector_store"

    make_valid_generation(root, "generation_000001")
    make_valid_generation(root, "generation_000002")

    loaded = install_fake_loader(monkeypatch)

    retriever = ResearchRetriever.load_active(root=root)

    assert retriever.vector_store.index.ntotal == 1
    assert loaded == ["generation_000002"]

    assert (
        (root / "CURRENT").read_text(encoding="ascii").strip()
        == "generation_000002"
    )


def test_load_active_recovers_when_current_is_malformed(
    tmp_path,
    monkeypatch,
):
    root = tmp_path / "vector_store"

    make_valid_generation(root, "generation_000001")
    make_valid_generation(root, "generation_000002")

    (root / "CURRENT").write_text(
        "invalid_generation_name",
        encoding="ascii",
    )

    loaded = install_fake_loader(monkeypatch)

    retriever = ResearchRetriever.load_active(root=root)

    assert retriever.vector_store.index.ntotal == 1
    assert loaded == ["generation_000002"]

    assert (
        (root / "CURRENT").read_text(encoding="ascii").strip()
        == "generation_000002"
    )


def test_load_active_falls_back_when_active_generation_is_corrupted(
    tmp_path,
    monkeypatch,
):
    root = tmp_path / "vector_store"

    make_valid_generation(root, "generation_000001")
    active_dir = make_valid_generation(
        root,
        "generation_000002",
    )

    # Corrupt the active generation's keyword metadata.
    (active_dir / "keyword_chunks.json").write_text(
        json.dumps([
            {
                "paper_id": 1,
                "chunk_id": 1,
                "text": "Different content",
            }
        ]),
        encoding="utf-8",
    )

    (root / "CURRENT").write_text(
        "generation_000002",
        encoding="ascii",
    )

    loaded = install_fake_loader(monkeypatch)

    retriever = ResearchRetriever.load_active(root=root)

    assert retriever.vector_store.index.ntotal == 1
    assert loaded == ["generation_000001"]

    assert (
        (root / "CURRENT").read_text(encoding="ascii").strip()
        == "generation_000001"
    )


def test_load_active_raises_when_no_valid_generation_exists(
    tmp_path,
    monkeypatch,
):
    root = tmp_path / "vector_store"

    broken_dir = root / "generations" / "generation_000001"
    broken_dir.mkdir(parents=True)

    loaded = install_fake_loader(monkeypatch)

    with pytest.raises(
        RuntimeError,
        match="could not load any valid index generation",
    ):
        ResearchRetriever.load_active(root=root)

    # Invalid generations must be rejected before loading.
    assert loaded == []
