
import numpy as np
import pytest

from app.retrieval.retriever import ResearchRetriever
from app.retrieval.vector_store import VectorStore


def make_embedded_chunk(
    paper_id: int,
    chunk_id: int,
    text: str,
    embedding: list[float] | None = None,
) -> dict:
    """Create a test chunk with a valid embedding."""

    if embedding is None:
        embedding = [1.0] + [0.0] * 383

    return {
        "paper_id": paper_id,
        "chunk_id": chunk_id,
        "filename": f"paper_{paper_id}.pdf",
        "publication_year": 2024,
        "section": "Introduction",
        "section_type": "introduction",
        "start_page": 1,
        "end_page": 1,
        "text": text,
        "embedding": embedding,
    }


def test_replace_paper_removes_old_chunks():
    store = VectorStore()

    store.add_chunks([
        make_embedded_chunk(1, 1, "Old paper content"),
    ])

    store.replace_paper(
        paper_id=1,
        embedded_chunks=[
            make_embedded_chunk(1, 1, "Updated paper content"),
        ],
    )

    assert store.index.ntotal == 1
    assert len(store.chunks) == 1
    assert store.chunks[0]["text"] == "Updated paper content"


def test_replace_paper_preserves_other_papers():
    store = VectorStore()

    store.add_chunks([
        make_embedded_chunk(1, 1, "Paper one"),
        make_embedded_chunk(
            2,
            1,
            "Paper two",
            embedding=[0.0, 1.0] + [0.0] * 382,
        ),
    ])

    store.replace_paper(
        paper_id=1,
        embedded_chunks=[
            make_embedded_chunk(1, 1, "Updated paper one"),
        ],
    )

    assert store.index.ntotal == 2
    assert len(store.chunks) == 2

    paper_ids = [chunk["paper_id"] for chunk in store.chunks]

    assert paper_ids.count(1) == 1
    assert paper_ids.count(2) == 1

    assert any(
        chunk["text"] == "Updated paper one"
        for chunk in store.chunks
    )

    assert any(
        chunk["text"] == "Paper two"
        for chunk in store.chunks
    )


def test_replace_paper_rejects_empty_chunks():
    store = VectorStore()

    with pytest.raises(ValueError):
        store.replace_paper(1, [])


def test_replace_paper_rejects_invalid_embedding():
    store = VectorStore()

    invalid_chunk = make_embedded_chunk(
        1,
        1,
        "Invalid embedding",
        embedding=[1.0, 0.0],
    )

    with pytest.raises(ValueError):
        store.replace_paper(1, [invalid_chunk])

    assert store.index.ntotal == 0
    assert store.chunks == []


def test_replace_paper_preserves_vector_metadata_alignment():
    store = VectorStore()

    store.add_chunks([
        make_embedded_chunk(1, 1, "Paper one"),
        make_embedded_chunk(
            2,
            1,
            "Paper two",
            embedding=[0.0, 1.0] + [0.0] * 382,
        ),
        make_embedded_chunk(
            3,
            1,
            "Paper three",
            embedding=[0.0, 0.0, 1.0] + [0.0] * 381,
        ),
    ])

    store.replace_paper(
        paper_id=2,
        embedded_chunks=[
            make_embedded_chunk(
                2,
                1,
                "Updated paper two",
                embedding=[0.0, 1.0] + [0.0] * 382,
            ),
        ],
    )

    assert store.index.ntotal == len(store.chunks) == 3

    for position, chunk in enumerate(store.chunks):
        vector = store.index.reconstruct(position)

        assert np.isfinite(vector).all()
        assert np.isclose(np.linalg.norm(vector), 1.0)

        if chunk["paper_id"] == 1:
            assert vector[0] == pytest.approx(1.0)

        elif chunk["paper_id"] == 2:
            assert vector[1] == pytest.approx(1.0)

        elif chunk["paper_id"] == 3:
            assert vector[2] == pytest.approx(1.0)


def test_replace_paper_does_not_change_store_when_embedding_is_invalid():
    store = VectorStore()

    store.add_chunks([
        make_embedded_chunk(1, 1, "Original content"),
        make_embedded_chunk(2, 1, "Other paper"),
    ])

    original_count = store.index.ntotal
    original_chunks = [chunk.copy() for chunk in store.chunks]

    invalid_chunk = make_embedded_chunk(
        1,
        1,
        "Invalid replacement",
        embedding=[float("nan")] + [0.0] * 383,
    )

    with pytest.raises(ValueError):
        store.replace_paper(1, [invalid_chunk])

    assert store.index.ntotal == original_count
    assert store.chunks == original_chunks


def test_retriever_search_keeps_optional_metadata_filters():
    import inspect

    signature = inspect.signature(ResearchRetriever.search)

    assert "paper_id" in signature.parameters
    assert "publication_year" in signature.parameters
    assert "section" in signature.parameters
    assert "section_type" in signature.parameters

class FakeEmbedder:
    """Generate deterministic embeddings without loading an AI model."""

    def encode_chunks(self, chunks):
        embedded = []

        for chunk in chunks:
            item = chunk.copy()
            item["embedding"] = [1.0] + [0.0] * 383
            embedded.append(item)

        return embedded

class FakeHybridSearch:
    """Avoid loading the full hybrid search pipeline in this test."""

    def __init__(self, embedder, vector_store, keyword_search):
        self.embedder = embedder
        self.vector_store = vector_store
        self.keyword_search = keyword_search

def make_sections(text):
    return {
        "filename": "test_paper.pdf",
        "sections": {
            "introduction": {
                "heading": "Introduction",
                "section_type": "introduction",
                "start_page": 1,
                "page_texts": [
                    {
                        "page_number": 1,
                        "text": text,
                    }
                ],
            }
        },
    }

def test_index_paper_replaces_existing_paper_without_duplicates(
    monkeypatch,
):
    import app.retrieval.retriever as retriever_module

    monkeypatch.setattr(
        retriever_module,
        "HybridSearch",
        FakeHybridSearch,
    )

    retriever = ResearchRetriever.__new__(ResearchRetriever)
    retriever.embedder = FakeEmbedder()
    retriever.vector_store = VectorStore()

    from app.retrieval.keyword_search import KeywordSearch

    retriever.keyword_search = KeywordSearch()
    retriever.hybrid_search = None

    # Index the first paper.
    retriever.index_paper(
        make_sections("Original content about artificial intelligence."),
        paper_id=1,
        publication_year=2024,
    )

    # Index a second, different paper.
    retriever.index_paper(
        make_sections("Research about machine learning systems."),
        paper_id=2,
        publication_year=2023,
    )

    # Reindex the first paper with updated content.
    retriever.index_paper(
        make_sections("Updated content about neural networks."),
        paper_id=1,
        publication_year=2025,
    )

    vector_chunks = retriever.vector_store.chunks
    keyword_chunks = retriever.keyword_search.chunks

    # Both stores should contain exactly two papers.
    assert len(vector_chunks) == 2
    assert len(keyword_chunks) == 2

    assert retriever.vector_store.index.ntotal == 2

    # Each paper should appear exactly once.
    assert [chunk["paper_id"] for chunk in vector_chunks].count(1) == 1
    assert [chunk["paper_id"] for chunk in vector_chunks].count(2) == 1

    assert [chunk["paper_id"] for chunk in keyword_chunks].count(1) == 1
    assert [chunk["paper_id"] for chunk in keyword_chunks].count(2) == 1

    # Updated content should replace the original content.
    assert any(
        "neural networks" in chunk["text"]
        for chunk in vector_chunks
    )

    assert not any(
        "Original content" in chunk["text"]
        for chunk in vector_chunks
    )

    # The second paper must remain untouched.
    assert any(
        "machine learning" in chunk["text"]
        for chunk in vector_chunks
    )