
import json
from pathlib import Path
from typing import Any

import faiss
import numpy as np

from app.retrieval.metadata_filters import matches_metadata_filters


class VectorStore:
    """Store and search research-paper embeddings using FAISS."""

    def __init__(self, dimension: int = 384):
        self.dimension = dimension
        self.index = faiss.IndexFlatIP(dimension)
        self.chunks: list[dict[str, Any]] = []

    def _prepare_embeddings(
        self,
        embedded_chunks: list[dict[str, Any]],
    ) -> tuple[np.ndarray, list[dict[str, Any]]]:
        """Validate embeddings and separate their metadata."""

        embeddings = np.asarray(
            [chunk["embedding"] for chunk in embedded_chunks],
            dtype=np.float32,
        )

        if embeddings.ndim != 2:
            raise ValueError("Embeddings must be a two-dimensional array.")

        if embeddings.shape[1] != self.dimension:
            raise ValueError(
                f"Expected {self.dimension} dimensions, "
                f"received {embeddings.shape[1]}."
            )

        if not np.isfinite(embeddings).all():
            raise ValueError("Embeddings contain invalid numerical values.")

        embeddings = embeddings.copy()
        faiss.normalize_L2(embeddings)

        metadata_chunks = [
            {
                key: value
                for key, value in chunk.items()
                if key != "embedding"
            }
            for chunk in embedded_chunks
        ]

        return embeddings, metadata_chunks

    def add_chunks(
        self,
        embedded_chunks: list[dict[str, Any]],
    ) -> None:
        """Add embedded paper chunks to the FAISS index."""

        if not embedded_chunks:
            return

        embeddings, metadata_chunks = self._prepare_embeddings(
            embedded_chunks
        )

        self.index.add(embeddings)
        self.chunks.extend(metadata_chunks)

    def replace_paper(
        self,
        paper_id: int,
        embedded_chunks: list[dict[str, Any]],
    ) -> None:
        """Replace all indexed chunks belonging to one paper."""

        if not embedded_chunks:
            raise ValueError(
                "Cannot replace a paper with an empty chunk collection."
            )

        embeddings, metadata_chunks = self._prepare_embeddings(
            embedded_chunks
        )

        retained_embeddings = []
        retained_chunks = []

        for index_position, chunk in enumerate(self.chunks):
            try:
                existing_paper_id = int(chunk.get("paper_id"))
            except (TypeError, ValueError):
                existing_paper_id = None

            if existing_paper_id == int(paper_id):
                continue

            retained_embeddings.append(
                self.index.reconstruct(index_position)
            )
            retained_chunks.append(chunk)

        new_index = faiss.IndexFlatIP(self.dimension)

        if retained_embeddings:
            retained_array = np.asarray(
                retained_embeddings,
                dtype=np.float32,
            )
            new_index.add(retained_array)

        new_index.add(embeddings)

        # Update the active store only after the replacement index
        # has been successfully constructed.
        self.index = new_index
        self.chunks = retained_chunks + metadata_chunks

    def search(
        self,
        query_embedding: np.ndarray,
        top_k: int = 5,
        paper_id: int | None = None,
        publication_year: int | None = None,
        section: str | None = None,
        section_type: str | None = None,
    ) -> list[dict[str, Any]]:
        """Find relevant chunks, optionally applying metadata filters."""

        if top_k <= 0:
            raise ValueError("top_k must be greater than zero.")

        if self.index.ntotal == 0:
            return []

        query = np.asarray(
            query_embedding,
            dtype=np.float32,
        ).reshape(1, -1)

        if query.shape[1] != self.dimension:
            raise ValueError(
                f"Expected {self.dimension} dimensions, "
                f"received {query.shape[1]}."
            )

        if not np.isfinite(query).all():
            raise ValueError("Query embedding contains invalid values.")

        faiss.normalize_L2(query)

        scores, indices = self.index.search(
            query,
            self.index.ntotal,
        )

        results = []

        for score, index_id in zip(scores[0], indices[0]):
            if index_id < 0:
                continue

            result = self.chunks[int(index_id)].copy()

            if not matches_metadata_filters(
                result,
                paper_id=paper_id,
                publication_year=publication_year,
                section=section,
                section_type=section_type,
            ):
                continue

            result["similarity_score"] = float(score)
            results.append(result)

            if len(results) >= top_k:
                break

        return results

    def save(
        self,
        index_path: str | Path,
        metadata_path: str | Path,
    ) -> None:
        """Save the FAISS index and chunk metadata locally."""

        index_path = Path(index_path)
        metadata_path = Path(metadata_path)

        index_path.parent.mkdir(parents=True, exist_ok=True)
        metadata_path.parent.mkdir(parents=True, exist_ok=True)

        faiss.write_index(self.index, str(index_path))

        with metadata_path.open("w", encoding="utf-8") as file:
            json.dump(
                self.chunks,
                file,
                ensure_ascii=False,
                indent=2,
            )

    @classmethod
    def load(
        cls,
        index_path: str | Path,
        metadata_path: str | Path,
    ) -> "VectorStore":
        """Load a previously saved FAISS index and metadata."""

        index_path = Path(index_path)
        metadata_path = Path(metadata_path)

        if not index_path.exists():
            raise FileNotFoundError(index_path)

        if not metadata_path.exists():
            raise FileNotFoundError(metadata_path)

        index = faiss.read_index(str(index_path))

        with metadata_path.open("r", encoding="utf-8") as file:
            chunks = json.load(file)

        if index.d != 384:
            raise ValueError(
                f"Expected 384-dimensional index, received {index.d}."
            )

        if index.ntotal != len(chunks):
            raise ValueError(
                "FAISS index and metadata contain different "
                "numbers of chunks."
            )

        store = cls(dimension=index.d)
        store.index = index
        store.chunks = chunks

        return store
