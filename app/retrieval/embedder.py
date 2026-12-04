
from typing import Any, Callable

import numpy as np
import torch
from sentence_transformers import SentenceTransformer


MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

CPU_THREADS = 4
EMBEDDING_BATCH_SIZE = 32


ProgressCallback = Callable[[dict[str, Any]], None]


class PaperEmbedder:
    """Generate normalized semantic embeddings for research chunks."""

    def __init__(self, model_name: str = MODEL_NAME):
        self.model_name = model_name

        if not torch.cuda.is_available():
            torch.set_num_threads(CPU_THREADS)

        self.model = SentenceTransformer(model_name)

    @staticmethod
    def _report_progress(
        callback: ProgressCallback | None,
        completed: int,
        total: int,
    ) -> None:
        """Report embedding progress without interrupting ingestion."""

        if callback is None:
            return

        try:
            callback({
                "stage": "embedding",
                "message": "Generating semantic embeddings",
                "completed": completed,
                "total": total,
                "fraction": completed / total if total else 1.0,
            })
        except Exception as error:
            print(f"Progress callback warning: {error}")

    def encode_texts(
        self,
        texts: list[str],
        progress_callback: ProgressCallback | None = None,
    ) -> np.ndarray:
        """Convert text into normalized semantic embeddings."""

        if not texts:
            return np.empty((0, 384), dtype=np.float32)

        # Preserve the original encoding path when progress
        # reporting is not requested.
        if progress_callback is None:
            embeddings = self.model.encode(
                texts,
                batch_size=EMBEDDING_BATCH_SIZE,
                convert_to_numpy=True,
                normalize_embeddings=True,
                show_progress_bar=True,
            )

            return np.asarray(embeddings, dtype=np.float32)

        # Encode explicitly in batches so the dashboard can
        # receive progress updates during long documents.
        total = len(texts)
        embedding_batches = []

        for start in range(0, total, EMBEDDING_BATCH_SIZE):
            end = min(start + EMBEDDING_BATCH_SIZE, total)

            batch_embeddings = self.model.encode(
                texts[start:end],
                batch_size=EMBEDDING_BATCH_SIZE,
                convert_to_numpy=True,
                normalize_embeddings=True,
                show_progress_bar=False,
            )

            embedding_batches.append(
                np.asarray(batch_embeddings, dtype=np.float32)
            )

            self._report_progress(
                callback=progress_callback,
                completed=end,
                total=total,
            )

        return np.vstack(embedding_batches)

    def encode_chunks(
        self,
        chunks: list[dict[str, Any]],
        progress_callback: ProgressCallback | None = None,
    ) -> list[dict[str, Any]]:
        """Attach semantic embeddings to searchable chunks."""

        if not chunks:
            return []

        texts = [chunk["text"] for chunk in chunks]

        embeddings = self.encode_texts(
            texts,
            progress_callback=progress_callback,
        )

        embedded_chunks = []

        for chunk, embedding in zip(chunks, embeddings):
            embedded_chunks.append({
                **chunk,
                "embedding": embedding,
            })

        return embedded_chunks
