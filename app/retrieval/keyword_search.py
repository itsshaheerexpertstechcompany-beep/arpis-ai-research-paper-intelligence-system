
import json
import re
from pathlib import Path
from typing import Any

from rank_bm25 import BM25Okapi

from app.retrieval.metadata_filters import matches_metadata_filters


class KeywordSearch:
    """Keyword-based research paper retrieval using BM25."""

    def __init__(self):
        self.chunks: list[dict[str, Any]] = []
        self.tokenized_corpus: list[list[str]] = []
        self.index: BM25Okapi | None = None

    @staticmethod
    def tokenize(text: str) -> list[str]:
        """Normalize and tokenize text for keyword matching."""

        return re.findall(
            r"\b[a-zA-Z0-9]+(?:[-'][a-zA-Z0-9]+)*\b",
            text.lower(),
        )

    def build_index(
        self,
        chunks: list[dict[str, Any]],
    ) -> None:
        """Build a BM25 index from research-paper chunks."""

        if not chunks:
            self.chunks = []
            self.tokenized_corpus = []
            self.index = None
            return

        tokenized_corpus = [
            self.tokenize(chunk.get("text", ""))
            for chunk in chunks
        ]

        valid_items = [
            (chunk, tokens)
            for chunk, tokens in zip(chunks, tokenized_corpus)
            if tokens
        ]

        self.chunks = [item[0] for item in valid_items]
        self.tokenized_corpus = [item[1] for item in valid_items]

        if self.tokenized_corpus:
            self.index = BM25Okapi(self.tokenized_corpus)
        else:
            self.index = None

    def search(
        self,
        query: str,
        top_k: int = 5,
        paper_id: int | None = None,
        publication_year: int | None = None,
        section: str | None = None,
        section_type: str | None = None,
    ) -> list[dict[str, Any]]:
        """Retrieve relevant chunks using BM25 and optional metadata filters."""

        if top_k <= 0:
            raise ValueError("top_k must be greater than zero.")

        if self.index is None:
            return []

        query_tokens = self.tokenize(query)

        if not query_tokens:
            return []

        scores = self.index.get_scores(query_tokens)

        ranked_indices = sorted(
            range(len(scores)),
            key=lambda index: scores[index],
            reverse=True,
        )

        results = []

        for index in ranked_indices:
            score = float(scores[index])

            if score <= 0:
                continue

            chunk = self.chunks[index]

            if not matches_metadata_filters(
                chunk,
                paper_id=paper_id,
                publication_year=publication_year,
                section=section,
                section_type=section_type,
            ):
                continue

            result = chunk.copy()
            result["keyword_score"] = score

            results.append(result)

            if len(results) >= top_k:
                break

        return results

    def save(self, file_path: str | Path) -> None:
        """Save the keyword-search corpus and metadata."""

        file_path = Path(file_path)
        file_path.parent.mkdir(parents=True, exist_ok=True)

        with file_path.open("w", encoding="utf-8") as file:
            json.dump(
                self.chunks,
                file,
                ensure_ascii=False,
                indent=2,
            )

    @classmethod
    def load(
        cls,
        file_path: str | Path,
    ) -> "KeywordSearch":
        """Load saved chunks and rebuild the BM25 index."""

        file_path = Path(file_path)

        if not file_path.exists():
            raise FileNotFoundError(file_path)

        with file_path.open("r", encoding="utf-8") as file:
            chunks = json.load(file)

        keyword_search = cls()
        keyword_search.build_index(chunks)

        return keyword_search
