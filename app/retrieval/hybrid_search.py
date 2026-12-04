
import re
from typing import Any

from app.retrieval.embedder import PaperEmbedder
from app.retrieval.vector_store import VectorStore
from app.retrieval.keyword_search import KeywordSearch


class HybridSearch:
    """Combine semantic and keyword retrieval with evidence reranking."""

    STOP_WORDS = {
        "what", "which", "who", "when", "where", "why", "how",
        "does", "did", "do", "is", "are", "was", "were",
        "the", "a", "an", "of", "in", "on", "at", "to",
        "for", "from", "with", "and", "or", "by", "as",
        "this", "that", "these", "those", "its", "their",
        "it", "they", "be", "has", "have", "had",
        "paper", "research", "study",
    }

    INTENT_TERMS = {
        "problem": {
            "problem", "challenge", "objective", "goal",
            "limitation", "constraint", "issue",
        },
        "architecture": {
            "architecture", "network", "model", "encoder",
            "decoder", "transformer",
        },
        "attention": {
            "attention", "self-attention", "multi-head",
            "query", "queries", "key", "keys", "value", "values",
        },
        "dataset": {
            "dataset", "datasets", "corpus", "corpora",
            "training", "evaluation", "wmt",
        },
        "limitations": {
            "limitation", "limitations", "drawback", "drawbacks",
            "weakness", "weaknesses", "shortcoming",
        },
    }

    SECTION_PREFERENCES = {
        "problem": {
            "abstract": 0.012,
            "introduction": 0.015,
            "background": 0.008,
        },
        "architecture": {
            "abstract": 0.008,
            "model architecture": 0.015,
        },
        "attention": {
            "attention": 0.015,
            "model architecture": 0.008,
        },
        "dataset": {
            "experiments": 0.015,
            "training": 0.012,
            "results": 0.008,
        },
        "limitations": {
            "limitations": 0.015,
            "discussion": 0.008,
        },
    }

    QUERY_EXPANSIONS = {
        "problem": [
            "sequential computation",
            "parallelization",
            "long-range dependencies",
            "computational complexity",
        ],
        "architecture": [
            "network structure",
            "encoder decoder",
            "self-attention layers",
        ],
        "attention": [
            "self-attention mechanism",
            "multi-head attention",
            "query key value",
        ],
        "dataset": [
            "training data",
            "evaluation corpus",
            "machine translation datasets",
        ],
        "limitations": [
            "research weaknesses",
            "methodological limitations",
            "drawbacks and shortcomings",
        ],
    }

    def __init__(
        self,
        embedder: PaperEmbedder,
        vector_store: VectorStore,
        keyword_search: KeywordSearch,
        rrf_k: int = 60,
    ):
        if rrf_k <= 0:
            raise ValueError("rrf_k must be greater than zero.")

        self.embedder = embedder
        self.vector_store = vector_store
        self.keyword_search = keyword_search
        self.rrf_k = rrf_k

    @classmethod
    def _terms(cls, text: str) -> set[str]:
        words = re.findall(r"\b[a-zA-Z0-9-]+\b", text.lower())

        return {
            word for word in words
            if len(word) > 2 and word not in cls.STOP_WORDS
        }

    @classmethod
    def _detect_intent(cls, query: str) -> str:
        query = query.lower()

        if any(word in query for word in [
            "limitation", "limitations", "drawback", "weakness",
            "shortcoming",
        ]):
            return "limitations"

        if any(word in query for word in [
            "dataset", "datasets", "corpus",
        ]):
            return "dataset"

        if "attention" in query:
            return "attention"

        if any(word in query for word in [
            "architecture", "network structure",
        ]):
            return "architecture"

        if any(word in query for word in [
            "problem", "challenge", "objective", "goal",
        ]):
            return "problem"

        return "general"

    @classmethod
    def _expanded_queries(cls, query: str) -> list[str]:
        intent = cls._detect_intent(query)
        expansions = cls.QUERY_EXPANSIONS.get(intent, [])

        return [query] + [
            f"{query} {expansion}"
            for expansion in expansions
        ]

    @classmethod
    def _section_bonus(
        cls,
        section: str,
        intent: str,
    ) -> float:
        preferences = cls.SECTION_PREFERENCES.get(intent, {})
        section = section.lower()

        return max(
            (
                bonus
                for preferred, bonus in preferences.items()
                if preferred in section
            ),
            default=0.0,
        )

    @classmethod
    def _rerank_score(
        cls,
        result: dict[str, Any],
        query_terms: set[str],
        intent: str,
    ) -> float:
        text = result.get("text", "").lower()
        section = result.get("section", "").lower()

        passage_terms = cls._terms(text)

        if query_terms:
            coverage = len(query_terms & passage_terms) / len(query_terms)
        else:
            coverage = 0.0

        intent_terms = cls.INTENT_TERMS.get(intent, set())

        intent_matches = sum(
            1 for term in intent_terms
            if term in text
        )

        intent_score = min(intent_matches / 3, 1.0)

        rrf_score = float(result.get("rrf_score", 0.0))
        section_bonus = cls._section_bonus(section, intent)

        return (
            rrf_score
            + (coverage * 0.02)
            + (intent_score * 0.01)
            + section_bonus
        )

    def search(
        self,
        query: str,
        top_k: int = 5,
        candidate_k: int = 40,
        paper_id: int | None = None,
        publication_year: int | None = None,
        section: str | None = None,
        section_type: str | None = None,
    ) -> list[dict[str, Any]]:
        """Retrieve and rerank evidence with optional metadata filters."""

        if not query.strip():
            raise ValueError("Query cannot be empty.")

        if top_k <= 0 or candidate_k <= 0:
            raise ValueError("Search limits must be greater than zero.")

        intent = self._detect_intent(query)
        query_terms = self._terms(query)

        combined: dict[
            tuple[int | None, str, int, int],
            dict[str, Any]
        ] = {}

        def get_key(
            result: dict[str, Any],
        ) -> tuple[int | None, str, int, int]:
            return (
                result.get("paper_id"),
                result.get("filename", ""),
                result.get("chunk_id", 0),
                result.get("start_page") or 0,
            )

        expanded_queries = self._expanded_queries(query)

        for expanded_query in expanded_queries:
            query_embedding = self.embedder.encode_texts(
                [expanded_query]
            )[0]

            semantic_results = self.vector_store.search(
                query_embedding,
                top_k=candidate_k,
                paper_id=paper_id,
                publication_year=publication_year,
                section=section,
                section_type=section_type,
            )

            keyword_results = self.keyword_search.search(
                expanded_query,
                top_k=candidate_k,
                paper_id=paper_id,
                publication_year=publication_year,
                section=section,
                section_type=section_type,
            )

            for source, results in [
                ("semantic", semantic_results),
                ("keyword", keyword_results),
            ]:
                for rank, result in enumerate(results, start=1):
                    key = get_key(result)

                    if key not in combined:
                        combined[key] = result.copy()
                        combined[key]["semantic_rank"] = None
                        combined[key]["keyword_rank"] = None
                        combined[key]["rrf_score"] = 0.0

                    if source == "semantic":
                        existing = combined[key]["semantic_rank"]
                        if existing is None or rank < existing:
                            combined[key]["semantic_rank"] = rank
                    else:
                        existing = combined[key]["keyword_rank"]
                        if existing is None or rank < existing:
                            combined[key]["keyword_rank"] = rank

                    combined[key]["rrf_score"] += (
                        1.0 / (self.rrf_k + rank)
                    )

        ranked_results = []

        for result in combined.values():
            result["rerank_score"] = self._rerank_score(
                result,
                query_terms,
                intent,
            )

            ranked_results.append(result)

        ranked_results.sort(
            key=lambda item: item["rerank_score"],
            reverse=True,
        )

        return ranked_results[:top_k]
