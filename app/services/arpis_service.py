
from pathlib import Path
from typing import Any, Callable

from app.database.database import (
    get_all_papers,
    get_paper_count,
    initialize_database,
    search_papers as search_library,
)
from app.ingestion.batch_processor import process_papers
from app.intelligence.paper_comparator import compare_library
from app.intelligence.qa_engine import ResearchQAEngine
from app.retrieval.retriever import ResearchRetriever


class ARPISService:
    """Central application service coordinating ARPIS modules."""

    def __init__(
        self,
        retriever: ResearchRetriever | None = None,
        qa_engine: ResearchQAEngine | None = None,
    ) -> None:
        initialize_database()

        self._retriever = retriever
        self._qa_engine = qa_engine

        if self._retriever is not None and self._qa_engine is None:
            self._qa_engine = ResearchQAEngine(self._retriever)

    def _get_retriever(self) -> ResearchRetriever:
        """Load the active retrieval index when first needed."""

        if self._retriever is None:
            self._retriever = ResearchRetriever.load_active()

        return self._retriever

    def _get_qa_engine(self) -> ResearchQAEngine:
        """Create the QA engine using the active retriever."""

        if self._qa_engine is None:
            self._qa_engine = ResearchQAEngine(
                self._get_retriever()
            )

        return self._qa_engine

    def ingest_papers(
        self,
        directory: str | Path | None = None,
        progress_callback: Callable[[dict[str, Any]], None] | None = None,
    ) -> dict[str, Any]:
        """Process PDF papers and refresh retrieval after successful indexing."""

        if progress_callback is None:
            if directory is None:
                result = process_papers()
            else:
                result = process_papers(directory=directory)

        else:
            if directory is None:
                result = process_papers(
                    progress_callback=progress_callback
                )
            else:
                result = process_papers(
                    directory=directory,
                    progress_callback=progress_callback,
                )

        if result.get("successful", 0) > 0:
            self._retriever = ResearchRetriever.load_active()
            self._qa_engine = ResearchQAEngine(self._retriever)

        return result

    def search(
        self,
        query: str,
        top_k: int = 5,
        candidate_k: int = 20,
        paper_id: int | None = None,
        publication_year: int | None = None,
        section: str | None = None,
        section_type: str | None = None,
    ) -> list[dict[str, Any]]:
        """Search the research-paper collection."""

        return self._get_retriever().search(
            query=query,
            top_k=top_k,
            candidate_k=candidate_k,
            paper_id=paper_id,
            publication_year=publication_year,
            section=section,
            section_type=section_type,
        )

    def answer_question(
        self,
        question: str,
        top_k: int = 5,
    ) -> dict[str, Any]:
        """Answer a research question using indexed evidence and citations."""

        return self._get_qa_engine().answer_question(
            question=question,
            top_k=top_k,
        )

    def get_papers(self) -> list[dict[str, Any]]:
        """Return all papers in the library."""

        return get_all_papers()

    def get_paper_count(self) -> int:
        """Return the number of papers in the library."""

        return get_paper_count()

    def search_library(
        self,
        query: str,
    ) -> list[dict[str, Any]]:
        """Search paper metadata in the database."""

        return search_library(query)

    def compare_papers(
        self,
        paper_ids: list[int] | None = None,
        similarity_threshold: float = 0.55,
    ) -> dict[str, Any]:
        """Compare research intelligence across stored papers."""

        retriever = self._get_retriever()

        return compare_library(
            paper_ids=paper_ids,
            similarity_threshold=similarity_threshold,
            embedder=retriever.embedder,
        )
