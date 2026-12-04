
import os
import re
import tempfile
from pathlib import Path
from typing import Any, Callable

from app.retrieval.chunker import chunk_paper
from app.retrieval.embedder import PaperEmbedder
from app.retrieval.vector_store import VectorStore
from app.retrieval.keyword_search import KeywordSearch
from app.retrieval.hybrid_search import HybridSearch
from app.retrieval.index_manager import validate_generation


GENERATION_PATTERN = re.compile(r"generation_(\d{6})")

ProgressCallback = Callable[[dict[str, Any]], None]


def _report_progress(
    callback: ProgressCallback | None,
    *,
    message: str,
    fraction: float,
    completed: int = 0,
    total: int = 0,
) -> None:
    """Report indexing progress without interrupting retrieval."""

    if callback is None:
        return

    update = {
        "stage": "embedding",
        "message": message,
        "fraction": max(0.0, min(float(fraction), 1.0)),
        "completed": completed,
        "total": total,
    }

    try:
        callback(update)
    except Exception as error:
        print(f"Indexing progress callback failed: {error}")


def _write_current_pointer(root: Path, generation_name: str) -> None:
    """Atomically update CURRENT."""

    root.mkdir(parents=True, exist_ok=True)
    current_file = root / "CURRENT"
    pointer_temp = None

    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="ascii",
            dir=root,
            prefix=".CURRENT.",
            suffix=".tmp",
            delete=False,
        ) as temporary_file:
            pointer_temp = Path(temporary_file.name)
            temporary_file.write(generation_name)
            temporary_file.flush()
            os.fsync(temporary_file.fileno())

        os.replace(pointer_temp, current_file)
        pointer_temp = None

    finally:
        if pointer_temp is not None and pointer_temp.exists():
            pointer_temp.unlink()


class ResearchRetriever:
    """Unified retrieval pipeline for the ARPIS platform."""

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    ):
        self.embedder = PaperEmbedder(model_name)
        self.vector_store = VectorStore()
        self.keyword_search = KeywordSearch()

        self.hybrid_search = HybridSearch(
            self.embedder,
            self.vector_store,
            self.keyword_search,
        )

    def index_paper(
        self,
        sections_data: dict[str, Any],
        paper_id: int | None = None,
        publication_date: Any = None,
        publication_year: int | None = None,
        progress_callback: ProgressCallback | None = None,
    ) -> int:
        """Chunk and index a paper, replacing existing chunks when its ID exists."""

        _report_progress(
            progress_callback,
            message="Preparing research-paper chunks...",
            fraction=0.0,
        )

        chunks = chunk_paper(
            sections_data=sections_data,
            paper_id=paper_id,
            publication_date=publication_date,
            publication_year=publication_year,
        )

        if not chunks:
            return 0

        _report_progress(
            progress_callback,
            message=f"Generating embeddings for {len(chunks)} chunks...",
            fraction=0.10,
            total=len(chunks),
        )

        embedded_chunks = self.embedder.encode_chunks(chunks)

        _report_progress(
            progress_callback,
            message="Embeddings generated. Updating searchable indexes...",
            fraction=0.90,
            completed=len(chunks),
            total=len(chunks),
        )

        if paper_id is None:
            self.vector_store.add_chunks(embedded_chunks)

            self.keyword_search.build_index(
                self.keyword_search.chunks + chunks
            )

        else:
            retained_keyword_chunks = []

            for existing_chunk in self.keyword_search.chunks:
                try:
                    existing_paper_id = int(
                        existing_chunk.get("paper_id")
                    )
                except (TypeError, ValueError):
                    existing_paper_id = None

                if existing_paper_id != int(paper_id):
                    retained_keyword_chunks.append(existing_chunk)

            candidate_keyword_search = KeywordSearch()

            candidate_keyword_search.build_index(
                retained_keyword_chunks + chunks
            )

            self.vector_store.replace_paper(
                paper_id=paper_id,
                embedded_chunks=embedded_chunks,
            )

            self.keyword_search = candidate_keyword_search

        self.hybrid_search = HybridSearch(
            self.embedder,
            self.vector_store,
            self.keyword_search,
        )

        _report_progress(
            progress_callback,
            message="Paper successfully added to the in-memory search indexes.",
            fraction=1.0,
            completed=len(chunks),
            total=len(chunks),
        )

        return len(chunks)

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
        """Search indexed papers using hybrid retrieval and metadata filters."""

        return self.hybrid_search.search(
            query=query,
            top_k=top_k,
            candidate_k=candidate_k,
            paper_id=paper_id,
            publication_year=publication_year,
            section=section,
            section_type=section_type,
        )

    def save(self, directory: str | Path) -> None:
        """Save vector and keyword-search data."""

        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)

        self.vector_store.save(
            directory / "arpis.index",
            directory / "chunks.json",
        )

        self.keyword_search.save(
            directory / "keyword_chunks.json"
        )

    @classmethod
    def load(
        cls,
        directory: str | Path,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    ) -> "ResearchRetriever":
        """Restore a previously saved retrieval system."""

        directory = Path(directory)

        required_files = [
            directory / "arpis.index",
            directory / "chunks.json",
            directory / "keyword_chunks.json",
        ]

        missing_files = [
            str(path)
            for path in required_files
            if not path.is_file()
        ]

        if missing_files:
            raise FileNotFoundError(
                f"Index is incomplete. Missing files: {missing_files}"
            )

        retriever = cls(model_name)

        retriever.vector_store = VectorStore.load(
            directory / "arpis.index",
            directory / "chunks.json",
        )

        retriever.keyword_search = KeywordSearch.load(
            directory / "keyword_chunks.json"
        )

        vector_count = retriever.vector_store.index.ntotal
        vector_metadata_count = len(retriever.vector_store.chunks)
        keyword_count = len(retriever.keyword_search.chunks)

        if not (
            vector_count == vector_metadata_count == keyword_count
        ):
            raise ValueError(
                "Index consistency validation failed: "
                f"FAISS={vector_count}, "
                f"vector metadata={vector_metadata_count}, "
                f"keyword metadata={keyword_count}"
            )

        retriever.hybrid_search = HybridSearch(
            retriever.embedder,
            retriever.vector_store,
            retriever.keyword_search,
        )

        return retriever

    @classmethod
    def load_active(
        cls,
        root: str | Path | None = None,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    ) -> "ResearchRetriever":
        """Load CURRENT or recover the newest valid saved generation."""

        if root is None:
            project_root = Path(__file__).resolve().parents[2]
            root = project_root / "data" / "vector_store"

        root = Path(root).resolve()
        generations_dir = root / "generations"
        current_file = root / "CURRENT"

        active_name = None

        if current_file.is_file():
            try:
                candidate = current_file.read_text(
                    encoding="ascii"
                ).strip()

                if GENERATION_PATTERN.fullmatch(candidate):
                    active_name = candidate
                else:
                    print(
                        "Recovery required: malformed CURRENT: "
                        f"{candidate!r}"
                    )

            except (OSError, UnicodeError) as exc:
                print(
                    f"Recovery required: cannot read CURRENT: {exc}"
                )

        else:
            print("Recovery required: CURRENT is missing.")

        if not generations_dir.is_dir():
            raise FileNotFoundError(
                f"Generations directory not found: {generations_dir}"
            )

        candidates = []

        for directory in generations_dir.iterdir():
            if directory.is_dir():
                match = GENERATION_PATTERN.fullmatch(directory.name)

                if match:
                    candidates.append(
                        (int(match.group(1)), directory.name)
                    )

        candidates.sort(reverse=True)

        ordered_names = [
            name for _, name in candidates
        ]

        # A valid CURRENT always takes priority over newer orphan folders.
        if active_name in ordered_names:
            ordered_names.remove(active_name)
            ordered_names.insert(0, active_name)

        if not ordered_names:
            raise RuntimeError(
                "No saved ARPIS generations are available for recovery."
            )

        failures = []

        for generation_name in ordered_names:
            generation_dir = (
                generations_dir / generation_name
            ).resolve()

            if generation_dir.parent != generations_dir.resolve():
                failures.append(
                    f"{generation_name}: unsafe generation path"
                )
                continue

            try:
                validation = validate_generation(generation_dir)

                print(
                    f"Validated generation {generation_name}: "
                    f"{validation}"
                )

                retriever = cls.load(
                    directory=generation_dir,
                    model_name=model_name,
                )

                if generation_name != active_name:
                    _write_current_pointer(
                        root,
                        generation_name,
                    )

                    print(
                        "Recovered and repaired CURRENT: "
                        f"{generation_name}"
                    )

                else:
                    print(
                        "Loading active ARPIS generation: "
                        f"{generation_name}"
                    )

                print(
                    "Index loaded successfully. "
                    f"Vectors: {retriever.vector_store.index.ntotal}"
                )

                return retriever

            except Exception as exc:
                failure = (
                    f"{generation_name}: "
                    f"{type(exc).__name__}: {exc}"
                )

                failures.append(failure)
                print(f"Generation rejected: {failure}")

        raise RuntimeError(
            "ARPIS could not load any valid index generation. "
            "Recovery attempts: " + " | ".join(failures)
        )
