
import json
import os
import re
import shutil
import tempfile
from pathlib import Path
from typing import Any

import faiss


GENERATION_PATTERN = re.compile(r"generation_(\d{6})")


def get_index_root() -> Path:
    """Return the project's versioned index directory."""

    project_root = Path(__file__).resolve().parents[2]
    return project_root / "data" / "vector_store"


def validate_generation(directory: str | Path) -> dict[str, Any]:
    """Validate saved files, chunk identities, and metadata consistency."""

    directory = Path(directory)

    required_files = [
        directory / "arpis.index",
        directory / "chunks.json",
        directory / "keyword_chunks.json",
    ]

    missing = [
        str(path)
        for path in required_files
        if not path.is_file()
    ]

    if missing:
        raise FileNotFoundError(
            f"Generation is incomplete: {missing}"
        )

    vector_chunks = json.loads(
        (directory / "chunks.json").read_text(
            encoding="utf-8"
        )
    )

    keyword_chunks = json.loads(
        (directory / "keyword_chunks.json").read_text(
            encoding="utf-8"
        )
    )

    # Both metadata files must contain lists of chunk records.
    if not isinstance(vector_chunks, list):
        raise ValueError(
            "Vector metadata must contain a JSON list."
        )

    if not isinstance(keyword_chunks, list):
        raise ValueError(
            "Keyword metadata must contain a JSON list."
        )

    if not all(
        isinstance(chunk, dict)
        for chunk in vector_chunks
    ):
        raise ValueError(
            "Vector metadata contains an invalid chunk record."
        )

    if not all(
        isinstance(chunk, dict)
        for chunk in keyword_chunks
    ):
        raise ValueError(
            "Keyword metadata contains an invalid chunk record."
        )

    index = faiss.read_index(
        str(directory / "arpis.index")
    )

    vector_count = index.ntotal
    metadata_count = len(vector_chunks)
    keyword_count = len(keyword_chunks)

    if not (
        vector_count
        == metadata_count
        == keyword_count
    ):
        raise ValueError(
            "Generation consistency failure: "
            f"FAISS={vector_count}, "
            f"vector metadata={metadata_count}, "
            f"keyword metadata={keyword_count}"
        )

    if vector_count == 0:
        raise ValueError(
            "Cannot validate an empty index generation."
        )

    # Vector and keyword metadata must match completely.
    if vector_chunks != keyword_chunks:
        raise ValueError(
            "Vector and keyword chunk records do not match."
        )

    vector_ids = []
    chunk_identities = set()

    for position, chunk in enumerate(vector_chunks):
        paper_id = chunk.get("paper_id")
        chunk_id = chunk.get("chunk_id")

        if paper_id is None:
            raise ValueError(
                f"Vector chunk at position {position} "
                "has no database paper ID."
            )

        if chunk_id is None:
            raise ValueError(
                f"Vector chunk at position {position} "
                "has no chunk ID."
            )

        identity = (paper_id, chunk_id)

        try:
            if identity in chunk_identities:
                raise ValueError(
                    "Duplicate chunk identity found: "
                    f"{identity}"
                )

            chunk_identities.add(identity)

        except TypeError as exc:
            raise ValueError(
                f"Invalid chunk identity at position {position}: "
                f"{identity}"
            ) from exc

        vector_ids.append(paper_id)

    return {
        "generation": directory.name,
        "vector_count": vector_count,
        "vector_metadata_count": metadata_count,
        "keyword_count": keyword_count,
        "unique_chunk_count": len(chunk_identities),
        "paper_ids": sorted(set(vector_ids)),
    }


def publish_generation(
    retriever,
    root: str | Path | None = None,
) -> Path:
    """
    Save and validate a new immutable generation.

    CURRENT is replaced only after the new generation
    has been saved and validated successfully.
    """

    if root is None:
        root = get_index_root()

    root = Path(root).resolve()

    generations_dir = root / "generations"
    generations_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    current_file = root / "CURRENT"

    if current_file.is_file():
        current_name = current_file.read_text(
            encoding="ascii"
        ).strip()

        if not GENERATION_PATTERN.fullmatch(current_name):
            raise ValueError(
                f"Invalid CURRENT pointer: {current_name!r}"
            )

        current_dir = generations_dir / current_name

        if not current_dir.is_dir():
            raise FileNotFoundError(
                f"CURRENT points to a missing generation: "
                f"{current_dir}"
            )

    existing_numbers = []

    for directory in generations_dir.iterdir():
        if not directory.is_dir():
            continue

        match = GENERATION_PATTERN.fullmatch(
            directory.name
        )

        if match:
            existing_numbers.append(
                int(match.group(1))
            )

    next_number = max(existing_numbers, default=0) + 1

    if next_number > 999999:
        raise RuntimeError(
            "Maximum generation number reached."
        )

    generation_name = f"generation_{next_number:06d}"

    staging_dir = generations_dir / (
        f".{generation_name}.tmp"
    )

    final_dir = generations_dir / generation_name

    if staging_dir.exists() or final_dir.exists():
        raise FileExistsError(
            f"Generation destination already exists: "
            f"{generation_name}"
        )

    pointer_temp = None

    try:
        # Save into a temporary directory on the same filesystem.
        staging_dir.mkdir()

        retriever.save(staging_dir)

        # Validate all saved files before activation.
        validation = validate_generation(staging_dir)

        print(
            "Candidate generation validated:",
            validation,
        )

        # Publish the immutable generation directory.
        staging_dir.rename(final_dir)

        # Prepare the new pointer in the root directory.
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

        # Atomic pointer replacement.
        os.replace(pointer_temp, current_file)
        pointer_temp = None

        print(
            f"Activated index generation: {generation_name}"
        )

        return final_dir

    except Exception:
        # Remove incomplete staging data.
        if staging_dir.exists():
            shutil.rmtree(staging_dir)

        # An already-renamed generation is deliberately
        # retained if pointer replacement fails.
        raise

    finally:
        if pointer_temp is not None and pointer_temp.exists():
            pointer_temp.unlink()
