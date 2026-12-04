
import json
import os
import re
import tempfile
from pathlib import Path
from typing import Any

from app.config import METADATA_DIR


def _read_existing_hash(path: Path) -> str | None:
    """Read the PDF hash from an existing metadata file."""
    try:
        with path.open("r", encoding="utf-8") as file:
            existing_metadata = json.load(file)

        return existing_metadata.get("pdf_sha256")

    except (OSError, json.JSONDecodeError, AttributeError):
        return None


def _get_output_path(
    metadata: dict[str, Any],
    output_dir: Path,
) -> Path:
    """Choose a filename without overwriting another paper's metadata."""

    arxiv_id = metadata.get("arxiv_id")
    filename = metadata.get("filename", "unknown_paper.pdf")
    pdf_hash = metadata.get("pdf_sha256")

    if arxiv_id:
        safe_arxiv_id = re.sub(
            r"[^a-zA-Z0-9._-]",
            "_",
            str(arxiv_id),
        )
        return output_dir / f"arxiv_{safe_arxiv_id}.json"

    safe_name = re.sub(
        r"[^a-zA-Z0-9_-]",
        "_",
        Path(filename).stem,
    )

    if pdf_hash:
        safe_hash = re.sub(r"[^a-fA-F0-9]", "", str(pdf_hash))

        if safe_hash:
            base_name = f"{safe_name}_{safe_hash[:12]}"
        else:
            base_name = safe_name
    else:
        base_name = safe_name

    candidate = output_dir / f"{base_name}.json"

    # Reuse the existing file only when it belongs to the same PDF.
    if candidate.exists():
        if pdf_hash and _read_existing_hash(candidate) == pdf_hash:
            return candidate

        counter = 2

        while True:
            candidate = output_dir / f"{base_name}_{counter}.json"

            if not candidate.exists():
                return candidate

            if pdf_hash and _read_existing_hash(candidate) == pdf_hash:
                return candidate

            counter += 1

    return candidate


def save_metadata(
    metadata: dict[str, Any],
    output_dir: str | Path = METADATA_DIR,
) -> Path:
    """
    Save research paper metadata as a JSON file.

    Prevents different non-arXiv papers from overwriting each other.
    Uses PDF hashes for stable filenames when available.
    Writes through a temporary file to reduce partial-write risk.
    """

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = _get_output_path(metadata, output_dir)

    temporary_path = None

    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=output_dir,
            prefix=".metadata_",
            suffix=".tmp",
            delete=False,
        ) as file:
            json.dump(
                metadata,
                file,
                indent=4,
                ensure_ascii=False,
            )
            file.flush()
            os.fsync(file.fileno())
            temporary_path = Path(file.name)

        os.replace(temporary_path, output_path)

    finally:
        if temporary_path and temporary_path.exists():
            temporary_path.unlink()

    return output_path
