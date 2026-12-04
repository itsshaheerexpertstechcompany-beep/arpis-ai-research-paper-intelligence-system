
from pathlib import Path
from typing import Any

import pymupdf


def _has_usable_text(text: str) -> bool:
    """Determine whether a page contains enough extractable text."""
    cleaned = "".join(text.split())
    return len(cleaned) >= 20


def extract_pdf(file_path: str | Path) -> dict[str, Any]:
    """
    Extract PDF text, metadata, page information, and text blocks.

    Scanned pages without usable embedded text are processed with
    the locally installed RapidOCR adapter.
    """

    file_path = Path(file_path)

    if not file_path.exists():
        raise FileNotFoundError(f"PDF not found: {file_path}")

    if file_path.suffix.lower() != ".pdf":
        raise ValueError("Only PDF files are supported.")

    pages = []
    ocr_pages = []

    # Import only when OCR is actually required.
    rapidocr_api = None

    with pymupdf.open(file_path) as document:

        metadata = document.metadata

        for page_number, page in enumerate(document, start=1):

            # First attempt normal PDF text extraction.
            page_text = page.get_text("text").strip()

            # Use OCR only when the page has insufficient text.
            if not _has_usable_text(page_text):

                if rapidocr_api is None:
                    try:
                        from pymupdf4llm.ocr import rapidocr_api
                    except Exception as exc:
                        raise RuntimeError(
                            "RapidOCR could not be initialized. "
                            "Check the pymupdf4llm and rapidocr installation."
                        ) from exc

                try:
                    rapidocr_api.exec_ocr(
                        page,
                        dpi=200,
                        language="eng",
                    )

                    # Extract the OCR-generated text normally.
                    page_text = page.get_text("text").strip()
                    ocr_pages.append(page_number)

                except Exception as exc:
                    raise RuntimeError(
                        f"OCR failed on page {page_number} "
                        f"of {file_path.name}: {exc}"
                    ) from exc

            # Extract text blocks after OCR, if OCR was needed.
            raw_blocks = page.get_text("blocks", sort=True)

            blocks = []

            for block in raw_blocks:

                # PyMuPDF text block format:
                # x0, y0, x1, y1, text, block_number, block_type
                if len(block) < 7 or block[6] != 0:
                    continue

                block_text = block[4].strip()

                if not block_text:
                    continue

                blocks.append({
                    "block_number": block[5],
                    "text": block_text,
                    "bbox": {
                        "x0": block[0],
                        "y0": block[1],
                        "x1": block[2],
                        "y1": block[3],
                    },
                    "block_type": block[6],
                })

            pages.append({
                "page_number": page_number,
                "text": page_text,
                "blocks": blocks,
                "page_width": page.rect.width,
                "page_height": page.rect.height,
            })

        result = {
            "filename": file_path.name,
            "total_pages": len(document),
            "metadata": metadata,
            "pages": pages,
            "full_text": "\n\n".join(
                page["text"] for page in pages
            ),
            "ocr_pages": ocr_pages,
            "ocr_page_count": len(ocr_pages),
        }

    return result
