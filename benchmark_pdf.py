
from pathlib import Path
from time import perf_counter
from statistics import median

import torch

from app.ingestion.pdf_reader import extract_pdf
from app.intelligence.section_extractor import extract_sections
from app.retrieval.chunker import chunk_paper
from app.retrieval.embedder import PaperEmbedder


PDF_PATH = Path(
    r"data/uploads/batches/3bd6ad0c5fc343e0a396b4de4869b8f4/"
    r"a5824a438f114ce6918fab5135848d08_Hamza Anwaar Notes 2nd Edition Final.pdf"
)

SAMPLE_SIZE = 64
SETTINGS = [
    (2, 32),
    (4, 8),
    (4, 16),
    (4, 32),
]


def main():
    pdf_data = extract_pdf(PDF_PATH)
    sections_data = extract_sections(pdf_data)
    chunks = chunk_paper(sections_data)

    texts = [chunk["text"] for chunk in chunks[:SAMPLE_SIZE]]

    embedder = PaperEmbedder()
    model = embedder.model

    print("Validation sample:", len(texts))
    print("Total document chunks:", len(chunks))

    results = []

    for threads, batch_size in SETTINGS:
        torch.set_num_threads(threads)

        # Warm-up run; excluded from measurements.
        model.encode(
            texts[:8],
            batch_size=batch_size,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )

        timings = []

        for repeat in range(3):
            start = perf_counter()

            model.encode(
                texts,
                batch_size=batch_size,
                convert_to_numpy=True,
                normalize_embeddings=True,
                show_progress_bar=False,
            )

            elapsed = perf_counter() - start
            timings.append(elapsed)

            print(
                f"Threads={threads}, batch={batch_size}, "
                f"run={repeat + 1}, time={elapsed:.2f}s",
                flush=True,
            )

        speed = len(texts) / median(timings)
        estimated_minutes = len(chunks) / speed / 60

        results.append(
            (threads, batch_size, speed, estimated_minutes)
        )

    print("\n===== VALIDATION RESULTS =====")

    for threads, batch, speed, estimate in results:
        print(
            f"Threads={threads}, batch={batch}, "
            f"speed={speed:.2f} chunks/sec, "
            f"estimated={estimate:.2f} minutes"
        )

    best = max(results, key=lambda item: item[2])

    print("\nBEST VALIDATED SETTING:")
    print("Threads:", best[0])
    print("Batch size:", best[1])
    print("Speed:", round(best[2], 2), "chunks/sec")
    print("Estimated minutes:", round(best[3], 2))


if __name__ == "__main__":
    main()
