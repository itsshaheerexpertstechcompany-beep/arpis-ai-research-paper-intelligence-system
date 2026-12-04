
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from app.retrieval.retriever import ResearchRetriever
from app.intelligence.qa_engine import ResearchQAEngine


INDEX_DIRECTORY = PROJECT_ROOT / "data" / "vector_store_step6_candidate2"

QUESTIONS = [
    "What problem does the research attempt to solve?",
    "What neural network architecture does the paper propose?",
    "How does the Transformer use attention?",
    "What datasets were used in the experiments?",
    "What are the limitations of the research?",
]


def main():
    required_files = [
        INDEX_DIRECTORY / "arpis.index",
        INDEX_DIRECTORY / "chunks.json",
        INDEX_DIRECTORY / "keyword_chunks.json",
    ]

    missing_files = [
        path for path in required_files
        if not path.exists()
    ]

    if missing_files:
        print("ERROR: Required rebuilt index files are missing.")
        for path in missing_files:
            print(f"Missing: {path}")
        return

    print(f"Loading page-aware index from: {INDEX_DIRECTORY}")

    retriever = ResearchRetriever.load(INDEX_DIRECTORY)
    qa_engine = ResearchQAEngine(retriever)

    print("Retrieval system loaded successfully.")

    for number, question in enumerate(QUESTIONS, start=1):
        print("\n" + "=" * 80)
        print(f"QUESTION {number}: {question}")
        print("=" * 80)

        result = qa_engine.answer_question(
            question=question,
            top_k=3,
        )

        print(f"\nSTATUS: {result['status']}")
        print(f"INTENT: {result['intent']}")

        print("\nANSWER:")
        print(result["answer"])

        print("\nEVIDENCE:")

        if not result["evidence"]:
            print("No supporting evidence found.")
        else:
            for index, item in enumerate(result["evidence"], start=1):
                source = item["source"]

                print(f"\nEvidence {index}:")
                print(item["text"])
                print(f"Section: {source['section']}")
                print(
                    f"Pages: {source['start_page']} - "
                    f"{source['end_page']}"
                )
                print(f"File: {source['filename']}")
                print(f"Relevance score: {item['relevance_score']}")

        print("\nCITATIONS:")

        for citation in result["citations"]:
            print(
                f"{citation['filename']} | "
                f"{citation['section']} | "
                f"Pages {citation['start_page']}-"
                f"{citation['end_page']}"
            )

    print("\n" + "=" * 80)
    print("PAGE-AWARE REAL-PAPER Q&A EVALUATION COMPLETED")
    print("=" * 80)


if __name__ == "__main__":
    main()
