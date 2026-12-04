from itertools import combinations
from typing import Any

import numpy as np


COMPARISON_CATEGORIES = {
    "research_objectives": "Research Objectives",
    "research_problems": "Research Problems",
    "research_gaps": "Research Gaps",
    "methodology": "Methodology",
    "datasets": "Datasets",
    "experiments": "Experiments",
    "key_findings": "Key Findings",
    "limitations": "Limitations",
    "future_directions": "Future Directions",
}


def _get_paper_intelligence(
    paper: dict[str, Any],
) -> dict[str, Any]:
    """Return the paper's research intelligence safely."""

    intelligence = paper.get("research_intelligence", {})

    if not isinstance(intelligence, dict):
        return {}

    return intelligence


def _get_category_evidence(
    intelligence: dict[str, Any],
    category: str,
) -> list[dict[str, Any]]:
    """
    Retrieve evidence for a category.

    Supports both direct intelligence fields and the newer
    structured_summary representation.
    """

    evidence = intelligence.get(category)

    if not isinstance(evidence, list) or not evidence:

        structured_summary = intelligence.get(
            "structured_summary",
            {},
        )

        if isinstance(structured_summary, dict):
            evidence = structured_summary.get(category, [])

    if not isinstance(evidence, list):
        return []

    valid_evidence = []

    for item in evidence:

        if not isinstance(item, dict):
            continue

        text = item.get("text")

        if not isinstance(text, str) or not text.strip():
            continue

        valid_evidence.append({
            "text": text.strip(),
            "section": item.get("section"),
            "section_type": item.get("section_type"),
            "start_page": item.get("start_page"),
            "end_page": item.get("end_page"),
        })

    return valid_evidence


def _paper_information(
    paper: dict[str, Any],
) -> dict[str, Any]:
    """Return identifying information for a paper."""

    return {
        "id": paper.get("id"),
        "title": paper.get("title") or "Unknown Title",
        "filename": paper.get("filename")
        or _get_paper_intelligence(paper).get("filename"),
    }


def _build_paper_status(
    papers: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Describe which papers contain usable research intelligence."""

    statuses = []

    for paper in papers:

        intelligence = _get_paper_intelligence(paper)

        available_categories = [
            category
            for category in COMPARISON_CATEGORIES
            if _get_category_evidence(
                intelligence,
                category,
            )
        ]

        statuses.append({
            **_paper_information(paper),
            "has_research_intelligence": bool(
                available_categories
            ),
            "available_categories": available_categories,
            "missing_categories": [
                category
                for category in COMPARISON_CATEGORIES
                if category not in available_categories
            ],
        })

    return statuses


def _encode_category_evidence(
    papers: list[dict[str, Any]],
    category: str,
    embedder: Any,
) -> dict[tuple[int, int], np.ndarray]:
    """Generate embeddings once for all evidence in one category."""

    texts = []
    evidence_positions = []

    for paper_index, paper in enumerate(papers):

        intelligence = _get_paper_intelligence(paper)

        evidence_items = _get_category_evidence(
            intelligence,
            category,
        )

        for evidence_index, evidence in enumerate(evidence_items):

            texts.append(evidence["text"])

            evidence_positions.append((
                paper_index,
                evidence_index,
            ))

    if not texts:
        return {}

    embeddings = np.asarray(
        embedder.encode_texts(texts),
        dtype=np.float32,
    )

    if embeddings.ndim != 2:
        raise ValueError(
            "Embedder must return a two-dimensional embedding array."
        )

    if embeddings.shape[0] != len(texts):
        raise ValueError(
            "Embedder returned an unexpected number of embeddings."
        )

    if not np.isfinite(embeddings).all():
        raise ValueError(
            "Embedder returned non-finite embedding values."
        )

    return {
        position: embeddings[index]
        for index, position in enumerate(evidence_positions)
    }


def _compare_category(
    left_paper: dict[str, Any],
    right_paper: dict[str, Any],
    left_index: int,
    right_index: int,
    category: str,
    embedder: Any,
    similarity_threshold: float,
    embedding_cache: dict[tuple[int, int], np.ndarray],
) -> dict[str, Any]:
    """Compare evidence from one category between two papers."""

    left_intelligence = _get_paper_intelligence(left_paper)
    right_intelligence = _get_paper_intelligence(right_paper)

    left_evidence = _get_category_evidence(
        left_intelligence,
        category,
    )

    right_evidence = _get_category_evidence(
        right_intelligence,
        category,
    )

    left_count = len(left_evidence)
    right_count = len(right_evidence)

    matched_pairs = []

    matched_left = set()
    matched_right = set()

    for left_evidence_index, left_item in enumerate(left_evidence):

        left_embedding = embedding_cache.get(
            (left_index, left_evidence_index)
        )

        if left_embedding is None:
            continue

        for right_evidence_index, right_item in enumerate(
            right_evidence
        ):

            right_embedding = embedding_cache.get(
                (right_index, right_evidence_index)
            )

            if right_embedding is None:
                continue

            if left_embedding.shape != right_embedding.shape:
                raise ValueError(
                    "Embedding dimensions do not match."
                )

            # The existing PaperEmbedder returns normalized vectors.
            # Clipping protects against tiny floating-point deviations.
            similarity = float(
                np.dot(left_embedding, right_embedding)
            )

            similarity = float(
                np.clip(similarity, -1.0, 1.0)
            )

            if similarity >= similarity_threshold:

                matched_pairs.append({
                    "similarity": round(similarity, 4),
                    "left_evidence": left_item,
                    "right_evidence": right_item,
                })

                matched_left.add(left_evidence_index)
                matched_right.add(right_evidence_index)

    matched_pairs.sort(
        key=lambda item: item["similarity"],
        reverse=True,
    )

    unmatched_left = [
        evidence
        for index, evidence in enumerate(left_evidence)
        if index not in matched_left
    ]

    unmatched_right = [
        evidence
        for index, evidence in enumerate(right_evidence)
        if index not in matched_right
    ]

    return {
        "category": category,
        "category_name": COMPARISON_CATEGORIES[category],
        "left_evidence_count": left_count,
        "right_evidence_count": right_count,
        "matched_count": len(matched_pairs),
        "matched_pairs": matched_pairs,
        "unmatched_left": unmatched_left,
        "unmatched_right": unmatched_right,
    }


def compare_papers(
    papers: list[dict[str, Any]],
    embedder: Any,
    similarity_threshold: float = 0.55,
) -> dict[str, Any]:
    """
    Compare research intelligence across multiple papers.

    The embedder must provide an encode_texts(list[str]) method.

    Papers without research intelligence remain in the report,
    but do not produce fabricated comparison evidence.
    """

    if not 0.0 <= similarity_threshold <= 1.0:
        raise ValueError(
            "similarity_threshold must be between 0 and 1."
        )

    if not isinstance(papers, list):
        raise TypeError("papers must be a list.")

    if len(papers) < 2:
        raise ValueError(
            "At least two papers are required for comparison."
        )

    if not callable(getattr(embedder, "encode_texts", None)):
        raise TypeError(
            "Embedder must provide an encode_texts method."
        )

    paper_status = _build_paper_status(papers)

    # Generate category embeddings once, rather than repeatedly
    # loading or encoding evidence for every paper pair.
    category_embeddings = {}

    for category in COMPARISON_CATEGORIES:

        category_embeddings[category] = (
            _encode_category_evidence(
                papers,
                category,
                embedder,
            )
        )

    comparisons = []

    for left_index, right_index in combinations(
        range(len(papers)),
        2,
    ):

        left_paper = papers[left_index]
        right_paper = papers[right_index]

        category_results = {}

        for category in COMPARISON_CATEGORIES:

            category_results[category] = _compare_category(
                left_paper=left_paper,
                right_paper=right_paper,
                left_index=left_index,
                right_index=right_index,
                category=category,
                embedder=embedder,
                similarity_threshold=similarity_threshold,
                embedding_cache=category_embeddings[category],
            )

        comparisons.append({
            "left_paper": _paper_information(left_paper),
            "right_paper": _paper_information(right_paper),
            "categories": category_results,
        })

    return {
        "paper_count": len(papers),
        "comparison_count": len(comparisons),
        "similarity_threshold": similarity_threshold,
        "paper_status": paper_status,
        "comparisons": comparisons,
    }


def compare_library(
    paper_ids: list[int] | None = None,
    similarity_threshold: float = 0.55,
    embedder: Any = None,
) -> dict[str, Any]:
    """
    Compare papers stored in the ARPIS SQLite database.

    If paper_ids is provided, only those database records are compared.
    Otherwise, all stored papers are considered.

    The real PaperEmbedder is loaded lazily when no embedder is supplied.
    """

    from app.database.database import get_all_papers

    papers = get_all_papers()

    if paper_ids is not None:

        requested_ids = set(paper_ids)

        papers = [
            paper
            for paper in papers
            if paper.get("id") in requested_ids
        ]

        found_ids = {
            paper.get("id")
            for paper in papers
        }

        missing_ids = requested_ids - found_ids

        if missing_ids:
            raise ValueError(
                "Paper IDs not found: "
                + ", ".join(
                    str(item)
                    for item in sorted(missing_ids)
                )
            )

    if len(papers) < 2:
        raise ValueError(
            "At least two stored papers are required for comparison."
        )

    if embedder is None:

        from app.retrieval.embedder import PaperEmbedder

        embedder = PaperEmbedder()

    return compare_papers(
        papers=papers,
        embedder=embedder,
        similarity_threshold=similarity_threshold,
    )