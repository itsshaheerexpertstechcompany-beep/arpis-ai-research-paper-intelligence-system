import numpy as np
import pytest

from app.intelligence.paper_comparator import (
    compare_papers,
)


class FakeEmbedder:
    """Small deterministic embedder for comparison tests."""

    VECTORS = {
        "Transformer uses attention mechanisms.": [1.0, 0.0, 0.0],
        "The model relies on attention mechanisms.": [0.99, 0.01, 0.0],
        "The system uses convolutional layers.": [0.0, 1.0, 0.0],
        "WMT 2014 English-German dataset.": [0.0, 0.0, 1.0],
        "A different image dataset.": [0.0, 1.0, 0.0],
    }

    def encode_texts(self, texts):
        return np.asarray(
            [
                self.VECTORS[text]
                for text in texts
            ],
            dtype=np.float32,
        )


def make_paper(
    paper_id,
    title,
    intelligence,
):
    return {
        "id": paper_id,
        "title": title,
        "filename": f"paper_{paper_id}.pdf",
        "research_intelligence": intelligence,
    }


def make_evidence(
    text,
    section="Results",
    section_type="results",
    start_page=1,
    end_page=1,
):
    return {
        "text": text,
        "section": section,
        "section_type": section_type,
        "start_page": start_page,
        "end_page": end_page,
    }


def test_compare_similar_research_findings():

    paper_one = make_paper(
        1,
        "Paper One",
        {
            "key_findings": [
                make_evidence(
                    "Transformer uses attention mechanisms.",
                    start_page=5,
                    end_page=5,
                )
            ]
        },
    )

    paper_two = make_paper(
        2,
        "Paper Two",
        {
            "key_findings": [
                make_evidence(
                    "The model relies on attention mechanisms.",
                    start_page=8,
                    end_page=9,
                )
            ]
        },
    )

    result = compare_papers(
        [paper_one, paper_two],
        FakeEmbedder(),
        similarity_threshold=0.90,
    )

    assert result["paper_count"] == 2
    assert result["comparison_count"] == 1

    comparison = result["comparisons"][0]

    findings = comparison["categories"]["key_findings"]

    assert findings["matched_count"] == 1

    match = findings["matched_pairs"][0]

    assert match["similarity"] >= 0.90

    assert match["left_evidence"]["start_page"] == 5
    assert match["right_evidence"]["start_page"] == 8


def test_dissimilar_evidence_is_not_matched():

    paper_one = make_paper(
        1,
        "Attention Paper",
        {
            "methodology": [
                make_evidence(
                    "Transformer uses attention mechanisms."
                )
            ]
        },
    )

    paper_two = make_paper(
        2,
        "Convolution Paper",
        {
            "methodology": [
                make_evidence(
                    "The system uses convolutional layers."
                )
            ]
        },
    )

    result = compare_papers(
        [paper_one, paper_two],
        FakeEmbedder(),
        similarity_threshold=0.90,
    )

    methodology = (
        result["comparisons"][0]["categories"]["methodology"]
    )

    assert methodology["matched_count"] == 0
    assert len(methodology["unmatched_left"]) == 1
    assert len(methodology["unmatched_right"]) == 1


def test_empty_intelligence_is_reported_without_fake_evidence():

    paper_one = make_paper(
        1,
        "Empty Paper",
        {},
    )

    paper_two = make_paper(
        2,
        "Analyzed Paper",
        {
            "key_findings": [
                make_evidence(
                    "Transformer uses attention mechanisms."
                )
            ]
        },
    )

    result = compare_papers(
        [paper_one, paper_two],
        FakeEmbedder(),
    )

    assert result["paper_status"][0][
        "has_research_intelligence"
    ] is False

    assert result["paper_status"][1][
        "has_research_intelligence"
    ] is True

    findings = (
        result["comparisons"][0]["categories"]["key_findings"]
    )

    assert findings["left_evidence_count"] == 0
    assert findings["right_evidence_count"] == 1
    assert findings["matched_count"] == 0


def test_structured_summary_is_supported():

    paper_one = make_paper(
        1,
        "Paper One",
        {
            "structured_summary": {
                "research_gaps": [
                    make_evidence(
                        "Transformer uses attention mechanisms."
                    )
                ]
            }
        },
    )

    paper_two = make_paper(
        2,
        "Paper Two",
        {
            "structured_summary": {
                "research_gaps": [
                    make_evidence(
                        "The model relies on attention mechanisms."
                    )
                ]
            }
        },
    )

    result = compare_papers(
        [paper_one, paper_two],
        FakeEmbedder(),
        similarity_threshold=0.90,
    )

    gaps = result["comparisons"][0]["categories"]["research_gaps"]

    assert gaps["matched_count"] == 1


def test_multiple_papers_produce_all_pairwise_comparisons():

    papers = [
        make_paper(1, "Paper One", {}),
        make_paper(2, "Paper Two", {}),
        make_paper(3, "Paper Three", {}),
    ]

    result = compare_papers(
        papers,
        FakeEmbedder(),
    )

    assert result["paper_count"] == 3

    # Three papers produce three unique pairs.
    assert result["comparison_count"] == 3


def test_at_least_two_papers_are_required():

    with pytest.raises(ValueError):

        compare_papers(
            [make_paper(1, "Paper One", {})],
            FakeEmbedder(),
        )


def test_similarity_threshold_must_be_valid():

    papers = [
        make_paper(1, "Paper One", {}),
        make_paper(2, "Paper Two", {}),
    ]

    with pytest.raises(ValueError):

        compare_papers(
            papers,
            FakeEmbedder(),
            similarity_threshold=1.5,
        )


def test_embedding_dimension_mismatch_is_rejected():

    class BadEmbedder:

        def encode_texts(self, texts):

            return np.asarray(
                [
                    [1.0, 0.0],
                    [1.0, 0.0, 0.0],
                ],
                dtype=np.float32,
            )

    papers = [
        make_paper(
            1,
            "Paper One",
            {
                "key_findings": [
                    make_evidence(
                        "Transformer uses attention mechanisms."
                    )
                ],
            },
        ),
        make_paper(
            2,
            "Paper Two",
            {
                "key_findings": [
                    make_evidence(
                        "The model relies on attention mechanisms."
                    )
                ],
            },
        ),
    ]

    with pytest.raises(ValueError):

        compare_papers(
            papers,
            BadEmbedder(),
        )