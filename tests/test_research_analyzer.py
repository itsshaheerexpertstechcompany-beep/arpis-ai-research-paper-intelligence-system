
from app.intelligence.research_analyzer import (
    extract_research_intelligence,
)


def make_section(
    heading,
    section_type,
    text,
    page_number=1,
):
    return {
        "heading": heading,
        "section_type": section_type,
        "text": text,
        "start_page": page_number,
        "end_page": page_number,
        "page_texts": [
            {
                "page_number": page_number,
                "text": text,
            }
        ],
    }


def test_empty_sections_return_complete_intelligence_structure():
    result = extract_research_intelligence({"sections": {}})

    expected_list_fields = [
        "research_objectives",
        "research_problems",
        "research_gaps",
        "methodology",
        "datasets",
        "experiments",
        "key_findings",
        "limitations",
        "future_directions",
    ]

    for field in expected_list_fields:
        assert field in result
        assert result[field] == []

    assert result["filename"] == ""

    assert result["statistics"] == {
        "total_sections": 0,
        "total_sentences": 0,
        "objectives_found": 0,
        "problems_found": 0,
        "research_gaps_found": 0,
        "methodology_found": 0,
        "datasets_found": 0,
        "experiments_found": 0,
        "findings_found": 0,
        "limitations_found": 0,
        "future_directions_found": 0,
    }


def test_filename_is_preserved_when_no_sections_exist():
    result = extract_research_intelligence({
        "filename": "sample_research.pdf",
        "sections": {},
    })

    assert result["filename"] == "sample_research.pdf"
    assert result["statistics"]["total_sections"] == 0


def test_extracts_research_intelligence_categories():
    sections = {
        "introduction": make_section(
            "Introduction",
            "introduction",
            "In this work we propose a new neural architecture "
            "for improving machine translation performance.",
            2,
        ),
        "problems": make_section(
            "Research Problems",
            "related_work",
            "The challenge in existing systems is learning "
            "long-range dependencies between input tokens.",
            3,
        ),
        "methodology": make_section(
            "Methodology",
            "methodology",
            "We employ a six-layer encoder and decoder architecture "
            "for sequence transduction.",
            4,
        ),
        "datasets": make_section(
            "Experiments",
            "experiments",
            "We evaluated the model using the WMT14 English-German "
            "translation dataset.",
            5,
        ),
        "results": make_section(
            "Results",
            "results",
            "Our results demonstrate that the proposed model "
            "improves translation quality substantially.",
            6,
        ),
        "limitations": make_section(
            "Conclusion",
            "conclusion",
            "However, the model has limited ability to process "
            "very long input sequences efficiently.",
            7,
        ),
        "future": make_section(
            "Conclusion",
            "conclusion",
            "Future work will investigate methods for handling "
            "longer sequences with lower computational cost.",
            8,
        ),
    }

    result = extract_research_intelligence({
        "filename": "sample_research.pdf",
        "sections": sections,
    })

    assert result["filename"] == "sample_research.pdf"

    assert len(result["research_objectives"]) == 1
    assert len(result["research_problems"]) == 1
    assert len(result["methodology"]) == 1
    assert len(result["datasets"]) == 1
    assert len(result["experiments"]) == 1
    assert len(result["key_findings"]) == 1
    assert len(result["limitations"]) == 1
    assert len(result["future_directions"]) == 1


def test_extracted_evidence_preserves_section_and_page():
    sections = {
        "introduction": make_section(
            "Introduction",
            "introduction",
            "In this work we propose a new architecture "
            "for improving machine translation performance.",
            12,
        ),
    }

    result = extract_research_intelligence({
        "sections": sections,
    })

    evidence = result["research_objectives"][0]

    assert evidence["section"] == "Introduction"
    assert evidence["section_type"] == "introduction"
    assert evidence["start_page"] == 12
    assert evidence["end_page"] == 12
    assert "we propose" in evidence["text"].lower()


def test_duplicate_sentences_are_not_counted_twice():
    repeated_sentence = (
        "In this work we propose a new architecture "
        "for improving machine translation performance."
    )

    sections = {
        "introduction": {
            "heading": "Introduction",
            "section_type": "introduction",
            "text": repeated_sentence,
            "start_page": 1,
            "end_page": 2,
            "page_texts": [
                {
                    "page_number": 1,
                    "text": repeated_sentence,
                },
                {
                    "page_number": 2,
                    "text": repeated_sentence,
                },
            ],
        },
    }

    result = extract_research_intelligence({
        "sections": sections,
    })

    assert result["statistics"]["total_sentences"] == 1
    assert len(result["research_objectives"]) == 1


def test_total_sections_counts_unique_sections_not_pages():
    sections = {
        "introduction": {
            "heading": "Introduction",
            "section_type": "introduction",
            "text": (
                "The research introduces a framework for "
                "improving the quality of machine translation."
            ),
            "start_page": 1,
            "end_page": 2,
            "page_texts": [
                {
                    "page_number": 1,
                    "text": (
                        "The research introduces a framework for "
                        "improving the quality of machine translation."
                    ),
                },
                {
                    "page_number": 2,
                    "text": (
                        "The framework also considers long-range "
                        "dependencies between input and output tokens."
                    ),
                },
            ],
        },
    }

    result = extract_research_intelligence({
        "sections": sections,
    })

    assert result["statistics"]["total_sections"] == 1


def test_abstract_generalization_claim_is_not_a_dataset():
    sections = {
        "abstract": make_section(
            "Abstract",
            "abstract",
            "We show that Transformer generalizes well to other "
            "tasks by applying it successfully to English "
            "constituency parsing both with large and limited "
            "training data.",
        ),
    }

    result = extract_research_intelligence({
        "sections": sections,
    })

    assert result["datasets"] == []


def test_author_contributions_are_not_experiments():
    sections = {
        "abstract": make_section(
            "Abstract",
            "abstract",
            "Niki designed, implemented, tuned and evaluated "
            "countless model variants in our original codebase "
            "and tensor2tensor.",
        ),
    }

    result = extract_research_intelligence({
        "sections": sections,
    })

    assert result["experiments"] == []


def test_general_explanations_and_code_availability_are_not_experiments():
    sections = {
        "analysis": make_section(
            "Why Self-Attention",
            "analysis",
            "In this section we compare various aspects of "
            "self-attention layers to recurrent and convolutional "
            "layers commonly used for sequence mapping.",
        ),
        "conclusion": make_section(
            "Conclusion",
            "conclusion",
            "The code we used to train and evaluate our models "
            "is available at the project repository online.",
            10,
        ),
    }

    result = extract_research_intelligence({
        "sections": sections,
    })

    assert result["experiments"] == []


def test_sentence_spanning_pages_preserves_complete_evidence_and_citation():
    complete_sentence = (
        "In this work we propose a new neural architecture "
        "for improving machine translation performance "
        "across low-resource language pairs."
    )

    sections = {
        "introduction": {
            "heading": "Introduction",
            "section_type": "introduction",
            "text": complete_sentence,
            "start_page": 1,
            "end_page": 2,
            "page_texts": [
                {
                    "page_number": 1,
                    "text": (
                        "In this work we propose a new neural "
                        "architecture for improving machine translation"
                    ),
                },
                {
                    "page_number": 2,
                    "text": (
                        "performance across low-resource "
                        "language pairs."
                    ),
                },
            ],
        },
    }

    result = extract_research_intelligence({
        "sections": sections,
    })

    assert len(result["research_objectives"]) == 1

    evidence = result["research_objectives"][0]

    assert evidence["text"] == complete_sentence
    assert evidence["start_page"] == 1
    assert evidence["end_page"] == 2


def test_identifies_explicit_research_gaps():
    sections = {
        "related_work": make_section(
            "Related Work",
            "related_work",
            "Few studies have investigated the use of "
            "transformers for low-resource languages.",
            3,
        ),
        "discussion": make_section(
            "Discussion",
            "discussion",
            "The effect of multilingual pretraining on "
            "these languages remains unexplored.",
            8,
        ),
    }

    result = extract_research_intelligence({
        "filename": "research_gaps.pdf",
        "sections": sections,
    })

    assert "research_gaps" in result
    assert len(result["research_gaps"]) >= 2

    gap_texts = [
        item["text"].lower()
        for item in result["research_gaps"]
    ]

    assert any("few studies" in text for text in gap_texts)
    assert any("remains unexplored" in text for text in gap_texts)


def test_research_gaps_preserve_source_and_page_citations():
    sections = {
        "related_work": make_section(
            "Related Work",
            "related_work",
            "Limited research has examined this problem "
            "in resource-constrained environments.",
            5,
        ),
    }

    result = extract_research_intelligence({
        "sections": sections,
    })

    assert "research_gaps" in result
    assert len(result["research_gaps"]) >= 1

    evidence = result["research_gaps"][0]

    assert evidence["section"] == "Related Work"
    assert evidence["start_page"] == 5
    assert evidence["end_page"] == 5
    assert evidence["text"]

def test_generates_complete_structured_paper_summary():
    sections = {
        "introduction": make_section(
            "Introduction",
            "introduction",
            "In this work we propose a neural architecture "
            "for improving machine translation performance.",
            2,
        ),
        "related_work": make_section(
            "Related Work",
            "related_work",
            "Few studies have investigated this approach "
            "for low-resource language translation.",
            3,
        ),
        "methodology": make_section(
            "Methodology",
            "methodology",
            "We employ a six-layer encoder and decoder architecture "
            "for sequence transduction.",
            4,
        ),
        "experiments": make_section(
            "Experiments",
            "experiments",
            "We evaluated the model using the WMT14 English-German "
            "translation dataset.",
            5,
        ),
        "results": make_section(
            "Results",
            "results",
            "Our results demonstrate that the proposed model "
            "improves translation quality substantially.",
            6,
        ),
        "limitations": make_section(
            "Conclusion",
            "conclusion",
            "The model has limitations when processing "
            "very long input sequences efficiently.",
            7,
        ),
        "future": make_section(
            "Future Work",
            "future_work",
            "Future work will investigate methods for handling "
            "longer sequences with lower computational cost.",
            8,
        ),
    }

    result = extract_research_intelligence({
        "filename": "structured_summary.pdf",
        "sections": sections,
    })

    assert "structured_summary" in result

    summary = result["structured_summary"]

    expected_fields = [
        "research_objectives",
        "research_problems",
        "research_gaps",
        "methodology",
        "datasets",
        "experiments",
        "key_findings",
        "limitations",
        "future_directions",
    ]

    for field in expected_fields:
        assert field in summary
        assert isinstance(summary[field], list)


def test_structured_summary_preserves_original_evidence():
    sections = {
        "introduction": make_section(
            "Introduction",
            "introduction",
            "In this work we propose a neural architecture "
            "for improving machine translation performance.",
            4,
        ),
    }

    result = extract_research_intelligence({
        "sections": sections,
    })

    summary = result["structured_summary"]

    assert len(summary["research_objectives"]) == 1

    original_evidence = result["research_objectives"][0]
    summary_evidence = summary["research_objectives"][0]

    assert summary_evidence == original_evidence
    assert summary_evidence["section"] == "Introduction"
    assert summary_evidence["start_page"] == 4
    assert summary_evidence["end_page"] == 4


def test_structured_summary_handles_missing_information():
    result = extract_research_intelligence({
        "filename": "empty_paper.pdf",
        "sections": {},
    })

    summary = result["structured_summary"]

    for field in summary.values():
        assert field == []
