
from app.intelligence.section_extractor import (
    normalize_heading,
    identify_section_heading,
    extract_sections,
)


def test_normalize_numbered_heading():
    assert normalize_heading("3.1 Encoder and Decoder Stacks") == (
        "Encoder and Decoder Stacks"
    )


def test_identifies_encoder_decoder_stacks():
    result = identify_section_heading("3.1 Encoder and Decoder Stacks")

    assert result == {
        "heading": "Encoder and Decoder Stacks",
        "section_type": "methodology",
    }


def test_identifies_scaled_dot_product_attention():
    result = identify_section_heading(
        "3.2.1 Scaled Dot-Product Attention"
    )

    assert result == {
        "heading": "Scaled Dot-Product Attention",
        "section_type": "methodology",
    }


def test_identifies_multi_head_attention():
    result = identify_section_heading("3.2.2 Multi-Head Attention")

    assert result == {
        "heading": "Multi-Head Attention",
        "section_type": "methodology",
    }


def test_identifies_position_wise_feed_forward_networks():
    result = identify_section_heading(
        "3.3 Position-wise Feed-Forward Networks"
    )

    assert result == {
        "heading": "Position-wise Feed-Forward Networks",
        "section_type": "methodology",
    }


def test_identifies_embeddings_and_softmax():
    result = identify_section_heading("3.4 Embeddings and Softmax")

    assert result == {
        "heading": "Embeddings and Softmax",
        "section_type": "methodology",
    }


def test_unknown_heading_is_not_classified():
    assert identify_section_heading(
        "An Unrecognized Section Heading"
    ) is None


def test_unstructured_document_gets_general_fallback_section():

    pdf_data = {
        "filename": "anatomy_notes.pdf",
        "pages": [
            {
                "page_number": 1,
                "blocks": [
                    {"text": "UPPER LIMB"},
                    {"text": "UPPER LIMB BONES"},
                    {"text": "Clavicle"},
                    {"text": "The clavicle is an S-shaped bone."},
                ],
            },
            {
                "page_number": 2,
                "blocks": [
                    {"text": "Scapula"},
                    {"text": "The scapula is a flat triangular bone."},
                ],
            },
        ],
    }

    result = extract_sections(pdf_data)

    assert result["section_count"] == 1

    section = result["sections"]["document_content"]

    assert section["heading"] == "Document Content"
    assert section["section_type"] == "general"

    assert "The clavicle is an S-shaped bone." in section["text"]
    assert "The scapula is a flat triangular bone." in section["text"]

    assert section["start_page"] == 1
    assert section["end_page"] == 2

    assert len(section["page_texts"]) == 2
    assert section["page_texts"][0]["page_number"] == 1
    assert section["page_texts"][1]["page_number"] == 2


def test_recognized_research_sections_do_not_use_fallback():

    pdf_data = {
        "filename": "research_paper.pdf",
        "pages": [
            {
                "page_number": 1,
                "blocks": [
                    {"text": "Introduction"},
                    {"text": "This is the introduction."},
                    {"text": "Methodology"},
                    {"text": "This describes the method."},
                ],
            },
        ],
    }

    result = extract_sections(pdf_data)

    assert result["section_count"] == 2

    section_types = [
        section["section_type"]
        for section in result["sections"].values()
    ]

    assert "introduction" in section_types
    assert "methodology" in section_types
    assert "general" not in section_types


def test_plain_text_page_fallback_is_supported():

    pdf_data = {
        "filename": "plain_text_notes.pdf",
        "pages": [
            {
                "page_number": 1,
                "text": (
                    "Human Anatomy\n"
                    "The humerus is the bone of the upper arm."
                ),
            },
        ],
    }

    result = extract_sections(pdf_data)

    section = result["sections"]["document_content"]

    assert section["section_type"] == "general"
    assert "The humerus is the bone of the upper arm." in section["text"]
    assert section["page_texts"][0]["page_number"] == 1
