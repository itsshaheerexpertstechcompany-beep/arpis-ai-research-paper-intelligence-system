
from app.intelligence.qa_engine import ResearchQAEngine


class FakeRetriever:
    """Provide controlled research passages without loading an AI model."""

    def __init__(self, chunks):
        self.chunks = chunks

    def search(self, query, top_k=5, candidate_k=40):
        return self.chunks[:top_k]


def make_chunk(
    text,
    section="Introduction",
    page=2,
):
    return {
        "filename": "attention_is_all_you_need.pdf",
        "section": section,
        "start_page": page,
        "end_page": page,
        "text": text,
        "rrf_score": 0.02,
        "rerank_score": 0.1,
    }


def make_engine(chunks):
    retriever = FakeRetriever(chunks)
    return ResearchQAEngine(retriever)


def test_relevant_problem_question():
    engine = make_engine([
        make_chunk(
            "The fundamental constraint of sequential computation remains."
        )
    ])

    result = engine.answer_question(
        "What problem does the research attempt to solve?"
    )

    assert result["status"] == "evidence_found"
    assert len(result["evidence"]) > 0
    assert "sequential computation" in result["answer"].lower()


def test_attention_question():
    engine = make_engine([
        make_chunk(
            "The Transformer uses multi-head attention in its architecture.",
            section="Model Architecture",
            page=3,
        )
    ])

    result = engine.answer_question(
        "How does the Transformer use attention?"
    )

    assert result["status"] == "evidence_found"
    assert "multi-head attention" in result["answer"].lower()


def test_dataset_question():
    engine = make_engine([
        make_chunk(
            "We trained on the WMT 2014 English-German dataset.",
            section="Training",
            page=7,
        )
    ])

    result = engine.answer_question(
        "What datasets were used in the experiments?"
    )

    assert result["status"] == "evidence_found"
    assert "wmt 2014" in result["answer"].lower()


def test_missing_limitations_returns_insufficient_evidence():
    engine = make_engine([
        make_chunk(
            "The model achieved strong results on the translation task.",
            section="Results",
            page=8,
        )
    ])

    result = engine.answer_question(
        "What are the limitations of the research?"
    )

    assert result["status"] == "insufficient_evidence"
    assert result["evidence"] == []
    assert result["citations"] == []


def test_unrelated_question_returns_insufficient_evidence():
    engine = make_engine([
        make_chunk(
            "The Transformer uses multi-head attention in its architecture."
        )
    ])

    result = engine.answer_question(
        "What is the capital of France?"
    )

    assert result["status"] == "insufficient_evidence"
    assert result["evidence"] == []
    assert result["citations"] == []


def test_citation_contains_source_and_page():
    engine = make_engine([
        make_chunk(
            "The Transformer uses multi-head attention.",
            section="Model Architecture",
            page=3,
        )
    ])

    result = engine.answer_question(
        "How does the Transformer use attention?"
    )

    assert result["status"] == "evidence_found"
    assert result["citations"][0]["filename"] == (
        "attention_is_all_you_need.pdf"
    )
    assert result["citations"][0]["start_page"] == 3
    assert result["citations"][0]["section"] == "Model Architecture"


def test_empty_question_is_rejected():
    engine = make_engine([])

    try:
        engine.answer_question("")
        assert False, "Expected ValueError"
    except ValueError:
        pass
def test_explicit_limitation_is_detected():
    engine = make_engine([
        make_chunk(
            "One limitation of this approach is its high computational cost.",
            section="Discussion",
            page=9,
        )
    ])

    result = engine.answer_question(
        "What are the limitations of the research?"
    )

    assert result["status"] == "evidence_found"
    assert "limitation" in result["answer"].lower()
    assert result["citations"][0]["start_page"] == 9


def test_implicit_limitation_is_detected():
    engine = make_engine([
        make_chunk(
            "The model cannot capture certain long-range dependencies.",
            section="Discussion",
            page=10,
        )
    ])

    result = engine.answer_question(
        "What are the limitations of the research?"
    )

    assert result["status"] == "evidence_found"
    assert "cannot capture" in result["answer"].lower()
    assert result["citations"][0]["start_page"] == 10


def test_unrelated_negative_statement_is_not_a_limitation():
    engine = make_engine([
        make_chunk(
            "The model does not use recurrence in its architecture.",
            section="Model Architecture",
            page=3,
        )
    ])

    result = engine.answer_question(
        "What are the limitations of the research?"
    )

    assert result["status"] == "insufficient_evidence"
    assert result["evidence"] == []
    assert result["citations"] == []

def test_future_work_alone_is_not_a_limitation():
    engine = make_engine([
        make_chunk(
            "We plan to investigate this approach further in future work.",
            section="Conclusion",
            page=10,
        )
    ])

    result = engine.answer_question(
        "What are the limitations of the research?"
    )

    assert result["status"] == "insufficient_evidence"
    assert result["evidence"] == []
    assert result["citations"] == []


def test_near_duplicate_limitation_evidence_is_removed():
    engine = make_engine([
        make_chunk(
            "A limitation of this approach is that it requires "
            "substantial computational resources during training.",
            section="Discussion",
            page=9,
        ),
        make_chunk(
            "A limitation of this approach is that it requires "
            "substantial computational resources during model training.",
            section="Conclusion",
            page=10,
        ),
    ])

    result = engine.answer_question(
        "What are the limitations of the research?"
    )

    assert result["status"] == "evidence_found"
    assert len(result["evidence"]) == 1


def test_evidence_does_not_include_unrelated_neighboring_sentence():
    engine = make_engine([
        make_chunk(
            "The fundamental constraint of sequential computation "
            "remains difficult for recurrent models. "
            "This fundamental issue remains relevant to several "
            "earlier approaches.",
            section="Introduction",
            page=2,
        )
    ])

    result = engine.answer_question(
        "What problem does the research attempt to solve?"
    )

    assert result["status"] == "evidence_found"
    assert "fundamental constraint" in result["answer"].lower()
    assert "earlier approaches" not in result["answer"].lower()


def test_direct_limitation_evidence_keeps_its_page_citation():
    engine = make_engine([
        make_chunk(
            "The model cannot capture certain long-range dependencies.",
            section="Discussion",
            page=10,
        )
    ])

    result = engine.answer_question(
        "What are the limitations of the research?"
    )

    assert result["status"] == "evidence_found"
    assert result["citations"][0]["start_page"] == 10
    assert result["evidence"][0]["source"]["section"] == "Discussion"
