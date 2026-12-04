
import pytest

from app.services import arpis_service
from app.services.arpis_service import ARPISService


class FakeRetriever:
    def __init__(self):
        self.embedder = object()
        self.search_calls = []

    def search(self, **kwargs):
        self.search_calls.append(kwargs)
        return [{"chunk_id": 1, "text": "Research evidence"}]


class FakeQAEngine:
    def __init__(self, retriever):
        self.retriever = retriever
        self.calls = []

    def answer_question(self, **kwargs):
        self.calls.append(kwargs)
        return {
            "question": kwargs["question"],
            "answer": "Test answer",
            "status": "evidence_found",
            "citations": [],
        }


@pytest.fixture
def initialized_service(monkeypatch):
    monkeypatch.setattr(
        arpis_service,
        "initialize_database",
        lambda: None,
    )

    return ARPISService()


def test_service_initializes_database(monkeypatch):
    calls = []

    monkeypatch.setattr(
        arpis_service,
        "initialize_database",
        lambda: calls.append("initialized"),
    )

    ARPISService()

    assert calls == ["initialized"]


def test_retriever_loads_lazily(initialized_service, monkeypatch):
    fake_retriever = FakeRetriever()
    calls = []

    monkeypatch.setattr(
        arpis_service.ResearchRetriever,
        "load_active",
        lambda: calls.append("loaded") or fake_retriever,
    )

    assert initialized_service._retriever is None
    assert calls == []

    result = initialized_service.search("transformer architecture")

    assert result == [
        {"chunk_id": 1, "text": "Research evidence"}
    ]
    assert calls == ["loaded"]


def test_search_forwards_arguments(initialized_service, monkeypatch):
    fake_retriever = FakeRetriever()

    initialized_service._retriever = fake_retriever

    initialized_service.search(
        query="attention mechanisms",
        top_k=8,
        candidate_k=30,
        paper_id=2,
        publication_year=2017,
        section="methodology",
        section_type="technical",
    )

    assert fake_retriever.search_calls == [
        {
            "query": "attention mechanisms",
            "top_k": 8,
            "candidate_k": 30,
            "paper_id": 2,
            "publication_year": 2017,
            "section": "methodology",
            "section_type": "technical",
        }
    ]


def test_question_answering_uses_qa_engine(
    initialized_service,
    monkeypatch,
):
    fake_retriever = FakeRetriever()
    fake_engine = FakeQAEngine(fake_retriever)

    monkeypatch.setattr(
        arpis_service,
        "ResearchQAEngine",
        lambda retriever: fake_engine,
    )

    initialized_service._retriever = fake_retriever

    result = initialized_service.answer_question(
        "What problem does this paper address?",
        top_k=7,
    )

    assert result["status"] == "evidence_found"
    assert result["answer"] == "Test answer"
    assert fake_engine.calls == [
        {
            "question": "What problem does this paper address?",
            "top_k": 7,
        }
    ]


def test_successful_ingestion_refreshes_retriever(
    initialized_service,
    monkeypatch,
):
    fake_retriever = FakeRetriever()
    calls = []

    monkeypatch.setattr(
        arpis_service,
        "process_papers",
        lambda directory: {
            "successful": 1,
            "failed": 0,
            "results": [],
        },
    )

    monkeypatch.setattr(
        arpis_service.ResearchRetriever,
        "load_active",
        lambda: calls.append("loaded") or fake_retriever,
    )

    monkeypatch.setattr(
        arpis_service,
        "ResearchQAEngine",
        lambda retriever: FakeQAEngine(retriever),
    )

    result = initialized_service.ingest_papers("sample_papers")

    assert result["successful"] == 1
    assert calls == ["loaded"]
    assert initialized_service._retriever is fake_retriever
    assert initialized_service._qa_engine is not None


def test_failed_ingestion_does_not_reload_index(
    initialized_service,
    monkeypatch,
):
    calls = []

    monkeypatch.setattr(
        arpis_service,
        "process_papers",
        lambda directory: {
            "successful": 0,
            "failed": 1,
            "results": [],
        },
    )

    monkeypatch.setattr(
        arpis_service.ResearchRetriever,
        "load_active",
        lambda: calls.append("loaded"),
    )

    result = initialized_service.ingest_papers("sample_papers")

    assert result["failed"] == 1
    assert calls == []
    assert initialized_service._retriever is None


def test_paper_library_methods_delegate(
    initialized_service,
    monkeypatch,
):
    papers = [{"id": 1, "title": "Test paper"}]

    monkeypatch.setattr(
        arpis_service,
        "get_all_papers",
        lambda: papers,
    )
    monkeypatch.setattr(
        arpis_service,
        "get_paper_count",
        lambda: 1,
    )
    monkeypatch.setattr(
        arpis_service,
        "search_library",
        lambda query: papers if query == "Test" else [],
    )

    assert initialized_service.get_papers() == papers
    assert initialized_service.get_paper_count() == 1
    assert initialized_service.search_library("Test") == papers
    assert initialized_service.search_library("Unknown") == []


def test_compare_papers_uses_retriever_embedder(
    initialized_service,
    monkeypatch,
):
    fake_retriever = FakeRetriever()
    initialized_service._retriever = fake_retriever

    calls = []

    def fake_compare_library(**kwargs):
        calls.append(kwargs)
        return {"paper_count": 2, "comparisons": []}

    monkeypatch.setattr(
        arpis_service,
        "compare_library",
        fake_compare_library,
    )

    result = initialized_service.compare_papers(
        paper_ids=[1, 2],
        similarity_threshold=0.65,
    )

    assert result["paper_count"] == 2
    assert calls == [
        {
            "paper_ids": [1, 2],
            "similarity_threshold": 0.65,
            "embedder": fake_retriever.embedder,
        }
    ]
