from unittest.mock import MagicMock

from app.evaluation.dataset import RetrievalTestCase
from app.evaluation.retrieval_test import run_retrieval_tests
from app.rag.models import RetrievedChunk


def _chunk(source_path: str) -> RetrievedChunk:
    return RetrievedChunk(
        content="Some content",
        source_path=source_path,
        category="tamil_wedding",
        title="Sample",
        chunk_index=0,
        distance=0.1,
    )


def test_run_retrieval_tests_marks_hit_when_expected_source_is_retrieved() -> None:
    retriever = MagicMock()
    retriever.retrieve.return_value = [_chunk("tamil_wedding/tamil_wedding_day_rituals.md")]

    test_case = RetrievalTestCase(
        question="What ceremonies are in a Tamil wedding?",
        expected_category="tamil_wedding",
        expected_information="Oonjal, Kashi Yatra, etc.",
        relevant_source_documents=["tamil_wedding/tamil_wedding_day_rituals.md"],
    )

    results = run_retrieval_tests(retriever, [test_case], top_k=4)

    assert len(results) == 1
    assert results[0].hit is True
    assert results[0].expected_sources_found == {"tamil_wedding/tamil_wedding_day_rituals.md"}
    retriever.retrieve.assert_called_once_with(test_case.question, top_k=4)


def test_run_retrieval_tests_marks_miss_when_expected_source_is_not_retrieved() -> None:
    retriever = MagicMock()
    retriever.retrieve.return_value = [_chunk("catering/catering_planning_guide.md")]

    test_case = RetrievalTestCase(
        question="What ceremonies are in a Tamil wedding?",
        expected_category="tamil_wedding",
        expected_information="Oonjal, Kashi Yatra, etc.",
        relevant_source_documents=["tamil_wedding/tamil_wedding_day_rituals.md"],
    )

    results = run_retrieval_tests(retriever, [test_case])

    assert results[0].hit is False
    assert results[0].expected_sources_found == set()


def test_run_retrieval_tests_handles_no_retrieved_chunks() -> None:
    retriever = MagicMock()
    retriever.retrieve.return_value = []

    test_case = RetrievalTestCase(
        question="Any question?",
        expected_category="venues",
        expected_information="info",
        relevant_source_documents=["venues/venue_types_guide.md"],
    )

    results = run_retrieval_tests(retriever, [test_case])

    assert results[0].retrieved_chunks == []
    assert results[0].hit is False
