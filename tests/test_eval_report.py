from app.evaluation.eval_report import build_report, format_report
from app.evaluation.eval_result import EvalResult


def _r(case_id: str, category: str, subcategory: str, status: str, reason: str = "") -> EvalResult:
    return EvalResult(case_id=case_id, category=category, subcategory=subcategory, status=status, reason=reason)


def test_build_report_counts_totals_correctly() -> None:
    results = [
        _r("a", "calculations", "budget", "passed"),
        _r("b", "calculations", "catering", "passed"),
        _r("c", "rag", "retrieval_relevance", "failed", "wrong source"),
        _r("d", "rag", "grounded_responses", "skipped", "requires a configured GOOGLE_API_KEY"),
    ]

    report = build_report(results)

    assert report.total == 4
    assert report.passed == 2
    assert report.failed == 1
    assert report.skipped == 1


def test_build_report_collects_failure_reasons_with_case_id() -> None:
    results = [_r("bad_case", "tool_calling", "correct_arguments", "failed", "guest_count: expected 300, got 250")]

    report = build_report(results)

    assert report.failure_reasons == ["[bad_case] guest_count: expected 300, got 250"]


def test_build_report_ranks_major_weaknesses_by_failure_count() -> None:
    results = [
        _r("a", "rag", "grounded_responses", "failed", "r1"),
        _r("b", "rag", "grounded_responses", "failed", "r2"),
        _r("c", "langgraph", "termination", "failed", "r3"),
        _r("d", "calculations", "budget", "passed"),
    ]

    report = build_report(results)

    assert report.major_weaknesses[0] == "rag/grounded_responses — 2 failing case(s)"
    assert "langgraph/termination — 1 failing case(s)" in report.major_weaknesses


def test_build_report_notes_skips_as_a_weakness_when_nothing_failed() -> None:
    results = [
        _r("a", "calculations", "budget", "passed"),
        _r("b", "rag", "retrieval_relevance", "skipped", "requires a configured GOOGLE_API_KEY"),
    ]

    report = build_report(results)

    assert report.failed == 0
    assert any("skipped" in weakness for weakness in report.major_weaknesses)


def test_build_report_has_no_weaknesses_when_everything_passes() -> None:
    results = [_r("a", "calculations", "budget", "passed")]

    report = build_report(results)

    assert report.major_weaknesses == []


def test_results_by_category_buckets_correctly() -> None:
    results = [
        _r("a", "calculations", "budget", "passed"),
        _r("b", "calculations", "catering", "failed", "x"),
    ]

    report = build_report(results)

    assert report.results_by_category["calculations"] == {"passed": 1, "failed": 1, "skipped": 0}


def test_format_report_includes_key_sections() -> None:
    results = [_r("a", "calculations", "budget", "passed")]
    report = build_report(results)

    text = format_report(report)

    assert "WEDORA EVALUATION REPORT" in text
    assert "Total tests: 1" in text
    assert "Passed:      1" in text
    assert "Major weaknesses:" in text
