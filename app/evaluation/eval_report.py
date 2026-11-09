"""Aggregates EvalResults into a report: totals, failure reasons, and a
synthesis of which categories/subcategories are weakest.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

from app.evaluation.eval_result import EvalResult


@dataclass(frozen=True)
class EvaluationReport:
    total: int
    passed: int
    failed: int
    skipped: int
    failure_reasons: list[str] = field(default_factory=list)
    major_weaknesses: list[str] = field(default_factory=list)
    results_by_category: dict[str, dict[str, int]] = field(default_factory=dict)


def build_report(results: list[EvalResult]) -> EvaluationReport:
    total = len(results)
    passed = sum(1 for r in results if r.status == "passed")
    failed = sum(1 for r in results if r.status == "failed")
    skipped = sum(1 for r in results if r.status == "skipped")

    failure_reasons = [f"[{r.case_id}] {r.reason}" for r in results if r.status == "failed"]

    subcategory_failures = Counter(f"{r.category}/{r.subcategory}" for r in results if r.status == "failed")
    major_weaknesses = [
        f"{subcategory} — {count} failing case(s)" for subcategory, count in subcategory_failures.most_common()
    ]
    if not major_weaknesses and skipped:
        major_weaknesses = [
            f"{skipped} case(s) skipped — no GOOGLE_API_KEY configured, so categories that "
            "require a live LLM call were not evaluated"
        ]

    results_by_category: dict[str, dict[str, int]] = {}
    for result in results:
        bucket = results_by_category.setdefault(result.category, {"passed": 0, "failed": 0, "skipped": 0})
        bucket[result.status] += 1

    return EvaluationReport(
        total=total,
        passed=passed,
        failed=failed,
        skipped=skipped,
        failure_reasons=failure_reasons,
        major_weaknesses=major_weaknesses,
        results_by_category=results_by_category,
    )


def format_report(report: EvaluationReport) -> str:
    lines = [
        "=" * 64,
        "WEDORA EVALUATION REPORT",
        "=" * 64,
        f"Total tests: {report.total}",
        f"Passed:      {report.passed}",
        f"Failed:      {report.failed}",
        f"Skipped:     {report.skipped}",
        "",
        "By category:",
    ]
    for category, counts in sorted(report.results_by_category.items()):
        lines.append(
            f"  {category:<14} {counts['passed']} passed, {counts['failed']} failed, {counts['skipped']} skipped"
        )

    lines.append("")
    lines.append("Failure reasons:")
    if report.failure_reasons:
        lines.extend(f"  - {reason}" for reason in report.failure_reasons)
    else:
        lines.append("  (none)")

    lines.append("")
    lines.append("Major weaknesses:")
    if report.major_weaknesses:
        lines.extend(f"  - {weakness}" for weakness in report.major_weaknesses)
    else:
        lines.append("  (none identified)")

    return "\n".join(lines)
