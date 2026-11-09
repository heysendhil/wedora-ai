"""Runs Wedora's Stage 13 evaluation suite and prints/saves a report.

Deterministic categories (calculations, tool execution, LangGraph
routing/optimization/termination, and the mocked halves of the agent
category) run offline — no API key needed — since they test Wedora's own
control-flow logic with a scripted LLM. Cases marked requires_live_api (RAG
retrieval/source-correctness/grounded-responses, live tool-selection/
argument-extraction, and live agent-reasoning cases) need a real
GOOGLE_API_KEY and are skipped, not failed, without one.

Usage:
    python scripts/run_evaluation.py
    python scripts/run_evaluation.py --save-json data/evaluation/latest_report.json
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.evaluation.eval_case import load_eval_cases
from app.evaluation.eval_report import build_report, format_report
from app.evaluation.eval_result import EvalResult
from app.evaluation.eval_runner import run_eval_suite

logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(levelname)s %(name)s: %(message)s")


def _print_case_results(cases_by_id: dict, results: list[EvalResult]) -> None:
    print("Case-by-case results:")
    for result in results:
        marker = {"passed": "PASS", "failed": "FAIL", "skipped": "SKIP"}[result.status]
        print(f"  [{marker}] {result.case_id} ({result.category}/{result.subcategory})")
        if result.status != "passed" and result.reason:
            print(f"         {result.reason}")
    print()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Wedora's evaluation suite.")
    parser.add_argument("--save-json", type=Path, default=None, help="Optional path to save the report as JSON.")
    parser.add_argument("--quiet", action="store_true", help="Skip the per-case listing; print only the report.")
    args = parser.parse_args()

    cases = load_eval_cases()
    print(f"Loaded {len(cases)} evaluation case(s) from data/evaluation/wedora_evaluation_cases.json\n")

    results = run_eval_suite(cases)

    if not args.quiet:
        _print_case_results({case.id: case for case in cases}, results)

    report = build_report(results)
    print(format_report(report))

    if args.save_json:
        args.save_json.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "report": asdict(report),
            "results": [asdict(result) for result in results],
        }
        args.save_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"\nSaved report to {args.save_json}")


if __name__ == "__main__":
    main()
