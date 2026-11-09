import json

from app.ui.plan_state import extract_latest_tool_results


def _entry(tool_name: str, output: dict) -> dict:
    return {"tool_name": tool_name, "arguments": {}, "output": json.dumps(output)}


def test_extracts_known_tool_results_by_short_key() -> None:
    log = [
        _entry("calculate_wedding_budget", {"total_budget": 1_000_000}),
        _entry("calculate_catering_cost", {"total_cost": 200_000}),
    ]

    results = extract_latest_tool_results(log)

    assert results["budget"] == {"total_budget": 1_000_000}
    assert results["catering"] == {"total_cost": 200_000}


def test_later_entry_for_the_same_tool_wins() -> None:
    log = [
        _entry("calculate_wedding_budget", {"total_budget": 500_000}),
        _entry("calculate_wedding_budget", {"total_budget": 1_000_000}),
    ]

    results = extract_latest_tool_results(log)

    assert results["budget"] == {"total_budget": 1_000_000}


def test_skips_entries_with_an_error() -> None:
    log = [_entry("calculate_wedding_budget", {"error": "total_budget must be positive"})]

    results = extract_latest_tool_results(log)

    assert results == {}


def test_ignores_unknown_tool_names() -> None:
    log = [_entry("search_wedding_knowledge_base", {"anything": "here"})]

    results = extract_latest_tool_results(log)

    assert results == {}


def test_ignores_malformed_json_output() -> None:
    log = [{"tool_name": "calculate_wedding_budget", "arguments": {}, "output": "not json"}]

    results = extract_latest_tool_results(log)

    assert results == {}


def test_empty_log_returns_empty_dict() -> None:
    assert extract_latest_tool_results([]) == {}
