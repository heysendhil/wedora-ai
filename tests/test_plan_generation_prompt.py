from app.agents.planning_agent import SYSTEM_PROMPT as AGENT_SYSTEM_PROMPT
from app.graph.nodes import PLAN_GENERATION_PROMPT, WedoraGraphNodes

REQUIRED_SECTIONS = [
    "Wedding Overview",
    "Planning Strategy",
    "Budget Breakdown",
    "Venue Requirements",
    "Catering Plan",
    "Ceremony/Event Schedule",
    "Photography & Decoration",
    "Guest Management",
    "Shopping List",
    "Risks and Considerations",
    "Next Steps",
]


def test_plan_generation_prompt_lists_all_required_sections_in_order() -> None:
    positions = [PLAN_GENERATION_PROMPT.index(section) for section in REQUIRED_SECTIONS]

    assert positions == sorted(positions), "sections must appear in the required order"


def test_plan_generation_prompt_covers_provenance_and_pricing_rules() -> None:
    assert "(calculated)" in PLAN_GENERATION_PROMPT
    assert "(Wedora recommendation)" in PLAN_GENERATION_PROMPT
    assert "(estimated" in PLAN_GENERATION_PROMPT
    assert "mock_demo" in PLAN_GENERATION_PROMPT
    assert "vendor" in PLAN_GENERATION_PROMPT.lower()
    assert "cite" in PLAN_GENERATION_PROMPT.lower()


def test_plan_generation_prompt_allows_concise_answers_for_narrow_questions() -> None:
    assert "narrow" in PLAN_GENERATION_PROMPT.lower()
    assert "concise" in PLAN_GENERATION_PROMPT.lower()


def test_agent_system_prompt_also_covers_structure_and_provenance_rules() -> None:
    # The Stage 8 agent's answer-generation prompt should carry the same rules,
    # for consistency with the Stage 9 graph's final response.
    for section in REQUIRED_SECTIONS:
        assert section in AGENT_SYSTEM_PROMPT
    assert "(calculated)" in AGENT_SYSTEM_PROMPT
    assert "(Wedora recommendation)" in AGENT_SYSTEM_PROMPT
    assert "mock_demo" in AGENT_SYSTEM_PROMPT


def test_build_plan_context_labels_knowledge_base_findings_for_citation() -> None:
    state = {
        "user_request": "What ceremonies should I include?",
        "requirements": {"needs_rag": True},
        "retrieved_knowledge": ["[1] Tamil Wedding Day Rituals (tamil_wedding/tamil_wedding_day_rituals.md): Oonjal..."],
    }

    context = WedoraGraphNodes._build_plan_context(state)

    assert "cite each by its title in brackets" in context
    assert "Tamil Wedding Day Rituals" in context


def test_build_plan_context_flags_demo_data_source_for_tool_results() -> None:
    state = {
        "user_request": "How far is Chennai from Madurai and what will it cost to travel?",
        "requirements": {"needs_tools": True},
        "tool_call_log": [
            {
                "tool_name": "calculate_travel_cost",
                "arguments": {},
                "output": '{"distance_km": 460.0, "data_source": "mock_demo_lookup"}',
            }
        ],
    }

    context = WedoraGraphNodes._build_plan_context(state)

    assert "mock_demo" in context
    assert "(estimated — not a real quote)" in context
    assert "(calculated)" in context


def test_build_plan_context_omits_sections_with_no_data() -> None:
    state = {"user_request": "Hello", "requirements": {}}

    context = WedoraGraphNodes._build_plan_context(state)

    assert "Knowledge base findings" not in context
    assert "Tool results" not in context
