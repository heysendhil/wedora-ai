from app.memory.requirements import WeddingRequirementsMemory


def test_update_sets_new_fields() -> None:
    memory = WeddingRequirementsMemory()

    memory.update(total_budget=1_000_000, guest_count=300, location="Bangalore")

    assert memory.total_budget == 1_000_000
    assert memory.guest_count == 300
    assert memory.location == "Bangalore"


def test_update_does_not_overwrite_existing_value_with_none() -> None:
    memory = WeddingRequirementsMemory(total_budget=1_000_000)

    memory.update(total_budget=None, guest_count=400)

    assert memory.total_budget == 1_000_000
    assert memory.guest_count == 400


def test_update_overwrites_when_a_new_non_none_value_is_given() -> None:
    memory = WeddingRequirementsMemory(guest_count=300)

    memory.update(guest_count=400)

    assert memory.guest_count == 400


def test_update_ignores_unknown_keys() -> None:
    memory = WeddingRequirementsMemory(total_budget=1_000_000)

    memory.update(needs_rag=True, needs_tools=False, rag_query="something", not_a_real_field="x")

    assert memory.total_budget == 1_000_000
    assert not hasattr(memory, "needs_rag")
    assert not hasattr(memory, "not_a_real_field")


def test_update_merges_selected_options_instead_of_replacing() -> None:
    memory = WeddingRequirementsMemory()
    memory.record_selection("venue", "Grand Kalyana Mandapam")

    memory.update(selected_options={"catering_style": "banana leaf"})

    assert memory.selected_options == {
        "venue": "Grand Kalyana Mandapam",
        "catering_style": "banana leaf",
    }


def test_update_selected_options_can_override_an_existing_key() -> None:
    memory = WeddingRequirementsMemory()
    memory.record_selection("venue", "Community Hall")

    memory.update(selected_options={"venue": "Grand Kalyana Mandapam"})

    assert memory.selected_options == {"venue": "Grand Kalyana Mandapam"}


def test_record_selection_adds_to_selected_options() -> None:
    memory = WeddingRequirementsMemory()

    memory.record_selection("venue", "Grand Kalyana Mandapam")

    assert memory.selected_options == {"venue": "Grand Kalyana Mandapam"}


def test_to_dict_returns_a_plain_dict_snapshot() -> None:
    memory = WeddingRequirementsMemory(total_budget=1_000_000, guest_count=300)
    memory.record_selection("venue", "Grand Hall")

    snapshot = memory.to_dict()

    assert snapshot["total_budget"] == 1_000_000
    assert snapshot["guest_count"] == 300
    assert snapshot["selected_options"] == {"venue": "Grand Hall"}
    assert snapshot["location"] is None


def test_clear_resets_all_fields() -> None:
    memory = WeddingRequirementsMemory(total_budget=1_000_000, guest_count=300)
    memory.record_selection("venue", "Grand Hall")

    memory.clear()

    assert memory.total_budget is None
    assert memory.guest_count is None
    assert memory.selected_options == {}
