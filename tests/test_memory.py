from app.memory.session import ConversationMemory


def test_add_message_appends_to_history() -> None:
    memory = ConversationMemory()

    memory.add_message("user", "Hello")
    memory.add_message("assistant", "Hi there!")

    assert memory.get_history() == [
        {"role": "user", "content": "Hello"},
        {"role": "assistant", "content": "Hi there!"},
    ]


def test_get_history_returns_a_copy() -> None:
    memory = ConversationMemory()
    memory.add_message("user", "Hello")

    history = memory.get_history()
    history.append({"role": "user", "content": "mutated"})

    assert memory.get_history() == [{"role": "user", "content": "Hello"}]


def test_clear_empties_history() -> None:
    memory = ConversationMemory()
    memory.add_message("user", "Hello")

    memory.clear()

    assert memory.get_history() == []
