import pytest

from app.tools.errors import ToolInputError
from app.tools.shopping_list import ShoppingListItemInput, create_shopping_list


def test_create_shopping_list_groups_by_event() -> None:
    items = [
        ShoppingListItemInput(event="Nalangu", item="Coconuts", quantity=10),
        ShoppingListItemInput(event="Nalangu", item="Flowers (kg)", quantity=5),
        ShoppingListItemInput(event="Reception", item="Return gifts", quantity=300),
    ]

    result = create_shopping_list(items)

    assert len(result.items_by_event["Nalangu"]) == 2
    assert len(result.items_by_event["Reception"]) == 1


def test_create_shopping_list_totals_quantity_per_item_across_events() -> None:
    items = [
        ShoppingListItemInput(event="Day 1", item="Marigold garlands", quantity=20),
        ShoppingListItemInput(event="Day 2", item="Marigold garlands", quantity=15),
    ]

    result = create_shopping_list(items)

    assert result.total_quantity_by_item["Marigold garlands"] == 35


def test_create_shopping_list_rejects_empty_items() -> None:
    with pytest.raises(ToolInputError):
        create_shopping_list([])


def test_create_shopping_list_rejects_blank_event() -> None:
    with pytest.raises(ToolInputError):
        create_shopping_list([ShoppingListItemInput(event="  ", item="Item", quantity=1)])


def test_create_shopping_list_rejects_blank_item() -> None:
    with pytest.raises(ToolInputError):
        create_shopping_list([ShoppingListItemInput(event="Event", item="  ", quantity=1)])


def test_create_shopping_list_rejects_non_positive_quantity() -> None:
    with pytest.raises(ToolInputError):
        create_shopping_list([ShoppingListItemInput(event="Event", item="Item", quantity=0)])
